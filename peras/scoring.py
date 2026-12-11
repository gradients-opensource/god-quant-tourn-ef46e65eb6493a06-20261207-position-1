"""The validator's loss convention: per-example loss, task loss, the loss ratio r and the distillation loss.

Logits at supervised positions only (SUPERVISED_HEAD): for a model class whose step from the last hidden state to
the logits is proven equal to output_head's (OutputHead), the decoder body runs alone, its hidden states are gathered
at the supervised positions, and the output head (with the family's scaling or soft cap) is applied to those rows
only, in chunks of HEAD_CHUNK positions. Any other model takes the full logits as before.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass

import torch

from peras.data import IGNORE_INDEX, Example, batch_indices, collate
from peras.modelio import free_cuda_bytes

logger = logging.getLogger("peras")

_SOFTMAX_CHUNK = 2048
CPU_EVAL_TOKENS = 2048
LOGITS_MEMORY_FRACTION = 0.20
MIN_EVAL_TOKENS = 256
MAX_EVAL_TOKENS = 32768

# Switch of the supervised-positions path. It is off (full logits, the behaviour of commit 9ca59dd) until a run on a
# GPU has compared it; PERAS_SUPERVISED_HEAD=1 in the environment turns it on. Read at every call, so a test can set
# the module attribute.
SUPERVISED_HEAD = os.environ.get("PERAS_SUPERVISED_HEAD", "0") == "1"
HEAD_CHUNK = 1024  # supervised positions per application of the output head (as sensitivity.HEAD_CHUNK)
PROVEN_TRANSFORMERS = "5.17.0"
_PLAIN, _SCALED, _CAPPED = "plain", "scaled", "capped"
# The ForCausalLM classes of the validator's pool (G.O.D validator/tasks/quant_shapes.py) whose forward in
# transformers 5.17.0 is: hidden = self.model(input_ids, attention_mask, use_cache, ...).last_hidden_state;
# logits = self.lm_head(hidden), then nothing (plain), logits / config.logits_scaling (scaled, Granite), or, when
# config.final_logit_softcapping is not None, logits / cap, tanh, x cap (capped, Gemma 2 and Gemma 3 text).
_HEAD_RULES = {
    "LlamaForCausalLM": ("llama", _PLAIN),
    "Qwen2ForCausalLM": ("qwen2", _PLAIN),
    "Qwen3ForCausalLM": ("qwen3", _PLAIN),
    "MistralForCausalLM": ("mistral", _PLAIN),
    "Phi3ForCausalLM": ("phi3", _PLAIN),
    "Olmo2ForCausalLM": ("olmo2", _PLAIN),
    "SmolLM3ForCausalLM": ("smollm3", _PLAIN),
    "GraniteForCausalLM": ("granite", _SCALED),
    "Gemma2ForCausalLM": ("gemma2", _CAPPED),
    "Gemma3ForCausalLM": ("gemma3", _CAPPED),
}


@dataclass(frozen=True)
class OutputHead:
    """The decoder body and the step from its last hidden state to the logits of a proven model class."""

    body: torch.nn.Module
    head: torch.nn.Module
    divisor: float | None = None
    softcap: float | None = None

    def hidden(self, input_ids: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """The last hidden state [B, T, H], as the model's own forward pass computes it."""
        return self.body(input_ids=input_ids, attention_mask=mask, use_cache=False).last_hidden_state

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """The logits of hidden-state rows, with the same operations in the same order as the model's forward."""
        logits = self.head(hidden)
        if self.divisor is not None:
            logits = logits / self.divisor
        if self.softcap is not None:
            logits = logits / self.softcap
            logits = torch.tanh(logits)
            logits = logits * self.softcap
        return logits


def _real_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def output_head(model) -> OutputHead | None:
    """The model's OutputHead when SUPERVISED_HEAD is on and the model is exactly one of the proven classes of the
    proven transformers version, with no forward override or hook on the model itself and a usable scaling or cap;
    otherwise None (the caller takes the full logits)."""
    if not SUPERVISED_HEAD:
        return None
    cls = type(model)
    rule = _HEAD_RULES.get(cls.__name__)
    transformers = sys.modules.get("transformers")
    if rule is None or transformers is None or getattr(transformers, "__version__", None) != PROVEN_TRANSFORMERS:
        return None
    family, kind = rule
    module_name = f"transformers.models.{family}.modeling_{family}"
    if cls.__module__ != module_name or getattr(sys.modules.get(module_name), cls.__name__, None) is not cls:
        return None
    if "forward" in vars(model) or model._forward_hooks or model._forward_pre_hooks:
        return None
    hooks = torch.nn.modules.module
    if hooks._global_forward_hooks or hooks._global_forward_pre_hooks:
        return None
    body, head = getattr(model, "model", None), getattr(model, "lm_head", None)
    config = getattr(model, "config", None)
    if not isinstance(body, torch.nn.Module) or not isinstance(head, torch.nn.Module) or config is None:
        return None
    if kind == _SCALED:
        divisor = getattr(config, "logits_scaling", None)
        if not _real_number(divisor) or divisor == 0:
            return None
        return OutputHead(body, head, divisor=divisor)
    if kind == _CAPPED:
        cap = getattr(config, "final_logit_softcapping", None)
        if cap is None:
            return OutputHead(body, head)
        if not _real_number(cap) or cap == 0:
            return None
        return OutputHead(body, head, softcap=cap)
    return OutputHead(body, head)


def _supervised_positions(labels: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Boolean [B, T-1]: target position t >= 1 is supervised (predicted from logits[:, t - 1])."""
    sup = labels[:, 1:] != IGNORE_INDEX
    if mask is not None:
        sup = sup & (mask[:, 1:] != 0)
    return sup


def _nll(logits: torch.Tensor, rows: torch.Tensor, positions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood of targets under logits[rows, positions] ([B, T, V] logits), in float32.

    The selected logits are gathered in chunks, so at most one chunk of them is ever copied."""
    out = []
    for start in range(0, rows.shape[0], _SOFTMAX_CHUNK):
        stop = start + _SOFTMAX_CHUNK
        chunk = logits[rows[start:stop], positions[start:stop]].float()
        picked = chunk.gather(1, targets[start:stop, None])[:, 0]
        out.append(torch.logsumexp(chunk, dim=-1) - picked)
    return torch.cat(out) if out else logits.new_zeros(0, dtype=torch.float32)


def _per_row_mean(values: torch.Tensor, rows: torch.Tensor, n_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean of values per row index and the count per row."""
    sums = torch.zeros(n_rows, dtype=values.dtype, device=values.device).index_add(0, rows, values)
    counts = torch.zeros(n_rows, dtype=values.dtype, device=values.device).index_add(0, rows, torch.ones_like(values))
    return sums / counts.clamp_min(1), counts


def _logit_geometry(model) -> tuple[int, int]:
    """(vocabulary size, bytes per logit) of the model's output head."""
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    weight = getattr(head, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.dim() == 2:
        return int(weight.shape[0]), weight.element_size()
    vocab = int(getattr(getattr(model, "config", None), "vocab_size", 0) or 0)
    parameter = next(model.parameters(), None)
    return max(vocab, 1), parameter.element_size() if parameter is not None else 4


def eval_batch_tokens(model, device) -> int:
    """Padded tokens per evaluation batch: on CUDA so that one batch's logits take about LOGITS_MEMORY_FRACTION of
    the free memory, read after emptying the cache (within [MIN_EVAL_TOKENS, MAX_EVAL_TOKENS]); elsewhere
    CPU_EVAL_TOKENS."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return CPU_EVAL_TOKENS
    try:
        free = free_cuda_bytes(device)
    except RuntimeError:
        logger.warning("free CUDA memory unknown: %d tokens per evaluation batch", MIN_EVAL_TOKENS)
        return MIN_EVAL_TOKENS
    vocab, element = _logit_geometry(model)
    tokens = int(LOGITS_MEMORY_FRACTION * free / (vocab * element))
    return max(MIN_EVAL_TOKENS, min(MAX_EVAL_TOKENS, tokens))


def _nll_from_hidden(plan: OutputHead, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood of targets under the logits of hidden-state rows [N, H], in float32, the head applied
    to HEAD_CHUNK rows at a time."""
    out = []
    for start in range(0, hidden.shape[0], HEAD_CHUNK):
        stop = start + HEAD_CHUNK
        chunk = plan.logits(hidden[start:stop]).float()
        picked = chunk.gather(1, targets[start:stop, None])[:, 0]
        out.append(torch.logsumexp(chunk, dim=-1) - picked)
        del chunk
    return torch.cat(out) if out else hidden.new_zeros(0, dtype=torch.float32)


def _score_batch(model, examples: list[Example], indices: list[int], device, losses: list[float | None]) -> None:
    """Fill losses[i] for the examples of one batch."""
    input_ids, labels, mask = collate(examples, indices, device)
    plan = output_head(model)
    rows, positions = _supervised_positions(labels, mask).nonzero(as_tuple=True)
    if plan is None:
        logits = model(input_ids=input_ids, attention_mask=mask, use_cache=False).logits
        nll = _nll(logits, rows, positions, input_ids[rows, positions + 1])
        del logits
    else:
        hidden = plan.hidden(input_ids, mask)[rows, positions]
        nll = _nll_from_hidden(plan, hidden, input_ids[rows, positions + 1])
        del hidden
    means, counts = _per_row_mean(nll, rows, len(indices))
    for slot, index in enumerate(indices):
        if counts[slot] > 0:
            losses[index] = float(means[slot])


@torch.no_grad()
def example_losses(model, examples: list[Example], device, max_tokens: int | None = None) -> list[float | None]:
    """Per example the mean of -log p(input_ids[t]) over supervised t >= 1; None without a supervised position.

    max_tokens: padded tokens per batch; None chooses eval_batch_tokens and halves it on CUDA out-of-memory, while
    an explicit value is used as given and an out-of-memory error propagates."""
    losses: list[float | None] = [None] * len(examples)
    tokens = eval_batch_tokens(model, device) if max_tokens is None else max_tokens
    todo = list(range(len(examples)))
    while todo:
        done: set[int] = set()
        failed = False
        try:
            for batch in batch_indices([examples[i] for i in todo], tokens, shuffle=False):
                indices = [todo[i] for i in batch]
                _score_batch(model, examples, indices, device, losses)
                done.update(indices)
        except torch.cuda.OutOfMemoryError:
            if max_tokens is not None or tokens <= MIN_EVAL_TOKENS:
                raise
            failed = True
        todo = [i for i in todo if i not in done] if failed else []
        if failed:
            tokens = max(MIN_EVAL_TOKENS, tokens // 2)
            torch.cuda.empty_cache()
            logger.warning("evaluation out of memory: %d tokens per batch now", tokens)
    return losses


def task_loss(per_example: list[float | None]) -> float:
    """Unweighted mean over the examples that have a supervised position (validator quant_loss.score_examples).

    A non-finite example loss makes the task loss non-finite, as on the validator, where that is a scored fail; NaN
    when no example has a supervised position."""
    values = [x for x in per_example if x is not None]
    return sum(values) / len(values) if values else float("nan")


def loss_ratio(model, calibration: list[Example], device, max_tokens: int | None = None) -> tuple[float, float]:
    """(r, student loss): mean student loss over the rows with a reference loss, over the mean of those references.

    r is inf when any student loss is not finite: the validator scores such a model as a fail. max_tokens as in
    example_losses."""
    rows = [e for e in calibration if e.reference_loss is not None]
    if not rows:
        raise ValueError("no calibration row carries a reference loss")
    return ratio_of_means(example_losses(model, rows, device, max_tokens), [e.reference_loss for e in rows])


def ratio_of_means(student: list[float | None], reference: list[float]) -> tuple[float, float]:
    """(r, student loss) over the rows with a supervised position; r is inf when a student loss is not finite.

    Raises ValueError when no row has a supervised position or the mean reference loss is not positive."""
    pairs = [(s, r) for s, r in zip(student, reference) if s is not None]
    if not pairs:
        raise ValueError("no row has a supervised position")
    student_loss = sum(s for s, _ in pairs) / len(pairs)
    reference_loss = sum(r for _, r in pairs) / len(pairs)
    if not math.isfinite(student_loss):
        return math.inf, student_loss
    if not reference_loss > 0:
        raise ValueError(f"mean reference loss {reference_loss} is not positive")
    return student_loss / reference_loss, student_loss


def ratio_sigma(student_losses: list[float | None], reference_losses: list[float | None], n_eval: int = 1000) -> float:
    """Standard error of r(calibration) - r(eval) for an independent eval sample of n_eval rows.

    With d = loss - r x reference per row, the ratio estimator over n rows has variance var(d) / (n mean(ref)^2); the
    two samples are independent, so their variances add. Returns inf when fewer than two rows are usable.
    """
    pairs = [
        (s, r)
        for s, r in zip(student_losses, reference_losses)
        if s is not None and r is not None and math.isfinite(s) and math.isfinite(r)
    ]
    n = len(pairs)
    if n < 2 or n_eval < 1:
        return float("inf")
    mean_ref = sum(r for _, r in pairs) / n
    if mean_ref <= 0:
        return float("inf")
    ratio = sum(s for s, _ in pairs) / n / mean_ref
    deviations = [s - ratio * r for s, r in pairs]
    mean_dev = sum(deviations) / n
    variance = sum((d - mean_dev) ** 2 for d in deviations) / (n - 1)
    return math.sqrt(variance / mean_ref**2 * (1.0 / n + 1.0 / n_eval))


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor | None,
    ce_weight: float,
) -> torch.Tensor:
    """Forward KL(teacher || student) plus ce_weight x cross-entropy at supervised positions.

    The per-position terms are averaged per example, then over the examples that have a supervised position. Float32
    throughout; gradients flow to student_logits only. The float32 copies of the selected logits are released as soon
    as their softmax exists, so few [positions, vocabulary] tensors are alive at once.
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(f"logit shapes differ: {tuple(student_logits.shape)} vs {tuple(teacher_logits.shape)}")
    sup = _supervised_positions(labels, mask)
    rows = sup.nonzero()[:, 0]
    if rows.numel() == 0:
        return student_logits.sum() * 0.0
    targets = labels[:, 1:][sup]
    student = student_logits[:, :-1][sup].float()
    log_q = torch.log_softmax(student, dim=-1)
    del student
    teacher = teacher_logits[:, :-1][sup].detach().float()
    p = torch.softmax(teacher, dim=-1)
    del teacher
    # kl_div computes xlogy(p, p) - p x log_q, which is 0 where p is 0
    kl = torch.nn.functional.kl_div(log_q, p, reduction="none").sum(dim=-1)
    del p
    ce = -log_q.gather(1, targets[:, None])[:, 0]
    per_example, counts = _per_row_mean(kl + ce_weight * ce, rows, labels.shape[0])
    return per_example[counts > 0].mean()


# --------------------------------------------------------------------------------------------------------------
# distillation from hidden states at the supervised positions


def _position_weights(rows: torch.Tensor, n_rows: int) -> torch.Tensor:
    """Per supervised position the factor with which its term enters distillation_loss's mean of per-example means:
    1 / (positions of its example x examples with a position), float32."""
    ones = torch.ones(rows.shape[0], dtype=torch.float32, device=rows.device)
    counts = torch.zeros(n_rows, dtype=torch.float32, device=rows.device).index_add(0, rows, ones)
    return 1.0 / (counts[rows] * (counts > 0).sum())


class _ChunkedHeadLoss(torch.autograd.Function):
    """The sum over chunks of HEAD_CHUNK positions of chunk_loss(hidden[chunk], start, stop). Each chunk's graph (the
    head, its [chunk, vocabulary] logits and their softmax) lives only while its gradients with respect to the hidden
    rows and the head's parameters are taken, inside the forward pass; the backward pass returns those gradients
    times the incoming gradient. So at most one chunk of vocabulary-sized tensors is alive, and the gradients are
    those of the same operations run as one graph. A parameter's gradient is summed over the chunks in float32 and
    rounded to the parameter's dtype once, as one matrix product over all rows would round it (a bf16 sum over the
    chunks would lose the small contributions)."""

    @staticmethod
    def forward(ctx, hidden, chunk_loss, *params):
        want_hidden = ctx.needs_input_grad[0]
        wanted = [i for i in range(len(params)) if ctx.needs_input_grad[2 + i]]
        grad_hidden = torch.zeros_like(hidden) if want_hidden else None
        grad_params: list[torch.Tensor | None] = [None] * len(params)
        sums: dict[int, torch.Tensor] = {}
        total = torch.zeros((), dtype=torch.float32, device=hidden.device)
        for start in range(0, hidden.shape[0], HEAD_CHUNK):
            stop = min(start + HEAD_CHUNK, hidden.shape[0])
            with torch.enable_grad():
                rows = hidden[start:stop].detach().requires_grad_(want_hidden)
                loss = chunk_loss(rows, start, stop)
                inputs = ([rows] if want_hidden else []) + [params[i] for i in wanted]
                grads = torch.autograd.grad(loss, inputs, allow_unused=True) if loss.requires_grad else ()
            total += loss.detach().float()
            del loss
            grads = list(grads)
            if grads and want_hidden:
                grad_hidden[start:stop] = grads.pop(0)
            for index, grad in zip(wanted, grads):
                if grad is not None:
                    sums[index] = grad.float() if index not in sums else sums[index].add_(grad)
            del grads, rows
        for index, total_grad in sums.items():
            grad_params[index] = total_grad.to(params[index].dtype)
        del sums
        ctx.grad_hidden, ctx.grad_params = grad_hidden, grad_params
        return total

    @staticmethod
    def backward(ctx, grad_output):
        grad_hidden = ctx.grad_hidden * grad_output if ctx.grad_hidden is not None else None
        grad_params = [g * grad_output if g is not None else None for g in ctx.grad_params]
        ctx.grad_hidden = ctx.grad_params = None
        return (grad_hidden, None, *grad_params)


def distillation_loss_hidden(
    student_hidden: torch.Tensor,
    student_logits: Callable[[torch.Tensor], torch.Tensor],
    teacher_logits: Callable[[int, int], torch.Tensor],
    targets: torch.Tensor,
    rows: torch.Tensor,
    n_rows: int,
    ce_weight: float,
    params: list[torch.Tensor],
) -> torch.Tensor:
    """distillation_loss from the student's hidden states at the supervised positions ([N, H], with the graph
    through the decoder body), student_logits(hidden rows) -> logits (the head and what follows it), and
    teacher_logits(start, stop) -> the teacher's logits of positions start:stop on the student's device; targets
    and rows (example index) per position; params: the head's parameters that require gradients. Same value and
    gradients as distillation_loss on the full logits, computed HEAD_CHUNK positions at a time.

    Without a supervised position the loss is 0 with a zero gradient for the body and for every head parameter in
    `params`, as distillation_loss's 0 x the sum of the full logits gives them (a None gradient would make Adam skip
    the parameter, and with only the head training the loss would have no graph)."""
    if rows.numel() == 0:
        return sum((p.sum() * 0.0 for p in params), student_hidden.sum() * 0.0)
    weights = _position_weights(rows, n_rows)

    def chunk_loss(hidden: torch.Tensor, start: int, stop: int) -> torch.Tensor:
        student = student_logits(hidden).float()
        log_q = torch.log_softmax(student, dim=-1)
        del student
        with torch.no_grad():
            teacher = teacher_logits(start, stop).float()
            p = torch.softmax(teacher, dim=-1)
            del teacher
        kl = torch.nn.functional.kl_div(log_q, p, reduction="none").sum(dim=-1)
        del p
        ce = -log_q.gather(1, targets[start:stop, None])[:, 0]
        return ((kl + ce_weight * ce) * weights[start:stop]).sum()

    if torch.is_grad_enabled() and (student_hidden.requires_grad or any(p.requires_grad for p in params)):
        return _ChunkedHeadLoss.apply(student_hidden, chunk_loss, *params)
    total = torch.zeros((), dtype=torch.float32, device=student_hidden.device)
    for start in range(0, student_hidden.shape[0], HEAD_CHUNK):
        stop = min(start + HEAD_CHUNK, student_hidden.shape[0])
        total += chunk_loss(student_hidden[start:stop], start, stop)
    return total


def supervised_distillation_loss(
    student: OutputHead,
    teacher: OutputHead,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor | None,
    ce_weight: float,
    student_context: Callable[[], object],
    teacher_context: Callable[[], object],
) -> torch.Tensor:
    """distillation_loss of one batch with logits at the supervised positions only: the teacher's body runs first
    (no gradients, in teacher_context(), on the teacher's device), then the student's (in student_context()); both
    hidden states are gathered at the supervised positions, and each chunk of the teacher's logits crosses to the
    student's device as the loss reaches it. The contexts are the autocast each forward pass runs under."""
    s_dev = input_ids.device
    t_dev = next(teacher.head.parameters(), next(teacher.body.parameters())).device
    sup = _supervised_positions(labels, mask)
    rows, positions = sup.nonzero(as_tuple=True)
    with torch.no_grad(), teacher_context():
        t_mask = mask.to(t_dev) if mask is not None else None
        teacher_hidden = teacher.hidden(input_ids.to(t_dev), t_mask)[rows.to(t_dev), positions.to(t_dev)]
    with student_context():
        student_hidden = student.hidden(input_ids, mask)[rows, positions]

    def student_logits(hidden: torch.Tensor) -> torch.Tensor:
        with student_context():
            return student.logits(hidden)

    def teacher_logits(start: int, stop: int) -> torch.Tensor:
        with torch.no_grad(), teacher_context():
            return teacher.logits(teacher_hidden[start:stop]).to(s_dev)

    params = [p for p in student.head.parameters() if p.requires_grad]
    targets = labels[:, 1:][sup]
    return distillation_loss_hidden(
        student_hidden, student_logits, teacher_logits, targets, rows, labels.shape[0], ce_weight, params
    )
