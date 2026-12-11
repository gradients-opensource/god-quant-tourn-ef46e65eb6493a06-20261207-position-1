"""Sensitivities of the freeform track: per output and per input channel of every quantised matrix.

For a linear layer y = W x the loss change of a weight error e[i, j] is about G[i] X[j] e[i, j]^2 with
G[i] = sum over tokens of (dL/dy[i])^2 and X[j] = sum over tokens of x[j]^2. Both come from forward and backward
passes on train rows with the validator's loss (cross-entropy at supervised positions, mean per example); the
model's weights never receive gradients and are not changed.

The output head is the exception on the output side: its G[v] is the exact Fisher of the logits under the model's own
distribution, sum over supervised positions of w^2 p_v (1 - p_v), with p the softmax of the logits at that position
and w the factor with which that position's cross-entropy enters the loss (position_weights). The squared label
gradient w^2 (p_v - y_v)^2 that the other layers use is a one-sample estimate of it: its mean over labels y drawn from
p is the same value, so the units do not change, but a token that never occurs as a label would get almost nothing
from it although the model puts probability on it. The Fisher is computed without gradients from the logits of the
same forward pass, after the backward pass, in float32 chunks of at most HEAD_CHUNK positions (head_fisher). When the
logits are an elementwise function f of the head's output y made of constant scales and tanh (Granite's division by
logits_scaling, Gemma 2's soft cap c tanh(y / c)), the Jacobian is diagonal and the Fisher of y is f'(y)^2 times that
of the logits, with f' computed from the logits (head_map). For any other function the head keeps the squared
gradient at its output.

The embedding is a lookup, not a product: the error of row v only matters at the tokens with id v. Its row term is
the squared gradient at the embedding output accumulated per token id, its column term the column profile of that
gradient; for a tied head the head's output-side G (times the mean of the head's X) is added to the rows and the
column profiles are mixed by weight. Both are expressed in the units of the linear layers' G x X. An untied head is a
coded linear matrix and takes its G from the same Fisher.

In the same pass the full second moment of the input of chosen linear layers can be gathered into peras.moments.Gram
objects, every real token row with weight 1, for error-feedback rounding.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

import torch

from peras.data import IGNORE_INDEX, Example, batch_indices, collate, regroup
from peras.modelio import WEIGHT_SUFFIX, BaseModel
from peras.moments import Gram

logger = logging.getLogger("peras")

DEFAULT_MAX_TOKENS = 4096
MIN_BATCH_TOKENS = 256
HEAD_CHUNK = 1024


@dataclass
class _Channel:
    """Sums of squares for one module: committed totals and the pending sums of the batch in flight."""

    g: torch.Tensor
    x: torch.Tensor
    g_pending: torch.Tensor = field(init=False)
    x_pending: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        self.g_pending = torch.zeros_like(self.g)
        self.x_pending = torch.zeros_like(self.x)

    def commit(self) -> None:
        self.g += self.g_pending
        self.x += self.x_pending
        self.discard()

    def discard(self) -> None:
        self.g_pending.zero_()
        self.x_pending.zero_()


@dataclass
class _State:
    """Per-batch values the hooks read."""

    mask: torch.Tensor | None = None
    ids: torch.Tensor | None = None
    embedding_scale: float | None = None


def _token_mask(state: _State, tokens: int) -> torch.Tensor | None:
    """Flattened float mask of real tokens when it matches the number of rows, else None."""
    if state.mask is None or state.mask.numel() != tokens:
        return None
    return state.mask.reshape(-1).to(torch.float32)


def _squares(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Sum over tokens of values^2 per channel (float64), masked tokens excluded."""
    flat = values.detach().reshape(-1, values.shape[-1]).to(torch.float32) ** 2
    if mask is not None:
        flat = flat * mask[:, None]
    return flat.sum(dim=0).to(torch.float64)


def _linear_hooks(
    module: torch.nn.Module, channel: _Channel, state: _State, gram: Gram | None = None, gradient: bool = True
) -> list:
    """X (and the Gram) from the input; G from the squared gradient at the output when `gradient` is true."""
    gathering = [gram is not None]

    def before(_module, inputs):
        x = inputs[0]
        mask = _token_mask(state, x.numel() // x.shape[-1])
        channel.x_pending += _squares(x, mask)
        if gathering[0] and bool(torch.isfinite(x).all()):
            try:
                gram.add(x, mask)
            except Exception as error:
                gathering[0] = False
                logger.warning("second moment of a %d-wide input stops growing: %s", x.shape[-1], error)

    def after(_module, _inputs, output):
        if isinstance(output, torch.Tensor) and output.requires_grad:
            output.register_hook(_gradient_hook(channel))

    handles = [module.register_forward_pre_hook(before)]
    if gradient:
        handles.append(module.register_forward_hook(after))
    return handles


def _gradient_hook(channel: _Channel):
    """A tensor hook that adds the squared gradient per output channel to channel.g_pending."""

    def gradient(grad: torch.Tensor) -> None:
        channel.g_pending += _squares(grad, None)

    return gradient


class _EmbeddingChannel:
    """Squared output gradients of the embedding: per token id (rows) and per hidden channel (columns)."""

    def __init__(self, rows: int, columns: int, device):
        self.rows = rows
        self.columns = columns
        self.channel = _Channel(
            torch.zeros(rows, dtype=torch.float64, device=device),
            torch.zeros(columns, dtype=torch.float64, device=device),
        )

    def hooks(self, module: torch.nn.Module, state: _State) -> list:
        def after(_module, inputs, output):
            ids = inputs[0]
            if state.embedding_scale is None:
                state.embedding_scale = _output_scale(module.weight, ids, output)
            fresh = output.detach().requires_grad_(True)

            def gradient(grad: torch.Tensor) -> None:
                self._accumulate(grad, ids, state)

            fresh.register_hook(gradient)
            return fresh

        return [module.register_forward_hook(after)]

    def _accumulate(self, grad: torch.Tensor, ids: torch.Tensor, state: _State) -> None:
        flat = grad.detach().reshape(-1, grad.shape[-1]).to(torch.float32) ** 2
        mask = _token_mask(state, flat.shape[0])
        token_ids = ids.reshape(-1)
        if mask is not None:
            keep = mask > 0
            flat, token_ids = flat[keep], token_ids[keep]
        scale = (state.embedding_scale or 1.0) ** 2
        per_token = flat.mean(dim=1).to(torch.float64) * scale
        self.channel.g_pending.index_add_(0, token_ids, per_token)
        self.channel.x_pending += flat.sum(dim=0).to(torch.float64)


def _output_scale(weight: torch.Tensor, ids: torch.Tensor, output: torch.Tensor) -> float:
    """The factor c of output = c x weight[ids] (1 for nn.Embedding, sqrt(hidden) for scaled embeddings)."""
    with torch.no_grad():
        rows = weight[ids.reshape(-1)].float()
        produced = output.detach().reshape(rows.shape).float()
        norm = float((rows * rows).sum())
        return float((produced * rows).sum()) / norm if norm > 0 else 1.0


def linear_targets(model, base: BaseModel, skip: set[int]) -> dict[str, torch.nn.Linear]:
    """Base 2-D weights owned by an nn.Linear whose parameter is not in `skip` (parameter ids), in file order."""
    targets: dict[str, torch.nn.Linear] = {}
    for name, info in base.tensors.items():
        if len(info.shape) != 2 or not name.endswith(WEIGHT_SUFFIX):
            continue
        try:
            module = model.get_submodule(name[: -len(WEIGHT_SUFFIX)])
        except AttributeError:
            continue
        if not isinstance(module, torch.nn.Linear) or id(module.weight) in skip:
            continue
        if tuple(module.weight.shape) == tuple(info.shape):
            targets[name] = module
    return targets


def _supervision(labels: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(supervised, counts): whether the logits at position t (which predict label t + 1) enter the loss, shape
    [rows, length - 1], and the number of such positions per example."""
    supervised = (labels[:, 1:] != IGNORE_INDEX) & (mask[:, 1:] != 0)
    return supervised, supervised.sum(dim=1)


def _batch_loss(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sum over examples of the mean cross-entropy at supervised positions t >= 1 (validator convention)."""
    supervised, counts = _supervision(labels, mask)
    targets = labels[:, 1:].clamp_min(0)
    nll = torch.nn.functional.cross_entropy(logits[:, :-1].float().transpose(1, 2), targets, reduction="none")
    nll = nll * supervised
    has = counts > 0
    return (nll.sum(dim=1)[has] / counts[has]).sum()


def position_weights(labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """w per position [rows, length - 1] (float32): the derivative of _batch_loss by the cross-entropy at that
    position, 1 / (supervised positions of its example) where the position is supervised and 0 elsewhere (the
    unsupervised and padded positions, and the last position, which predicts no label)."""
    supervised, counts = _supervision(labels, mask)
    return supervised.to(torch.float32) / counts.clamp_min(1).to(torch.float32)[:, None]


def head_fisher(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    chunk: int = HEAD_CHUNK,
    steps: tuple[tuple[str, float], ...] = (),
) -> torch.Tensor:
    """Exact Fisher of the logits per vocabulary entry v (float64 [vocabulary]): sum over supervised positions of
    w^2 p_v (1 - p_v), p the softmax of the logits at that position in float32 and w from position_weights.

    steps: the elementwise map f from the head's output y to the logits (head_map); each term is then multiplied by
    f'(y_v)^2, which gives the Fisher of y. Runs without gradients, `chunk` positions at a time; each chunk holds one
    float32 [chunk, vocabulary] tensor (and, for logits in another dtype, the copy it is converted from while it is
    converted; with a tanh step, the derivative, so such a map halves the chunk), so the memory it needs does not
    grow with the batch."""
    scale, varying = _constant_slope(steps)
    if varying:
        chunk = max(1, chunk // 2)
    with torch.no_grad():
        weights = position_weights(labels, mask).to(logits.device)
        rows, columns = weights.nonzero(as_tuple=True)
        squares = weights[rows, columns] ** 2
        total = torch.zeros(logits.shape[-1], dtype=torch.float64, device=logits.device)
        for start in range(0, rows.numel(), max(1, chunk)):
            end = start + max(1, chunk)
            total += _fisher_chunk(
                logits, rows[start:end], columns[start:end], squares[start:end], steps if varying else ()
            )
    return total * (scale * scale) if scale != 1.0 else total


def _fisher_chunk(
    logits: torch.Tensor,
    rows: torch.Tensor,
    columns: torch.Tensor,
    squares: torch.Tensor,
    steps: tuple[tuple[str, float], ...] = (),
) -> torch.Tensor:
    """sum over the given positions of squares x p (1 - p) (float64 [vocabulary]), the softmax computed in place;
    with steps (head_map), each term times the squared derivative of the map at that entry."""
    p = logits.detach()[rows, columns]
    if p.dtype != torch.float32:
        p = p.float()
    slope = _slope(p, steps) if steps else None
    p.sub_(p.amax(dim=1, keepdim=True)).exp_()
    p.div_(p.sum(dim=1, keepdim=True))
    p.addcmul_(p, p, value=-1.0)  # p - p^2, never negative for 0 <= p <= 1
    if slope is not None:
        p.mul_(slope.square_())
    return (squares @ p).to(torch.float64)


_MAX_HEAD_STEPS = 8


def _constant_slope(steps: tuple[tuple[str, float], ...]) -> tuple[float, bool]:
    """(product of the scale steps, whether a tanh step makes the derivative depend on the entry)."""
    scale = 1.0
    for kind, value in steps:
        if kind == "scale":
            scale *= value
    return scale, any(kind == "tanh" for kind, _ in steps)


def _slope(logits: torch.Tensor, steps: tuple[tuple[str, float], ...]) -> torch.Tensor:
    """The part of f'(y) that varies by entry, from the logits' float32 values: the product over the tanh steps of
    1 - t^2, t that tanh's output, found by undoing the steps from the logits inwards. The constant scales are left to
    the caller (_constant_slope). One extra tensor of the logits' shape for a single tanh."""
    slope = None
    value, divisor = logits, 1.0
    remaining = sum(kind == "tanh" for kind, _ in steps)
    for kind, factor in steps:
        if kind == "scale":
            divisor *= factor
            continue
        remaining -= 1
        t = value / divisor
        divisor = 1.0
        if remaining:
            value = t.clamp(-1.0 + 1e-7, 1.0 - 1e-7).atanh()
        derivative = t.square_().neg_().add_(1.0).clamp_min_(0.0)
        slope = derivative if slope is None else slope.mul_(derivative)
    return slope if slope is not None else torch.ones_like(logits)


def _constant(node, saved: str) -> float | None:
    """The value of a one-element operand saved on an autograd node, None when it is not one."""
    value = getattr(node, saved, None)
    if isinstance(value, torch.Tensor) and value.numel() == 1:
        return float(value.reshape(()))
    return None


def head_map(logits: torch.Tensor, output: torch.Tensor | None) -> tuple[tuple[str, float], ...] | None:
    """The elementwise map from the head's output to the model's logits, read from the autograd graph between them,
    from the logits inwards: ("scale", c) for a product with or a division by a constant (c, or 1 / c), ("tanh", 0.0)
    for tanh; dtype copies add nothing. () when the logits are the output itself or a copy of it; None when the path
    holds anything else, or when replaying the map on the head's output does not give the logits."""
    if output is None or logits.shape != output.shape:
        return None
    if logits is output:
        return ()
    node, target = logits.grad_fn, output.grad_fn
    if node is None or target is None:
        return None
    steps: list[tuple[str, float]] = []
    for _ in range(_MAX_HEAD_STEPS):
        if node is target:
            break
        inputs = [function for function, _ in node.next_functions]
        name = node.name()
        if name == "ToCopyBackward0" and len(inputs) == 1:
            pass
        elif name == "TanhBackward0" and len(inputs) == 1:
            steps.append(("tanh", 0.0))
        elif name in ("MulBackward0", "DivBackward0") and len(inputs) == 2 and inputs[1] is None:
            value = _constant(node, "_saved_other")
            if value is None or not math.isfinite(value) or value == 0.0:
                return None
            steps.append(("scale", value if name == "MulBackward0" else 1.0 / value))
        elif name == "MulBackward0" and len(inputs) == 2 and inputs[0] is None:
            value = _constant(node, "_saved_self")
            if value is None or not math.isfinite(value) or value == 0.0:
                return None
            steps.append(("scale", value))
            node = inputs[1]
            continue
        else:
            return None
        node = inputs[0]
    if node is not target:
        return None
    steps_tuple = tuple(steps)
    return steps_tuple if _replays(logits, output, steps_tuple) else None


def _replays(logits: torch.Tensor, output: torch.Tensor, steps: tuple[tuple[str, float], ...]) -> bool:
    """Whether the map applied to the head's output gives the logits (first positions, float32, bf16 tolerance)."""
    if not steps:
        return True
    with torch.no_grad():
        index = (slice(None), slice(0, 4)) if output.dim() == 3 else (slice(0, 4),)
        value = output.detach()[index].float()
        for kind, factor in reversed(steps):
            value = value * factor if kind == "scale" else torch.tanh(value)
        expected = logits.detach()[index].float()
        return bool(torch.allclose(value, expected, rtol=2e-2, atol=1e-2 * float(expected.abs().max().clamp_min(1.0))))


class _HeadFisher:
    """The output-side G of the head (tied or untied) as head_fisher, added to channel.g_pending after the backward
    pass, so that it is committed or discarded with the rest of the batch.

    The head's forward hook keeps its output until before_backward has read the map from it to the model's logits
    (head_map). When the logits are something head_map does not cover, the head falls back to the squared gradient at
    its output for that batch, through a tensor hook on that output."""

    def __init__(self, channel: _Channel, chunk: int = HEAD_CHUNK):
        self.channel = channel
        self.chunk = chunk
        self.output: torch.Tensor | None = None
        self.exact = False
        self.steps: tuple[tuple[str, float], ...] = ()
        self.warned = False

    def hooks(self, module: torch.nn.Module) -> list:
        def after(_module, _inputs, output):
            self.output = output if isinstance(output, torch.Tensor) else None

        return [module.register_forward_hook(after)]

    def before_backward(self, logits: torch.Tensor) -> None:
        output, self.output = self.output, None
        steps = head_map(logits, output)
        self.exact, self.steps = steps is not None, steps or ()
        if self.exact or output is None or not output.requires_grad:
            return
        if not self.warned:
            self.warned = True
            logger.warning("the logits are not the head's output; the head's G is the squared gradient at its output")
        output.register_hook(_gradient_hook(self.channel))

    def after_backward(self, logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> None:
        if not self.exact:
            return
        contribution = head_fisher(logits, labels, mask, self.chunk, self.steps)
        if not bool(torch.isfinite(contribution).all()):
            raise FloatingPointError("the head's Fisher is not finite")
        self.channel.g_pending += contribution

    def release(self) -> None:
        self.output = None
        self.exact = False
        self.steps = ()


def _embedding_entry(
    embedding: _EmbeddingChannel, head: _Channel | None, tokens: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(G, X) of the embedding in the units of the linear layers, with the tied head folded in."""
    g_in = embedding.channel.g * float(tokens)
    x_in = embedding.channel.x
    profile_in = _profile(x_in)
    weight_in = float(g_in.sum())
    g = g_in.clone()
    x = profile_in * weight_in
    total = weight_in
    if head is not None:
        mean_x = float(head.x.mean())
        g_head = head.g * mean_x
        weight_head = float(g_head.sum())
        g += g_head
        x += _profile(head.x) * weight_head
        total += weight_head
    x = x / total if total > 0 else torch.ones_like(x)
    return g, x


def _profile(values: torch.Tensor) -> torch.Tensor:
    """values / mean(values); ones when the mean is not positive."""
    mean = float(values.mean())
    return values / mean if mean > 0 else torch.ones_like(values)


def collect(
    model,
    base: BaseModel,
    examples: list[Example],
    device,
    deadline: float,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    token_limit: int | None = None,
    seed: int = 0,
    grams: dict[str, Gram] | None = None,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Tensor name -> (G, X) as float64 CPU tensors for every linear weight and the embedding (and an untied head).

    Runs one shuffled pass over `examples`, stopping before a batch that would end after `deadline` (absolute
    time.time()) or once token_limit tokens are seen; at least one batch always runs. Weights are not changed.

    `grams` maps linear tensor names to Grams (allocated by the caller on the device it chose); each is filled in
    place with the real token rows of that layer's input. Rows enter a Gram during the forward pass, so a batch
    skipped later (out of memory in the backward pass, non-finite loss) still counts there, which is harmless for a
    second moment; an input with non-finite values is left out, and a Gram whose update fails (out of memory, for
    instance) keeps what it has. A name that is not a linear target stays empty."""
    if not examples:
        raise ValueError("no examples to collect sensitivities from")
    embedding_module = model.get_input_embeddings()
    head_module = model.get_output_embeddings()
    tied = head_module is not None and head_module.weight is embedding_module.weight
    targets = linear_targets(model, base, {id(embedding_module.weight)})
    state = _State()
    channels = {
        name: _Channel(
            torch.zeros(m.out_features, dtype=torch.float64, device=device),
            torch.zeros(m.in_features, dtype=torch.float64, device=device),
        )
        for name, m in targets.items()
    }
    rows, columns = embedding_module.weight.shape
    embedding = _EmbeddingChannel(rows, columns, device)
    head = None
    if tied:
        head = _Channel(
            torch.zeros(rows, dtype=torch.float64, device=device),
            torch.zeros(columns, dtype=torch.float64, device=device),
        )
    head_name = None
    if head_module is not None and not tied:
        head_name = next((name for name, module in targets.items() if module is head_module), None)

    handles: list = []
    flags = {p: p.requires_grad for p in model.parameters()}
    try:
        for p in flags:
            p.requires_grad_(False)
        grams = grams or {}
        for name, module in targets.items():
            handles += _linear_hooks(module, channels[name], state, grams.get(name), gradient=name != head_name)
        handles += embedding.hooks(embedding_module, state)
        fisher = None
        if head is not None:
            handles += _linear_hooks(head_module, head, state, gradient=False)
            fisher = _HeadFisher(head)
        elif head_name is not None:
            fisher = _HeadFisher(channels[head_name])
        if fisher is not None:
            handles += fisher.hooks(head_module)
        every = list(channels.values()) + [embedding.channel] + ([head] if head is not None else [])
        tokens = _run_batches(
            model, examples, device, deadline, max_tokens, token_limit, seed, state, every, head=fisher
        )
    finally:
        for handle in handles:
            handle.remove()
        for p, flag in flags.items():
            p.requires_grad_(flag)

    result = {name: (c.g.to("cpu"), c.x.to("cpu")) for name, c in channels.items()}
    g, x = _embedding_entry(embedding, head, tokens)
    result[base.embedding_name] = (g.to("cpu"), x.to("cpu"))
    return result


def smaller_batch(rows: int, padded: int, max_tokens: int) -> int | None:
    """Batch tokens after a batch of `rows` rows and `padded` padded tokens ran out of memory: half of the smaller of
    the two sizes, so that the failed batch is split, but at least MIN_BATCH_TOKENS; None when a single row failed or
    the batch cannot get smaller."""
    current = min(max_tokens, padded)
    if rows < 2 or current <= MIN_BATCH_TOKENS:
        return None
    return max(MIN_BATCH_TOKENS, current // 2)


def _run_batches(
    model, examples, device, deadline, max_tokens, token_limit, seed, state, channels, head: _HeadFisher | None = None
) -> int:
    """Forward and backward passes until the deadline; returns the number of real tokens committed. A batch of
    several rows that runs out of memory makes the batches smaller (smaller_batch) and the rows not yet seen, that
    batch's included, are grouped again; a single row that does not fit is skipped.

    `head` adds the head's Fisher to its channel's pending sums after the backward pass, when the graph's saved
    tensors and the gradient of the logits are released and only the logits remain, so that its chunk never adds to
    the peak of the backward pass. A failure there discards the batch like any other."""
    tokens = batches_done = attempts = 0
    slowest = 0.0
    todo = batch_indices(examples, max_tokens, shuffle=True, seed=seed)
    while todo:
        if batches_done and (time.time() + slowest > deadline or (token_limit and tokens >= token_limit)):
            break
        if attempts and not batches_done and time.time() > deadline:
            break
        indices = todo.pop(0)
        attempts += 1
        started = time.time()
        input_ids, labels, mask = collate(examples, indices, device)
        state.mask, state.ids = mask, input_ids
        failure = None
        logits = loss = None
        try:
            logits = model(input_ids=input_ids, attention_mask=mask, use_cache=False).logits
            loss = _batch_loss(logits, labels, mask)
            if not bool(torch.isfinite(loss)) or not loss.requires_grad:
                raise FloatingPointError("loss is not finite or has no gradient path")
            if head is not None:
                head.before_backward(logits)
            loss.backward()
            if head is not None:
                head.after_backward(logits, labels, mask)
        except (torch.cuda.OutOfMemoryError, FloatingPointError) as error:
            failure = error.__class__
            logger.warning("sensitivity batch of %d rows skipped: %s", input_ids.shape[0], error)
        finally:
            state.mask = state.ids = None
            if head is not None:
                head.release()
            logits = loss = None
        if failure is not None:
            # after the handler, so that the exception's traceback no longer holds the batch's tensors
            for channel in channels:
                channel.discard()
            _free_memory(device)
            smaller = smaller_batch(len(indices), input_ids.numel(), max_tokens)
            if issubclass(failure, torch.cuda.OutOfMemoryError) and smaller is not None:
                max_tokens = smaller
                todo = regroup(examples, [indices, *todo], max_tokens, seed)
                logger.warning("sensitivity batches now %d tokens", max_tokens)
            continue
        for channel in channels:
            channel.commit()
        tokens += int(mask.sum())
        batches_done += 1
        slowest = max(slowest, time.time() - started)
    if batches_done == 0:
        raise RuntimeError("no sensitivity batch completed")
    logger.info("sensitivities from %d batches, %d tokens", batches_done, tokens)
    return tokens


def _free_memory(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
