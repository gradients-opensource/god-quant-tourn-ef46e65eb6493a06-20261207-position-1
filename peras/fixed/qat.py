"""Quantisation-aware training of the fixed-track student against the bf16 teacher.

Every quantised nn.Linear is replaced by a QuantLinear whose weight is produced by a GroupQuantizer in one of two
modes:

- latent: a float32 latent weight w, float32 scales s and fixed zero points z; the weight is
  bf16((clamp(round(w / bf16(s)) + z, 0, 2^b - 1) - z) * bf16(s)), with straight-through gradients for the
  roundings (to w inside the clip range, the learned-step-size gradient to s);
- frozen: fixed uint8 codes u; the weight is bf16((u - z) * bf16(s)), gradient to s only.

Both modes compute exactly the served arithmetic, so a latent model and its frozen export give the same outputs. All
other parameters (norm weights, biases, embeddings) are float32 masters whose bf16 rounding is what gets exported.

The codes can be re-rounded with error feedback (feedback_round) from the second moments of each layer's inputs
(layer_moments); the corrected value each code was rounded from is kept as a float16 seed, and a later switch to
latent mode starts from that value pulled into the code's cell instead of from the grid point.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import math
import random
import time
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from peras import feedback, memory
from peras.clock import Clock
from peras.contract import FixedSpec
from peras.cuda_health import is_out_of_memory
from peras.data import Example, batches
from peras.fixed.grid import (
    MIN_SCALE,
    QuantisedWeight,
    bf16_scale,
    group_importance,
    minmax_groups,
    round_to_grid,
    search_cells,
    search_groups,
    to_bf16_exact,
)
from peras.modelio import LM_HEAD_WEIGHT, WEIGHT_SUFFIX, BaseModel, decoder_layers, free_cuda_bytes, linear_modules
from peras.moments import FACTOR_WORKSPACE, GRAM_BYTES_PER_VALUE, Gram, gram_bytes, stacks
from peras.scoring import distillation_loss, loss_ratio, output_head, supervised_distillation_loss

logger = logging.getLogger("peras")

LATENT_BYTES_PER_WEIGHT = 16
FREE_STATE_BYTES = 12  # float32 gradient and two Adam moments of a free parameter
SCALE_STATE_BYTES = 8  # two Adam moments of a scale (its gradient exists in the probed step too)
LATENT_MEMORY_FRACTION = 0.6
LATENT_CELL_MARGIN = 0.5 - 1e-3
SEED_DTYPE = torch.float16
ROUND_WORKSPACE = 4  # float32 copies of a weight stack alive while it is rounded (weight, work, latent, codes, ...)
REFIT_WORKSPACE = 1  # one more copy while each group's grid is searched again (REFIT_GRIDS)
# float32 values per row alive while one group's candidate grids are searched and tried (grid._search_many,
# feedback.best_grid): about 4 x candidates x group for the trial rounding and 8 per tried grid; the bound for 3 bits
# (193 tried grids), group 128 and 8 candidates. Counted per row on top of the copies above
REFIT_ROW_VALUES = 6000
# F1b searches the grid (scale, zero point) of every group again on its error-compensated columns when the column loop
# reaches it (feedback.grid_refit_round); False keeps the grids F1a found (feedback.grid_round), as before
REFIT_GRIDS = True
# factorising an n x n second moment takes about n^2 (n + FACTOR_WIDTH) units: n^3 for the three triangular steps
# plus the per-matrix work in n^2 (float64 copies, checks); fitted on a CPU to widths 896 to 5,632 (_StackTimes)
FACTOR_WIDTH = 4096.0
PROBE_COLUMNS = 512  # columns of the warm-up rounding that also measures the fixed cost per column (_warm_up)
# F1b with REFIT_GRIDS: how many of the search's best grids per group are run through the group's own feedback
# (feedback.best_grid); 1 keeps the search's best. On 20 matrices of a real 360M model the output error of a layer
# fell by 3 % (2 bit) with 8 candidates on top of the 4 % of the pivot weights (_pivot_weights); 16 gave 0.6 % more
REFIT_CANDIDATES = 8
ADAM_EPS = 1e-12
EMBEDDINGS = "embeddings"  # optimiser group of the 2-D free tensors (embeddings, an untied head)

State = tuple[dict[str, QuantisedWeight], dict[str, torch.Tensor]]


@dataclass(frozen=True)
class TrainConfig:
    """Learning rates and loop settings. *_weight_lr and *_scale_lr are relative to each layer's median scale: an
    Adam step moves a latent weight or a scale by about that fraction of one quantisation step."""

    block_weight_lr: float = 0.05
    block_scale_lr: float = 0.01
    block_norm_lr: float = 1e-3
    block_tokens: int = 65536
    block_batch_tokens: int = 4096
    # the pipeline's F3 keeps the codes frozen (pipeline._distil); for distil(latent=True) the rate 0.02 raised the
    # training loss of a 360M model from 1.53 to 3.59 within 25 steps and of a fine-tuned 0.5B model from 1.48 to
    # 3.60, 0.002 did neither (r after 100 steps 1.208 and 1.926, frozen codes 1.218 and 1.914)
    distil_weight_lr: float = 0.002
    # F3 with latent weights in cell units instead of frozen codes, where memory allows (pipeline._stage_f3). Measured
    # as an emulation at the rate above, 100 CPU steps from the state after F1b: r 1.192 and 1.188 against 1.218 with
    # frozen codes on a 360M model, 1.883 against 1.914 on a fine-tuned 0.5B model. Off until a full GPU run
    # confirms it.
    distil_cells: bool = False
    distil_scale_lr: float = 0.005
    distil_norm_lr: float = 3e-4
    distil_bias_lr: float = 3e-4
    distil_embed_lr: float = 3e-5
    polish_scale_lr: float = 0.002
    polish_norm_lr: float = 5e-5
    polish_embed_lr: float = 5e-6
    ce_weight: float = 0.1
    batch_tokens: int = 4096
    min_batch_tokens: int = 256
    moment_batch_tokens: int = 8192  # padded tokens per forward pass of the input statistics (layer_moments)
    grad_clip: float = 1.0
    warmup_steps: int = 20
    min_lr_fraction: float = 0.05
    eval_fraction: float = 0.1
    eval_min_seconds: float = 5.0
    eval_cost_factor: float = 4.0
    eval_max_fraction: float = 0.5
    eval_seconds: float = 0.0  # measured seconds of one selection evaluation (0: unknown)
    seed: int = 0
    checkpointing: bool | None = None  # gradient checkpointing in F3/F4; None: on CUDA only (the step probe sets it)


@dataclass
class StageResult:
    """Outcome of a training stage: the selection r of the state the model holds on return."""

    r: float
    steps: int
    skipped: int
    improved: bool


# --------------------------------------------------------------------------------------------------------------
# quantised weight


def _latent_parts(latent, scale, zero, group):
    out_features, in_features = latent.shape
    s = bf16_scale(scale)[..., None]
    v = latent.view(out_features, in_features // group, group) / s
    return s, v, torch.round(v), zero.float()[..., None]


class _LatentQuant(torch.autograd.Function):
    """Served weight from a latent weight, with a straight-through gradient to the latent weight. The scale's gradient
    is the learned-step-size one, or with `cells` the one of frozen codes (code minus zero point): cell-unit latent
    weights follow their scale (GroupQuantizer.follow_scale), so a step of the scale moves the grid with the weights
    in it and not the weights across it."""

    @staticmethod
    def forward(ctx, latent, scale, zero, qmax, group, out_dtype, cells=False):
        ctx.save_for_backward(latent, scale, zero)
        ctx.qmax, ctx.group, ctx.cells = qmax, group, cells
        s, _, r, z = _latent_parts(latent, scale, zero, group)
        q = (r + z).clamp_(0, qmax) - z
        return to_bf16_exact(q * s).view_as(latent).to(out_dtype)

    @staticmethod
    def backward(ctx, grad):
        latent, scale, zero = ctx.saved_tensors
        s, v, r, z = _latent_parts(latent, scale, zero, ctx.group)
        shifted = r + z
        inside = (shifted >= 0) & (shifted <= ctx.qmax)
        g3 = grad.float().view_as(v)
        grad_latent = (g3 * inside).view_as(latent) if ctx.needs_input_grad[0] else None
        grad_scale = None
        if ctx.needs_input_grad[1]:
            q = shifted.clamp(0, ctx.qmax) - z
            grad_scale = (g3 * (q if ctx.cells else torch.where(inside, r - v, q))).sum(-1)
        return (grad_latent, grad_scale) + (None,) * (len(ctx.needs_input_grad) - 2)


class _FrozenQuant(torch.autograd.Function):
    """Served weight from fixed codes, gradient to the scales only."""

    @staticmethod
    def forward(ctx, codes, scale, zero, group, out_dtype):
        out_features, in_features = codes.shape
        q = codes.view(out_features, in_features // group, group).float() - zero.float()[..., None]
        ctx.save_for_backward(codes, zero)
        ctx.group = group
        return to_bf16_exact(q * bf16_scale(scale)[..., None]).view(out_features, in_features).to(out_dtype)

    @staticmethod
    def backward(ctx, grad):
        codes, zero = ctx.saved_tensors
        out_features, in_features = codes.shape
        q = codes.view(out_features, in_features // ctx.group, ctx.group).float() - zero.float()[..., None]
        grad_scale = (grad.float().view_as(q) * q).sum(-1) if ctx.needs_input_grad[1] else None
        return None, grad_scale, None, None, None


class GroupQuantizer(nn.Module):
    """Holds one quantised matrix and produces its served weight in latent or frozen mode."""

    def __init__(self, quantised: QuantisedWeight, bits: int, group: int):
        super().__init__()
        codes, zero, scale = quantised
        if codes.dim() != 2 or codes.shape[1] % group:
            raise ValueError(f"codes shape {tuple(codes.shape)} does not fit group size {group}")
        self.bits, self.group, self.qmax = bits, group, (1 << bits) - 1
        self.register_buffer("zero", zero.to(torch.uint8).clone())
        self.register_buffer("codes", codes.to(torch.uint8).clone())
        self.scale = nn.Parameter(bf16_scale(scale).to(codes.device))
        self.register_parameter("latent", None)
        self.register_buffer("seed", None, persistent=False)
        self.cells = False  # latent weights in cell units (to_latent(cells=True)); only read in latent mode

    @property
    def is_latent(self) -> bool:
        return self.latent is not None

    @torch.no_grad()
    def set_seed(self, values: torch.Tensor | None) -> None:
        """Keep `values` [out, in] (stored in float16 on this module's device) as the start of the latent weight, or
        forget the seed (None)."""
        if values is None:
            self.seed = None
            return
        shape = (self.zero.shape[0], self.zero.shape[1] * self.group)
        if tuple(values.shape) != shape:
            raise ValueError(f"seed shape {tuple(values.shape)} does not match the weight shape {shape}")
        self.seed = values.detach().to(self.zero.device, SEED_DTYPE)

    def forward(self, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """The served weight [out, in] in out_dtype (its values are bf16-exact)."""
        if self.latent is not None:
            return _LatentQuant.apply(self.latent, self.scale, self.zero, self.qmax, self.group, out_dtype, self.cells)
        return _FrozenQuant.apply(self.codes, self.scale, self.zero, self.group, out_dtype)

    @torch.no_grad()
    def current_codes(self) -> torch.Tensor:
        if self.latent is None:
            return self.codes
        return round_to_grid(self.latent, self.zero, self.scale, self.bits, self.group)

    @torch.no_grad()
    def _latent_from_codes(self, codes: torch.Tensor) -> torch.Tensor:
        out_features, in_features = codes.shape
        q = codes.view(out_features, in_features // self.group, self.group).float() - self.zero.float()[..., None]
        return (q * bf16_scale(self.scale)[..., None]).view(out_features, in_features)

    @torch.no_grad()
    def _latent_in_cells(self, values: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """The latent start for these codes: a value inside its code's rounding cell is kept (pulled LATENT_CELL_MARGIN
        inside the edge), any other value (outside the cell, as after a later stage changed the code, or not finite)
        starts at the grid point. The result rounds to exactly these codes."""
        out_features, in_features = codes.shape
        groups = in_features // self.group
        s = bf16_scale(self.scale)[..., None]
        q = codes.view(out_features, groups, self.group).float() - self.zero.float()[..., None]
        v = values.float().view(out_features, groups, self.group) / s
        inside = torch.isfinite(v) & ((v - q).abs() <= 0.5)
        pulled = torch.minimum(torch.maximum(v, q - LATENT_CELL_MARGIN), q + LATENT_CELL_MARGIN)
        return (torch.where(inside, pulled, q) * s).view(out_features, in_features)

    @torch.no_grad()
    def to_latent(self, cells: bool = False) -> None:
        """Switch to latent mode; the latent weight reproduces the current codes exactly. It starts from the seed
        where the seed lies in the current code's cell (see _latent_in_cells), else from the grid point. With `cells`
        the latent weight counts in units of its group's cell: the scale gets the gradient of frozen codes and the
        training step calls follow_scale after it has moved the scales."""
        self.cells = bool(cells)
        if self.latent is None:
            seed = self.seed
            if seed is not None and tuple(seed.shape) == tuple(self.codes.shape):
                start = self._latent_in_cells(seed, self.codes)
            else:
                start = self._latent_from_codes(self.codes)
            self.latent = nn.Parameter(start)
            self.codes = None

    @torch.no_grad()
    def to_frozen(self) -> None:
        """Switch to frozen mode with the codes the latent weight rounds to."""
        if self.latent is not None:
            self.codes = self.current_codes()
            self.latent = None
        self.cells = False

    @torch.no_grad()
    def follow_scale(self, before: torch.Tensor) -> None:
        """Cell-unit latent weights after a step that moved the scales from `before` (bf16-exact, [out, groups]):
        every latent weight is multiplied by its group's new scale over the old one, so its place inside its cell,
        and with it its code, stays where the latent weight's own step left it."""
        if self.latent is None:
            return
        ratio = bf16_scale(self.scale) / before
        out_features, in_features = self.latent.shape
        self.latent.data.view(out_features, in_features // self.group, self.group).mul_(ratio[..., None])

    @torch.no_grad()
    def clamp_scale(self) -> None:
        self.scale.data.nan_to_num_(nan=MIN_SCALE, posinf=MIN_SCALE, neginf=MIN_SCALE).clamp_(min=MIN_SCALE)

    @torch.no_grad()
    def export(self) -> QuantisedWeight:
        return QuantisedWeight(self.current_codes().clone(), self.zero.clone(), bf16_scale(self.scale))

    @torch.no_grad()
    def load(self, quantised: QuantisedWeight) -> None:
        codes, zero, scale = (t.to(self.zero.device) for t in quantised)
        self.zero.copy_(zero.to(torch.uint8))
        self.scale.data.copy_(bf16_scale(scale))
        if self.latent is None:
            self.codes.copy_(codes.to(torch.uint8))
        else:
            self.latent.data.copy_(self._latent_from_codes(codes.to(torch.uint8)))


class QuantLinear(nn.Linear):
    """An nn.Linear whose weight is computed by a GroupQuantizer; the bias is a free parameter."""

    def __init__(self, linear: nn.Linear, quantiser: GroupQuantizer, compute_dtype: torch.dtype):
        nn.Module.__init__(self)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.quant = quantiser
        if linear.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = linear.bias
        self.compute_dtype = compute_dtype

    @property
    def weight(self) -> torch.Tensor:
        return self.quant(self.compute_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if weight.dtype != x.dtype and not torch.is_autocast_enabled(x.device.type):
            weight = weight.to(x.dtype)
        bias = self.bias
        if bias is not None and bias.dtype != x.dtype and not torch.is_autocast_enabled(x.device.type):
            bias = bias.to(x.dtype)
        return F.linear(x, weight, bias)


# --------------------------------------------------------------------------------------------------------------
# installation, export, snapshots


def autocast_for(device) -> contextlib.AbstractContextManager:
    """bf16 autocast on CUDA, nothing elsewhere."""
    if torch.device(device).type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def device_of(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def quant_linears(model: nn.Module) -> dict[str, QuantLinear]:
    """{"<prefix>.weight": QuantLinear} for every installed quantised linear."""
    return {f"{name}{WEIGHT_SUFFIX}": m for name, m in model.named_modules() if isinstance(m, QuantLinear)}


def _initial_quantisation(weight: torch.Tensor, spec: FixedSpec, importance, name: str) -> QuantisedWeight:
    try:
        return search_groups(weight, spec.weight_bits, spec.group_size, importance, symmetric=spec.symmetric)
    except (RuntimeError, ValueError) as exc:
        logger.warning("grid search failed on %s (%s): using min-max rounding", name, exc)
        return minmax_groups(weight, spec.weight_bits, spec.group_size, symmetric=spec.symmetric)


def quantise_model(
    model: nn.Module,
    base: BaseModel,
    spec: FixedSpec,
    init: Mapping[str, QuantisedWeight] | None = None,
    importance: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, QuantLinear]:
    """Replace every quantised linear of the model by a frozen QuantLinear, initialised from `init` where given and
    by the grid search (column-weighted by `importance` where given) elsewhere; then make all remaining floating
    parameters float32 masters. Returns the installed modules by tensor name."""
    installed: dict[str, QuantLinear] = {}
    for name in list(linear_modules(model, base)):
        prefix = name[: -len(WEIGHT_SUFFIX)]
        linear = model.get_submodule(prefix)
        device = linear.weight.device
        quantised = (init or {}).get(name)
        if quantised is None:
            quantised = _initial_quantisation(linear.weight.detach(), spec, (importance or {}).get(name), name)
        if tuple(quantised.codes.shape) != tuple(linear.weight.shape):
            raise ValueError(f"{name}: codes shape {tuple(quantised.codes.shape)} != {tuple(linear.weight.shape)}")
        quantiser = GroupQuantizer(
            QuantisedWeight(*(t.to(device) for t in quantised)), spec.weight_bits, spec.group_size
        )
        compute_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        replacement = QuantLinear(linear, quantiser, compute_dtype)
        parent_name, _, child = prefix.rpartition(".")
        setattr(model.get_submodule(parent_name) if parent_name else model, child, replacement)
        installed[name] = replacement
    model.float()
    model.peras_base = base
    return installed


def _find_tensor(model: nn.Module, name: str) -> torch.Tensor | None:
    for getter in (model.get_parameter, model.get_buffer):
        try:
            return getter(name)
        except AttributeError:
            continue
    return None


def free_tensor_names(base: BaseModel) -> list[str]:
    """The input model's tensors written as bf16: everything not quantised, minus a tied model's head."""
    quantised = set(base.quantised_names())
    return [n for n in base.tensors if n not in quantised and not (base.tied and n == LM_HEAD_WEIGHT)]


def _free_tensors(model: nn.Module, base: BaseModel) -> dict[str, torch.Tensor]:
    found: dict[str, torch.Tensor] = {}
    for name in free_tensor_names(base):
        tensor = _find_tensor(model, name)
        if tensor is None or tuple(tensor.shape) != base.tensors[name].shape:
            logger.warning("tensor %s has no counterpart of the right shape in the model", name)
            continue
        found[name] = tensor
    return found


@torch.no_grad()
def export_state(model: nn.Module, base: BaseModel | None = None) -> State:
    """(layers, free tensors) on the CPU, ready for write_checkpoint and load_state: codes, zero points and bf16
    scales of every QuantLinear, and the bf16 values of every free tensor the model holds."""
    base = base or model.peras_base
    layers = {name: QuantisedWeight(*(t.cpu() for t in m.quant.export())) for name, m in quant_linears(model).items()}
    free = {name: t.detach().to("cpu", torch.bfloat16) for name, t in _free_tensors(model, base).items()}
    return layers, free


@torch.no_grad()
def load_state(model: nn.Module, state: State, base: BaseModel | None = None) -> None:
    """Put a state from export_state back into the model (in its current latent or frozen modes)."""
    base = base or model.peras_base
    layers, free = state
    for name, module in quant_linears(model).items():
        module.quant.load(layers[name])
    targets = _free_tensors(model, base)
    for name, value in free.items():
        if name in targets:
            targets[name].data.copy_(value.to(targets[name].device, targets[name].dtype))


def set_mode(model: nn.Module, latent: bool, cells: bool = False) -> None:
    for module in quant_linears(model).values():
        if latent:
            module.quant.to_latent(cells)
        else:
            module.quant.to_frozen()


def latent_memory_ok(model: nn.Module, device, extra_bytes_per_weight: float = 0.0) -> bool:
    """Whether latent weights, their gradients and Adam states for every quantised linear, plus extra_bytes_per_weight
    of anything else still to be allocated, fit in free memory (on CUDA read after emptying the cache)."""
    weights = sum(m.in_features * m.out_features for m in quant_linears(model).values())
    needed = (LATENT_BYTES_PER_WEIGHT + extra_bytes_per_weight) * weights
    device = torch.device(device)
    if device.type == "cuda":
        free = free_cuda_bytes(device)
    else:
        free = memory.available_bytes()  # the container's limit counts, not only the host's free memory
    return needed <= LATENT_MEMORY_FRACTION * free


# --------------------------------------------------------------------------------------------------------------
# evaluation


def _free_masters(model: nn.Module) -> list[nn.Parameter]:
    quant_ids = {id(p) for m in quant_linears(model).values() for p in m.quant.parameters()}
    return [p for p in model.parameters() if id(p) not in quant_ids and p.dtype == torch.float32]


@torch.no_grad()
def evaluate_ratio(model: nn.Module, selection: list[Example], max_tokens: int = 16384) -> float:
    """r of the model as it would be served (free tensors rounded to bf16) on the selection rows; inf when not
    finite."""
    device = device_of(model)
    was_training = model.training
    masters = [(p, p.data.clone()) for p in _free_masters(model)]
    model.eval()
    try:
        for p, _ in masters:
            p.data.copy_(to_bf16_exact(p.data))
        r = _ratio_with_backoff(model, selection, device, max_tokens)
    finally:
        for p, saved in masters:
            p.data.copy_(saved)
        model.train(was_training)
    return r if math.isfinite(r) else math.inf


def _ratio_with_backoff(model, selection, device, max_tokens: int) -> float:
    """loss_ratio, halving the batch size on out-of-memory down to one example per batch."""
    while True:
        try:
            with autocast_for(device):
                return loss_ratio(model, selection, device, max_tokens)[0]
        except RuntimeError as exc:
            if not is_out_of_memory(exc) or max_tokens <= 1:
                raise
        _release_memory(device)
        max_tokens //= 2
        logger.warning("evaluation out of memory: batch tokens now %d", max_tokens)


# --------------------------------------------------------------------------------------------------------------
# input statistics and error-feedback rounding


@dataclass
class LayerMoments:
    """Input statistics of the quantised linears: the mean squared input per column of every layer (CPU float32, the
    grid search's column importance) and the accumulated second moment of the layers granted one."""

    diagonal: dict[str, torch.Tensor]
    grams: dict[str, Gram] = field(default_factory=dict)
    tokens: int = 0
    seconds: float = 0.0


def _decoder_body(model: nn.Module) -> nn.Module:
    """The model without its output head where the architecture exposes one (no vocabulary-sized logits), else the
    model itself."""
    getter = getattr(model, "get_decoder", None)
    if callable(getter):
        try:
            body = getter()
        except (AttributeError, NotImplementedError, TypeError, ValueError):
            body = None
        if isinstance(body, nn.Module) and body is not model:
            return body
    return model


def _row_weights(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor | None:
    """The attention mask as one weight per input row, or None when the layer sees a different set of rows (a routed
    expert, for instance), whose rows then all count."""
    rows = x.numel() // max(1, x.shape[-1])
    return mask.reshape(-1) if mask.numel() == rows else None


class _MomentHooks:
    """Forward pre-hooks that feed every quantised linear's input rows into a Gram or a sum of squares."""

    def __init__(self, linears: Mapping[str, nn.Linear], granted: Collection[str], device):
        chosen = set(granted)
        self.grams = {name: Gram(linears[name].in_features, device) for name in linears if name in chosen}
        self.squares = {
            name: torch.zeros(m.in_features, device=device, dtype=torch.float32)
            for name, m in linears.items()
            if name not in self.grams
        }
        self.counts = dict.fromkeys(self.squares, 0.0)
        self.mask: torch.Tensor | None = None
        self.handles = [module.register_forward_pre_hook(self._hook_for(name)) for name, module in linears.items()]

    def _hook_for(self, name: str):
        def hook(module, args):
            x = args[0].detach()
            weights = _row_weights(x, self.mask) if self.mask is not None else None
            if name in self.grams:
                self.grams[name].add(x, weights)
                return
            flat = x.reshape(-1, x.shape[-1])
            if weights is not None:
                flat = flat[weights > 0]
            flat = flat.to(self.squares[name].device, torch.float32)
            self.squares[name].add_((flat * flat).sum(0))
            self.counts[name] += float(flat.shape[0])

        return hook

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def diagonal(self) -> dict[str, torch.Tensor]:
        result = {name: gram.diagonal().to(torch.float32) for name, gram in self.grams.items()}
        for name, total in self.squares.items():
            result[name] = (total / max(1.0, self.counts[name])).to("cpu", torch.float32)
        return result


@torch.no_grad()
def layer_moments(
    model: nn.Module,
    base: BaseModel,
    examples: list[Example],
    granted: Collection[str],
    *,
    min_tokens: int,
    max_tokens: int,
    seconds: float,
    hard_seconds: float,
    batch_tokens: int = 8192,
) -> LayerMoments:
    """Forward-only passes of the model over shuffled batches of the examples, every real (unpadded) token counting
    once: the squared input per column of every quantised linear and, for the names in `granted`, the full second
    moment on the model's device. Stops after max_tokens real tokens, or once min_tokens are in and `seconds` have
    passed, and after `hard_seconds` in any case."""
    linears = linear_modules(model, base)
    device = device_of(model)
    body = _decoder_body(model)
    hooks = _MomentHooks(linears, granted, device)
    started, tokens = time.time(), 0
    try:
        for input_ids, _, mask in batches(examples, batch_tokens, device, shuffle=True):
            hooks.mask = mask
            with autocast_for(device):
                body(input_ids=input_ids, attention_mask=mask, use_cache=False)
            tokens += int(mask.sum())
            elapsed = time.time() - started
            if tokens >= max_tokens or elapsed >= hard_seconds or (tokens >= min_tokens and elapsed >= seconds):
                break
    finally:
        hooks.remove()
    grams = {name: gram for name, gram in hooks.grams.items() if gram.weight > 0}
    return LayerMoments(hooks.diagonal(), grams, tokens, time.time() - started)


@dataclass
class FeedbackOutcome:
    """What feedback_round did: the layers it re-rounded (each finished stack's layers, all or none of a stack), their
    corrected values (float16, CPU) as latent seeds when asked for, the seconds spent, the total projected once the
    first stack was measured (_windowed), the number of layers it planned to re-round (those with a Gram), and whether
    every planned stack was attempted (complete; False when the window ended first and the layers not reached kept
    their codes and grids)."""

    layers: list[str]
    seeds: dict[str, torch.Tensor]
    seconds: float
    projected: float
    complete: bool
    planned: int = 0


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _feedback_plan(shapes: dict[str, tuple[int, int]], memory_bytes: float) -> list[list[str]]:
    """moments.stacks per shape, each stack's factors and rounding workspace within memory_bytes after the float64
    workspace of factorising the widest matrix."""
    widest = max((columns for _, columns in shapes.values()), default=0)
    available = memory_bytes - FACTOR_WORKSPACE * gram_bytes(widest)
    by_shape: dict[tuple[int, int], dict[str, tuple[int, int]]] = {}
    for name, shape in shapes.items():
        by_shape.setdefault(shape, {})[name] = shape
    plan: list[list[str]] = []
    for (rows, columns), members in by_shape.items():
        values = ROUND_WORKSPACE * columns
        if REFIT_GRIDS:
            values += REFIT_WORKSPACE * columns + REFIT_ROW_VALUES
        per_matrix = gram_bytes(columns) + GRAM_BYTES_PER_VALUE * rows * values
        capacity = max(1, int(available // per_matrix))
        plan.extend(stacks(members, set(members), capacity * gram_bytes(columns)))
    return plan


def _stack_cost(shapes: dict[str, tuple[int, int]], stack: list[str]) -> float:
    """Relative cost of factorising and rounding a stack: about n^3 per factorisation, rows x n^2 per rounding."""
    rows, columns = shapes[stack[0]]
    return len(stack) * float(columns) * columns * (2.0 * columns + rows)


def _weights_per_cost(shapes: dict[str, tuple[int, int]], stack: list[str]) -> float:
    """Weights a stack re-rounds per unit of _stack_cost: rows / (n x (2 n + rows)) for its [rows, n] matrices."""
    rows, columns = shapes[stack[0]]
    return rows / (float(columns) * (2.0 * columns + rows))


def _feedback_order(shapes: dict[str, tuple[int, int]], plan: list[list[str]]) -> list[list[str]]:
    """The plan's stacks in decreasing order of weights per unit of estimated cost (_weights_per_cost), ties in the
    plan's order, so that a pass cut short by its window has re-rounded as many weights as its time allowed: matrices
    with many rows and a narrow input first (in a transformer the MLP gate and up projections, then the square
    attention projections, then the narrow key and value projections), the wide-input down projection last."""
    return sorted(plan, key=lambda stack: -_weights_per_cost(shapes, stack))


class _StackTimes:
    """Seconds of a stack of k [rows, n] matrices, estimated from the stacks measured so far in three parts:

    - factorisation, k x n^2 x (n + FACTOR_WIDTH) at the factorisation seconds per unit measured so far,
    - a fixed cost per column of the rounding loop (its small operations on one column of every row of the stack),
      `per_column` seconds measured by the warm-up (_warm_up) on a stack of one row,
    - the rest of the rounding, k x rows x n at the seconds per unit measured so far (the fixed part taken out);
    a stack of a shape measured before is estimated from the latest stack of that shape instead (estimate).

    The factorisation and the rounding are timed apart because their ratio differs between machines (thread count,
    float64 speed) and between shapes: one rate per unit of n^2 (2 n + rows), as before, took the time of the first
    stack (narrow matrices with many rows, where the per-element work of the column loop dominates) for the rate of
    the wide down projection (where the factorisation dominates) and projected 9.8 times the real total on a 0.5e9
    model."""

    def __init__(self, per_column: float):
        self.per_column = max(0.0, per_column)
        self.factor_seconds = self.factor_work = self.round_seconds = self.round_work = 0.0
        # the latest measured stack of each shape (rows, n): (factorisation s, matrices, rounding s, matrices)
        self.latest: dict[tuple[int, int], tuple[float, int, float, int]] = {}

    @staticmethod
    def _factor_work(columns: int, count: int) -> float:
        return count * float(columns) * columns * (columns + FACTOR_WIDTH)

    def add(self, rows: int, columns: int, factored: int, rounded: int, factor_s: float, round_s: float) -> None:
        """Record a stack whose `factored` matrices were factorised in factor_s seconds and whose `rounded` matrices
        were rounded in round_s seconds."""
        self.factor_seconds += max(0.0, factor_s)
        self.factor_work += self._factor_work(columns, factored)
        if rounded:
            self.round_seconds += max(0.0, round_s - self.per_column * columns)
            self.round_work += float(rounded) * rows * columns
        if factored and rounded:
            self.latest[(rows, columns)] = (max(0.0, factor_s), factored, max(0.0, round_s), rounded)

    @property
    def measured(self) -> bool:
        return self.factor_work > 0

    def estimate(self, rows: int, columns: int, count: int) -> float:
        """A stack of a shape measured before is estimated from the latest stack of that shape alone (its seconds per
        matrix, the fixed part per column kept once): its own work on this machine, which no work model has to carry
        over from other shapes, and without the one-off costs that an earlier stack of the shape, the first of the
        pass for instance, may have paid. Other shapes use the rates of all the stacks measured so far."""
        same = self.latest.get((rows, columns))
        if same is not None:
            factor_s, factored, round_s, rounded = same
            fixed = min(round_s, self.per_column * columns)
            return factor_s / factored * count + fixed + (round_s - fixed) / rounded * count
        factor = self.factor_seconds / self.factor_work * self._factor_work(columns, count) if self.factor_work else 0.0
        rounding = self.round_seconds / self.round_work * count * rows * columns if self.round_work else 0.0
        return factor + self.per_column * columns + rounding


StackRun = Callable[[int], "tuple[float, float, int, int] | None"]


def _windowed(
    stacks_: list[tuple[int, int, int]],
    seconds: float,
    warm_up: Callable[[], float],
    run: StackRun,
    now: Callable[[], float],
) -> tuple[float, float, bool]:
    """The window of feedback_round over stacks_ [(rows, n, matrices)] in their order. warm_up() runs first, inside
    the window, and returns the seconds per column of the rounding loop (_StackTimes); run(index) rounds one stack and
    returns (factorisation seconds, rounding seconds, matrices factorised, matrices rounded), or None when it failed.
    The first stack always runs, and so does every stack until one has been measured; each later stack runs only when
    its estimate (_StackTimes) ends inside the window (one that would end after it is passed over and the stacks
    after it are still tried), and the pass stops once the window has passed. Returns (seconds spent, projected total
    once the first stack was measured: the time spent until then plus the estimates of all later stacks, complete)."""
    started, projected, complete = now(), 0.0, True
    times = _StackTimes(warm_up() if stacks_ else 0.0)
    for index, (rows, columns, count) in enumerate(stacks_):
        if index:
            elapsed = now() - started
            if elapsed >= seconds:
                complete = False
                break
            if times.measured and elapsed + times.estimate(rows, columns, count) > seconds:
                complete = False
                continue
        measured = run(index)
        if measured is not None:
            times.add(rows, columns, measured[2], measured[3], measured[0], measured[1])
        if index == 0:
            later = sum(times.estimate(r, n, k) for r, n, k in stacks_[1:])
            projected = now() - started + later
    return now() - started, projected, complete


def _warm_up(device: torch.device, bits: int, group: int, symmetric: bool, now: Callable[[], float]) -> float:
    """One-off costs of the first stack, paid before the timed stacks, and the fixed seconds per column of the
    rounding loop: a small factorisation (lazy initialisation of the linear algebra library, of the solver and matrix
    product handles on CUDA) and a rounding with error feedback of a stack of one row and PROBE_COLUMNS columns in the
    mode F1b uses (first kernels, work buffers), then the same rounding timed. Uses its own random generator, so the
    global one is left as it was."""
    columns = max(2 * group, PROBE_COLUMNS - PROBE_COLUMNS % group)
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(2 * columns, columns, generator=generator).to(device)
    upper = feedback.inverse_factor(x.T @ x, float(x.shape[0]))
    if upper is None:
        return 0.0
    weight = torch.randn(1, 1, columns, generator=generator).to(device)
    found = search_cells(weight.view(1, columns // group, group), bits, symmetric=symmetric)
    zero, scale = found[1].view(1, 1, -1), found[0].view(1, 1, -1)

    def search(cells: torch.Tensor, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return search_cells(cells, bits, symmetric=symmetric, candidates=REFIT_CANDIDATES)

    def round_once() -> None:
        if REFIT_GRIDS:
            feedback.grid_refit_round(weight, zero, scale, bits, group, search, upper[None])
        else:
            feedback.grid_round(weight, zero, scale, bits, group, upper[None])
        _sync(device)

    round_once()
    started = now()
    round_once()
    return max(0.0, now() - started) / columns


@dataclass
class _Factored:
    """A stack after its factorisation: the layers whose factor succeeded and their upper factors [k, n, n] (float32,
    on the Grams' device)."""

    names: list[str]
    upper: torch.Tensor | None


def _factor_stack(grams: dict[str, Gram], stack: list[str]) -> _Factored:
    """Factorise the stack's second moments; each Gram is released once factorised and a failing factorisation leaves
    that layer out."""
    first = grams[stack[0]]
    device, columns = first.sum.device, first.sum.shape[0]
    del first
    upper = torch.empty(len(stack), columns, columns, device=device, dtype=torch.float32)
    kept: list[str] = []
    for name in stack:
        gram = grams.pop(name)
        try:
            factor = gram.factor()
        except Exception as exc:
            logger.warning("factorising the second moment of %s failed, its codes stay: %s", name, exc)
            factor = None
        del gram
        if factor is not None:
            upper[len(kept)].copy_(factor)
            kept.append(name)
        del factor
    if not kept:
        return _Factored([], None)
    return _Factored(kept, upper[: len(kept)])


def _pivot_weights(upper: torch.Tensor) -> list[torch.Tensor]:
    """Per matrix of a stack of upper factors [k, n, n], the weight of each column's rounding error inside the
    feedback recursion: 1 / U_jj^2. The output error of a layer is the sum over columns of (error_j / U_jj)^2, where
    error_j is what column j is off after the corrections fed forward from the columns before it; the diagonal of
    the second moment, the weight F1a uses, is the weight of a column rounded with no feedback at all."""
    pivots = torch.diagonal(upper, dim1=-2, dim2=-1).to(torch.float64)
    return list((1.0 / pivots.square()).to(torch.float32))


def _stack_search(importance: list[torch.Tensor], bits: int, group: int, symmetric: bool, device, candidates: int = 1):
    """The search of feedback.grid_refit_round for one stack: grid.search_cells on all rows of all its matrices at
    once, each matrix's columns weighted by its own importance (grid.group_importance; unweighted ones get weight 1,
    which leaves their search unchanged). With candidates > 1 the search returns that many grids per row, best
    first, and feedback.best_grid chooses among them."""
    columns = importance[0].numel()
    weights = [group_importance(d, columns, group, device) for d in importance]
    if all(w is None for w in weights):
        stacked = None
    else:
        ones = torch.ones(columns // group, group, device=device)
        stacked = torch.stack([ones if w is None else w for w in weights])  # [k, n / group, group]

    def search(cells: torch.Tensor, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        weight = None if stacked is None else stacked[:, None, index, :]  # [k, 1, group]
        return search_cells(cells, bits, weight, symmetric=symmetric, candidates=candidates)

    return search


def _round_factored(
    modules: Mapping[str, QuantLinear],
    source: Mapping[str, torch.Tensor],
    factored: _Factored,
    keep_seeds: bool = True,
    symmetric: bool = False,
) -> tuple[list[str], dict[str, torch.Tensor]]:
    """Round the original weights of a factorised stack with error feedback on the Grams' device in float32: on grids
    searched again group by group (feedback.grid_refit_round) when REFIT_GRIDS, else on the current grids
    (feedback.grid_round). The codes, and with REFIT_GRIDS the zero points and scales, are loaded into the student
    once everything else has succeeded (all of them moved to the student's device before the first is written).
    Returns the re-rounded layers and, when keep_seeds, their corrected values (float16, CPU) by name."""
    kept, upper = factored.names, factored.upper
    device = upper.device
    quantisers = [modules[name].quant for name in kept]
    weight = torch.stack([source[name].detach().to(device, torch.float32) for name in kept])
    weight = torch.nan_to_num(weight, nan=0.0, posinf=0.0, neginf=0.0)
    zero = torch.stack([q.zero.to(device) for q in quantisers])
    scale = torch.stack([bf16_scale(q.scale.detach()).to(device) for q in quantisers])
    bits, group = quantisers[0].bits, quantisers[0].group
    refit = REFIT_GRIDS
    if refit:
        search = _stack_search(_pivot_weights(upper), bits, group, symmetric, device, REFIT_CANDIDATES)
        codes, zero, scale, latent = feedback.grid_refit_round(weight, zero, scale, bits, group, search, upper)
    else:
        codes, latent = feedback.grid_round(weight, zero, scale, bits, group, upper)
    del weight, upper
    factored.upper = None
    seeds = {name: latent[index].to("cpu", SEED_DTYPE) for index, name in enumerate(kept)} if keep_seeds else {}
    del latent
    moved = [
        (codes[index].to(q.codes.device), zero[index].to(q.zero.device), scale[index].to(q.scale.device))
        for index, q in enumerate(quantisers)
    ]
    del codes, zero, scale
    for quantiser, (codes_i, zero_i, scale_i) in zip(quantisers, moved):
        quantiser.codes.copy_(codes_i)
        if refit:
            quantiser.zero.copy_(zero_i)
            quantiser.scale.data.copy_(scale_i)
    return kept, seeds


@torch.no_grad()
def feedback_round(
    model: nn.Module,
    source: Mapping[str, torch.Tensor],
    grams: dict[str, Gram],
    memory_bytes: float,
    seconds: float,
    keep_seeds: bool = True,
    now: Callable[[], float] = time.time,
    symmetric: bool = False,
) -> FeedbackOutcome:
    """Re-round the codes of every frozen quantised linear that has a Gram with error feedback, stack by stack of
    equal shapes: with REFIT_GRIDS the grid of every group is searched again on its error-compensated columns when the
    column loop reaches it (as F1a searched it: the diagonal of the layer's second moment as importance, `symmetric`
    as the task's format says) and the layer's zero points and scales become the searched ones; without it the grids
    stay. source maps each name to the original weight; every Gram used is removed from `grams`. Layers whose
    factorisation fails keep their codes and grids, and so do the layers of a stack whose rounding fails (out of
    memory, for instance); the other stacks go on.

    Order: the stacks run in decreasing order of weights re-rounded per unit of estimated cost (_feedback_order:
    matrices with many rows and a narrow input first, wide-input matrices last), so that a partial pass covers as many
    weights per second as possible. Window (_windowed): a warm-up (_warm_up) pays the one-off costs first; the first
    stack always runs and is timed, and `projected` is the time until then plus the estimates of the later stacks
    (_StackTimes). Each later stack runs only when its estimate ends inside `seconds`; one that would end after is
    passed over and the stacks after it are still tried, and the pass stops once `seconds` have passed. A stack is
    atomic (its codes and grids change together or not at all); the stacks finished are kept and the layers not
    reached keep their codes and grids (complete is then False). The corrected values are returned only when
    keep_seeds; `now` is the clock (seconds)."""
    modules = quant_linears(model)
    shapes = {
        name: (m.out_features, m.in_features)
        for name, m in modules.items()
        if name in grams and name in source and not m.quant.is_latent
    }
    plan = _feedback_order(shapes, _feedback_plan(shapes, memory_bytes))
    layers: list[str] = []
    seeds: dict[str, torch.Tensor] = {}

    def warm_up() -> float:
        first = modules[plan[0][0]].quant
        device = grams[plan[0][0]].sum.device
        try:
            return _warm_up(device, first.bits, first.group, symmetric, now)
        except Exception as exc:
            logger.warning("feedback warm-up failed (%s): no fixed cost per column in the estimates", exc)
            return 0.0

    def run(index: int) -> tuple[float, float, int, int] | None:
        stack = plan[index]
        device = grams[stack[0]].sum.device
        failure, factored = None, None
        try:
            begun = now()
            factored = _factor_stack(grams, stack)
            _sync(device)
            factored_at = now()
            count = len(factored.names)
            rounded, stack_seeds = (
                _round_factored(modules, source, factored, keep_seeds, symmetric) if count else ([], {})
            )
            factored = None
            _sync(device)
            measured = (factored_at - begun, now() - factored_at, count, len(rounded))
        except Exception as exc:
            failure = str(exc)
        if failure is not None:
            # after the handler, so that the exception's traceback no longer holds the stack's tensors
            logger.warning("feedback rounding of %d layers failed, their codes stay: %s", len(stack), failure)
            factored = None
            for name in stack:
                grams.pop(name, None)
            gc.collect()
            _release_memory(device)
            return None
        layers.extend(rounded)
        seeds.update(stack_seeds)
        return measured

    stacks_ = [(*shapes[stack[0]], len(stack)) for stack in plan]
    spent, projected, complete = _windowed(stacks_, seconds, warm_up, run, now)
    return FeedbackOutcome(layers, seeds, spent, projected, complete, len(shapes))


# --------------------------------------------------------------------------------------------------------------
# optimisation helpers


def _median_scale(module: QuantLinear) -> float:
    return max(MIN_SCALE, float(module.quant.scale.detach().float().median()))


def _param_groups(
    model: nn.Module,
    modules: Mapping[str, QuantLinear],
    *,
    latent_lr: float,
    scale_lr: float,
    norm_lr: float,
    bias_lr: float,
    embed_lr: float,
    others: list[tuple[str, nn.Parameter]],
) -> list[dict]:
    """Optimiser groups: per quantised linear its latent weight and scales (rates relative to its median scale),
    then norm weights, biases and 2-D free tensors. Only grouped parameters require gradients afterwards."""
    model.requires_grad_(False)
    groups: list[dict] = []
    for module in modules.values():
        reference = _median_scale(module)
        if latent_lr > 0 and module.quant.latent is not None:
            groups.append({"params": [module.quant.latent], "lr": latent_lr * reference})
        if scale_lr > 0:
            groups.append({"params": [module.quant.scale], "lr": scale_lr * reference})
    norms, biases, embeds = [], [], []
    for name, param in others:
        if not param.is_floating_point():
            continue
        if name.endswith(".bias"):
            biases.append(param)
        elif param.dim() >= 2:
            embeds.append(param)
        else:
            norms.append(param)
    for params, lr, kind in ((norms, norm_lr, "norms"), (biases, bias_lr, "biases"), (embeds, embed_lr, EMBEDDINGS)):
        if params and lr > 0:
            groups.append({"params": params, "lr": lr, "kind": kind})
    for group in groups:
        group["base_lr"] = group["lr"]
        for param in group["params"]:
            param.requires_grad_(True)
    return groups


def _free_named_parameters(module: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """Named parameters of module that are not owned by a GroupQuantizer (shared parameters once)."""
    quant_ids = {id(p) for m in module.modules() if isinstance(m, GroupQuantizer) for p in m.parameters()}
    return [(name, p) for name, p in module.named_parameters() if id(p) not in quant_ids]


def _set_lr(optimiser: torch.optim.Optimizer, step: int, fraction: float, config: TrainConfig) -> None:
    warm = min(1.0, (step + 1) / max(1, config.warmup_steps))
    floor = config.min_lr_fraction
    cosine = floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, fraction))))
    for group in optimiser.param_groups:
        group["lr"] = group["base_lr"] * warm * cosine


def _optimiser(groups: list[dict]) -> torch.optim.Optimizer:
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=ADAM_EPS, weight_decay=0.0)


def _clamp_scales(modules: Mapping[str, QuantLinear]) -> None:
    for module in modules.values():
        module.quant.clamp_scale()


def _apply_step(optimiser, params, modules, config) -> bool:
    """Clip, step and keep scales positive; False (and no step) when the gradient is not finite. Cell-unit latent
    weights then follow the scales the step moved."""
    norm = torch.nn.utils.clip_grad_norm_(params, config.grad_clip)
    if not torch.isfinite(norm):
        optimiser.zero_grad(set_to_none=True)
        return False
    followers = [m.quant for m in modules.values() if m.quant.cells and m.quant.is_latent]
    before = [bf16_scale(quant.scale.detach()) for quant in followers]
    optimiser.step()
    optimiser.zero_grad(set_to_none=True)
    _clamp_scales(modules)
    for quant, old in zip(followers, before, strict=True):
        quant.follow_scale(old)
    return True


def _release_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------------------------------
# block-wise reconstruction


class _Stop(Exception):
    """Raised from the last block's pre-hook to end a capture forward pass early."""


@dataclass
class _Capture:
    hidden: torch.Tensor
    mask: torch.Tensor
    calls: list[tuple[tuple, dict]]


def _move(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_move(v, device) for v in value)
    if isinstance(value, list):
        return [_move(v, device) for v in value]
    if isinstance(value, dict):
        return {k: _move(v, device) for k, v in value.items()}
    return value


def _run_block(layer: nn.Module, hidden: torch.Tensor, call: tuple[tuple, dict], device) -> torch.Tensor:
    args, kwargs = call
    with autocast_for(device):
        out = layer(hidden, *args, **kwargs)
    return out[0] if isinstance(out, (tuple, list)) else out


@torch.no_grad()
def _capture(teacher: nn.Module, layers: list[nn.Module], sample: list[Example], max_tokens: int) -> list[_Capture]:
    """For each batch of the sample: the first block's input and every block's other arguments, recorded from a
    real teacher forward pass so that masks and positional inputs are whatever the architecture passes."""
    device = device_of(teacher)
    captures: list[_Capture] = []
    for input_ids, _, mask in batches(sample, max_tokens, device, shuffle=False):
        calls: list[tuple[tuple, dict] | None] = [None] * len(layers)
        first: dict[str, torch.Tensor] = {}

        def hook_for(index: int):
            def hook(module, args, kwargs):
                kwargs = dict(kwargs)
                hidden = args[0] if args else kwargs.pop("hidden_states")
                if index == 0:
                    first["hidden"] = hidden.detach()
                kwargs.pop("past_key_values", None)
                kwargs.pop("past_key_value", None)
                calls[index] = (tuple(args[1:]), kwargs)
                if index == len(layers) - 1:
                    raise _Stop

            return hook

        handles = [layer.register_forward_pre_hook(hook_for(i), with_kwargs=True) for i, layer in enumerate(layers)]
        try:
            with autocast_for(device):
                teacher(input_ids=input_ids, attention_mask=mask, use_cache=False)
        except _Stop:
            pass
        finally:
            for handle in handles:
                handle.remove()
        if "hidden" not in first or any(call is None for call in calls):
            raise RuntimeError("the teacher's forward pass did not call every decoder block")
        captures.append(_Capture(first["hidden"], mask, calls))
    return captures


def _sample(examples: list[Example], tokens: int, seed: int) -> list[Example]:
    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)
    chosen, total = [], 0
    for index in order:
        if total >= tokens:
            break
        chosen.append(examples[index])
        total += len(examples[index].input_ids)
    return chosen


def _masked_mse(out: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    diff = out.float() - target.float()
    weights = mask.to(diff.dtype)[..., None]
    return (diff * diff * weights).sum() / (weights.sum() * diff.shape[-1]).clamp_min(1.0)


@torch.no_grad()
def _block_pass(layer, inputs, targets, masks, calls, device, store_dtype) -> tuple[float, list[torch.Tensor]]:
    """Mean reconstruction loss over the cached batches and the block's outputs."""
    outputs, total = [], 0.0
    for hidden, target, mask, call in zip(inputs, targets, masks, calls):
        out = _run_block(layer, hidden, call, device)
        total += float(_masked_mse(out, target, mask))
        outputs.append(out.to(store_dtype))
    return total / max(1, len(inputs)), outputs


def _train_block(layer, inputs, targets, masks, calls, clock, deadline, config, store_dtype):
    """Train one block's latent weights, scales and other parameters to reproduce the teacher block; keep the
    result only when its loss is lower. Returns (loss before, loss after, block outputs)."""
    device = inputs[0].device
    modules = {name: m for name, m in quant_linears(layer).items()}
    before_state = {k: v.detach().clone() for k, v in layer.state_dict().items()}
    before, outputs = _block_pass(layer, inputs, targets, masks, calls, device, store_dtype)
    set_mode(layer, latent=True)
    groups = _param_groups(
        layer,
        modules,
        latent_lr=config.block_weight_lr,
        scale_lr=config.block_scale_lr,
        norm_lr=config.block_norm_lr,
        bias_lr=config.block_norm_lr,
        embed_lr=0.0,
        others=_free_named_parameters(layer),
    )
    params = [p for g in groups for p in g["params"]]
    step, failure = 0, None
    if params:
        try:
            step = _block_steps(layer, groups, params, modules, inputs, targets, masks, calls, clock, deadline, config)
        except RuntimeError as exc:
            if not is_out_of_memory(exc):
                raise
            failure = str(exc)
    if failure is not None:
        # after the handler, so that the exception's traceback no longer holds the optimiser and the graph
        logger.warning("block training out of memory, the block keeps its codes: %s", failure)
        for param in params:
            param.grad = None
        set_mode(layer, latent=False)
        layer.requires_grad_(False)
        layer.load_state_dict(before_state)
        _release_memory(device)
        return before, before, outputs, step
    set_mode(layer, latent=False)
    layer.requires_grad_(False)
    after, trained = _block_pass(layer, inputs, targets, masks, calls, device, store_dtype)
    if math.isfinite(after) and after < before:
        return before, after, trained, step
    layer.load_state_dict(before_state)
    return before, before, outputs, step


def _block_steps(layer, groups, params, modules, inputs, targets, masks, calls, clock, deadline, config) -> int:
    """Optimiser steps on the cached batches of one block until the deadline; returns the number of steps."""
    device = inputs[0].device
    start, span = time.time(), max(1e-3, deadline - time.time())
    rng, step = random.Random(config.seed), 0
    optimiser = _optimiser(groups)
    order = list(range(len(inputs)))
    while not clock.expired(deadline):
        rng.shuffle(order)
        for b in order:
            if clock.expired(deadline):
                break
            _set_lr(optimiser, step, (time.time() - start) / span, config)
            loss = _masked_mse(_run_block(layer, inputs[b], calls[b], device), targets[b], masks[b])
            if not torch.isfinite(loss):
                optimiser.zero_grad(set_to_none=True)
                continue
            loss.backward()
            step += _apply_step(optimiser, params, modules, config)
    return step


def block_reconstruction(
    student: nn.Module,
    teacher: nn.Module,
    examples: list[Example],
    clock: Clock,
    deadline: float,
    config: TrainConfig | None = None,
) -> list[tuple[float, float]]:
    """For each decoder block in order, train the student block on inputs from the quantised prefix to reproduce the
    teacher block's output on the teacher's inputs (masked mean-squared error over a cached token sample), within
    an equal share of the time left. Returns (loss before, loss after) per trained block."""
    config = config or TrainConfig()
    s_layers, t_layers = decoder_layers(student), decoder_layers(teacher)
    if len(s_layers) != len(t_layers):
        raise ValueError(f"student has {len(s_layers)} blocks, teacher {len(t_layers)}")
    s_dev, t_dev = device_of(student), device_of(teacher)
    store = torch.bfloat16 if s_dev.type == "cuda" else torch.float32
    sample = _sample(examples, config.block_tokens, config.seed)
    if not sample:
        return []
    captures = _capture(teacher, t_layers, sample, config.block_batch_tokens)
    x_student = [c.hidden.to(s_dev, store) for c in captures]
    x_teacher = [h.clone() for h in x_student]
    masks = [c.mask.to(s_dev) for c in captures]
    student.requires_grad_(False)
    results: list[tuple[float, float]] = []
    for index, (s_layer, t_layer) in enumerate(zip(s_layers, t_layers)):
        if clock.expired(deadline):
            logger.info("block stage stopped at block %d of %d: time is up", index, len(s_layers))
            break
        layer_deadline = time.time() + (deadline - time.time()) / (len(s_layers) - index)
        t_calls = [c.calls[index] for c in captures]
        with torch.no_grad():
            targets = [
                _run_block(t_layer, x.to(t_dev), call, t_dev).to(s_dev, store) for x, call in zip(x_teacher, t_calls)
            ]
        s_calls = [_move(call, s_dev) for call in t_calls]
        before, after, x_student, steps = _train_block(
            s_layer, x_student, targets, masks, s_calls, clock, layer_deadline, config, store
        )
        x_teacher = targets
        results.append((before, after))
        logger.debug("block %d: mse %.4g -> %.4g in %d steps", index, before, after, steps)
    return results


# --------------------------------------------------------------------------------------------------------------
# end-to-end distillation and polish


def _stream(examples: list[Example], max_tokens: int, device, seed: int) -> Iterator:
    epoch = 0
    while True:
        yield from batches(examples, max_tokens, device, shuffle=True, seed=seed + epoch)
        epoch += 1


def _distil_step(student, teacher, batch, config) -> torch.Tensor:
    """The distillation loss of one batch (before its backward pass). With scoring.SUPERVISED_HEAD on and both models
    of a proven class (scoring.output_head), logits at the supervised positions only; otherwise the full logits."""
    input_ids, labels, mask = batch
    s_dev, t_dev = device_of(student), device_of(teacher)
    s_head, t_head = output_head(student), output_head(teacher)
    if s_head is not None and t_head is not None:
        return supervised_distillation_loss(
            s_head,
            t_head,
            input_ids,
            labels,
            mask,
            config.ce_weight,
            student_context=lambda: autocast_for(s_dev),
            teacher_context=lambda: autocast_for(t_dev),
        )
    with torch.no_grad(), autocast_for(t_dev):
        teacher_logits = teacher(input_ids=input_ids.to(t_dev), attention_mask=mask.to(t_dev), use_cache=False).logits
    # the teacher's logits cross to the student's device only after the student's forward pass is queued, so that
    # with two GPUs the student does not wait for the copy
    with autocast_for(s_dev):
        student_logits = student(input_ids=input_ids, attention_mask=mask, use_cache=False).logits
    return distillation_loss(student_logits, teacher_logits.to(s_dev), labels, mask, config.ce_weight)


@contextlib.contextmanager
def checkpointing(model: nn.Module, enabled: bool):
    """Gradient checkpointing for the duration, where the model supports it."""
    active = False
    if enabled and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            active = True
        except (ValueError, TypeError, AttributeError) as exc:
            logger.info("gradient checkpointing unavailable: %s", exc)
    try:
        yield
    finally:
        if active:
            model.gradient_checkpointing_disable()
            # transformers registers a hook on the input embedding at every enable and removes it on disable only
            # for adapter models
            disable_hooks = getattr(model, "disable_input_require_grads", None)
            if callable(disable_hooks):
                disable_hooks()


def checkpointing_on(config: TrainConfig, device) -> bool:
    """Whether F3/F4 train with gradient checkpointing: config.checkpointing when the step probe set it, else on
    CUDA only."""
    if config.checkpointing is not None:
        return config.checkpointing
    return torch.device(device).type == "cuda"


def training_state_bytes(model: nn.Module, latent: bool) -> int:
    """Bytes a distillation stage allocates beyond a step that trains the scales alone (the step the throughput
    probe times): gradients and Adam state of every free float parameter (FREE_STATE_BYTES each), Adam state of the
    scales (SCALE_STATE_BYTES each), and, when `latent`, latent weights with their gradients and Adam state
    (LATENT_BYTES_PER_WEIGHT per quantised weight)."""
    modules = quant_linears(model)
    weights = sum(m.in_features * m.out_features for m in modules.values())
    scales = sum(m.quant.scale.numel() for m in modules.values())
    free = sum(p.numel() for _, p in _free_named_parameters(model) if p.is_floating_point())
    return FREE_STATE_BYTES * free + SCALE_STATE_BYTES * scales + (LATENT_BYTES_PER_WEIGHT * weights if latent else 0)


def _safe_ratio(model: nn.Module, selection: list[Example], label: str) -> float:
    """evaluate_ratio, or inf (never better than any state) when the evaluation fails."""
    try:
        return evaluate_ratio(model, selection)
    except Exception:
        logger.exception("%s: evaluation failed, counted as r = inf", label)
        return math.inf


def _try_step(student, teacher, batch, config) -> tuple[torch.Tensor | None, bool]:
    """(loss after backward, out of memory): the loss is None when the step ran out of memory."""
    try:
        loss = _distil_step(student, teacher, batch, config)
        if torch.isfinite(loss):
            loss.backward()
        return loss.detach(), False
    except RuntimeError as exc:
        if not is_out_of_memory(exc):
            raise
    return None, True


def _after_oom(train: list[Example], batch, max_tokens: int, label: str) -> tuple[list[Example], int]:
    """(train rows, batch tokens) after a batch ran out of memory: a batch of one row drops every row at least that
    long, which halving cannot shrink; a larger batch halves the batch tokens."""
    rows, width = batch[0].shape
    if rows == 1:
        kept = [e for e in train if len(e.input_ids) < width]
        logger.warning(
            "%s: out of memory on one row of %d tokens, %d of %d rows kept", label, width, len(kept), len(train)
        )
        return kept, max_tokens
    logger.warning("%s: out of memory, batch tokens now %d", label, max_tokens // 2)
    return train, max_tokens // 2


def _eval_interval(config: TrainConfig, span: float) -> float:
    """Seconds between selection evaluations: eval_fraction of the stage, at least eval_min_seconds, and at least
    eval_cost_factor x the measured evaluation time unless that exceeds eval_max_fraction of the stage."""
    by_cost = min(config.eval_cost_factor * config.eval_seconds, config.eval_max_fraction * span)
    return max(config.eval_min_seconds, config.eval_fraction * span, by_cost)


def _drop_embeddings(optimiser: torch.optim.Optimizer, params: list[nn.Parameter]) -> bool:
    """Remove the EMBEDDINGS group from the optimiser (its parameters stop training and lose their Adam state and
    gradients) and from params; False when there is no such group."""
    dropped = [group for group in optimiser.param_groups if group.get("kind") == EMBEDDINGS]
    if not dropped:
        return False
    for group in dropped:
        for param in group["params"]:
            optimiser.state.pop(param, None)
            param.grad = None
            param.requires_grad_(False)
        optimiser.param_groups.remove(group)
    gone = {id(param) for group in dropped for param in group["params"]}
    params[:] = [param for param in params if id(param) not in gone]
    return True


def _guarded_step(optimiser, params, modules, config, label: str, device: torch.device) -> bool:
    """_apply_step; when the optimiser runs out of memory (the Adam state is allocated at the first step), the 2-D
    free tensors stop training and the step counts as skipped. In latent mode, or without such tensors, the error
    propagates."""
    failure = None
    try:
        return _apply_step(optimiser, params, modules, config)
    except RuntimeError as exc:
        latent = any(module.quant.is_latent for module in modules.values())
        if latent or not is_out_of_memory(exc) or not any(g.get("kind") == EMBEDDINGS for g in optimiser.param_groups):
            raise
        failure = str(exc)
    logger.warning("%s: optimiser step out of memory, embeddings are no longer trained: %s", label, failure)
    optimiser.zero_grad(set_to_none=True)
    _drop_embeddings(optimiser, params)
    _release_memory(device)
    return False


def _train_loop(student, teacher, groups, train, selection, clock, deadline, config, start_r, label) -> StageResult:
    """Distillation steps until the deadline with periodic selection; the model ends in the best evaluated state."""
    params = [p for g in groups for p in g["params"]]
    if not params or not train:
        return StageResult(start_r, 0, 0, False)
    modules = quant_linears(student)
    device = device_of(student)
    start_state = export_state(student)
    optimiser = _optimiser(groups)
    start, span = time.time(), max(1e-3, deadline - time.time())
    eval_every = _eval_interval(config, span)
    next_eval = start + eval_every
    best_r, best_state = start_r, None
    max_tokens, steps, skipped = config.batch_tokens, 0, 0
    stream = _stream(train, max_tokens, device, config.seed)
    student.train()
    with checkpointing(student, checkpointing_on(config, device)):
        while not clock.expired(deadline):
            _set_lr(optimiser, steps, (time.time() - start) / span, config)
            batch = next(stream)
            loss, out_of_memory = _try_step(student, teacher, batch, config)
            if out_of_memory:
                optimiser.zero_grad(set_to_none=True)
                _release_memory(device)
                train, max_tokens = _after_oom(train, batch, max_tokens, label)
                if not train or max_tokens < config.min_batch_tokens:
                    break
                stream = _stream(train, max_tokens, device, config.seed + steps + skipped)
                continue
            if not torch.isfinite(loss) or not _guarded_step(optimiser, params, modules, config, label, device):
                skipped += 1
                optimiser.zero_grad(set_to_none=True)
            else:
                steps += 1
            # an evaluation that would end after the deadline is not started: the final one follows anyway, and the
            # reserve after the deadline counts only that final evaluation and the write
            if time.time() >= next_eval and not clock.expired(deadline - config.eval_seconds):
                r = _safe_ratio(student, selection, label)
                logger.info("%s: step %d, r %.5f", label, steps, r)
                if r < best_r:
                    best_r, best_state = r, export_state(student)
                next_eval = time.time() + eval_every
    student.eval()
    student.requires_grad_(False)
    final_r = _safe_ratio(student, selection, label)
    if final_r < best_r:
        return StageResult(final_r, steps, skipped, final_r < start_r)
    load_state(student, best_state if best_state is not None else start_state)
    return StageResult(best_r, steps, skipped, best_r < start_r)


def distil(
    student: nn.Module,
    teacher: nn.Module,
    train: list[Example],
    selection: list[Example],
    clock: Clock,
    deadline: float,
    config: TrainConfig | None = None,
    *,
    latent: bool,
    start_r: float,
    cells: bool = False,
) -> StageResult:
    """End-to-end distillation (KL to the teacher plus a small label term) of latent weights (when `latent`; in cell
    units with `cells`), scales, norm weights, biases and embeddings, on a time-based cosine schedule; the model
    returns frozen in the best selected state."""
    config = config or TrainConfig()
    set_mode(student, latent=latent, cells=cells)
    try:
        groups = _param_groups(
            student,
            quant_linears(student),
            latent_lr=config.distil_weight_lr if latent else 0.0,
            scale_lr=config.distil_scale_lr,
            norm_lr=config.distil_norm_lr,
            bias_lr=config.distil_bias_lr,
            embed_lr=config.distil_embed_lr,
            others=_free_named_parameters(student),
        )
        return _train_loop(student, teacher, groups, train, selection, clock, deadline, config, start_r, "distil")
    finally:
        set_mode(student, latent=False)
        student.requires_grad_(False)


def polish(
    student: nn.Module,
    teacher: nn.Module,
    train: list[Example],
    selection: list[Example],
    clock: Clock,
    deadline: float,
    config: TrainConfig | None = None,
    *,
    start_r: float,
) -> StageResult:
    """Frozen codes; scales and free tensors trained at a low rate under the exact export arithmetic."""
    config = config or TrainConfig()
    set_mode(student, latent=False)
    groups = _param_groups(
        student,
        quant_linears(student),
        latent_lr=0.0,
        scale_lr=config.polish_scale_lr,
        norm_lr=config.polish_norm_lr,
        bias_lr=config.polish_norm_lr,
        embed_lr=config.polish_embed_lr,
        others=_free_named_parameters(student),
    )
    try:
        return _train_loop(student, teacher, groups, train, selection, clock, deadline, config, start_r, "polish")
    finally:
        student.requires_grad_(False)
