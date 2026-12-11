"""Training of the row and column steps of the coded matrices (freeform track).

A coded matrix is W = diag(a) Q diag(b) with integer codes Q. The codes stay what the quantiser rounded; this module
trains a log-multiplier per row and per column, a = a_grid x exp(u_row) and b = b_grid x exp(u_column), against any
loss the caller computes (for R3, the distillation loss to the teacher).

Served steps: a trained step vector is stored as float16 mantissas times one power of two (served_steps), so the model
is always served with steps the decoder can rebuild bit for bit as mantissas.astype(float32) x float32(2^exponent).

Gradients without weight-sized gradients: for y = x W^T + bias,
    dL/du_row[i] = sum over tokens of g_y[i] x (x W^T)[i]
    dL/du_column[j] = sum over tokens of g_x[j] x x[j]
where g_y is the gradient at the layer's output and g_x the gradient through this layer's own input edge. A forward
pre-hook wraps the layer's input and a forward hook its output in an identity autograd function (_Tap) whose backward
passes the gradient on unchanged and adds the reduction, in float32, to an accumulator. x W^T is the layer's output
when it has no bias; with a bias it is recomputed in the backward pass from the saved input, because y - bias loses
the rounding of y (2^-9 |bias| in bf16), which swamps x W^T in rows with a large bias (Qwen2 q and k biases reach
100 and more); this costs one extra matrix product per biased layer in the backward pass. The coded weights never
require a gradient; the input wrapped by the pre-hook is consumed by this layer only, so its gradient is this layer's
share even when several layers read the same tensor (q, k, v; gate, up).

Refresh: after every optimiser step the masters are clamped, the served steps recomputed and every trained weight is
written in place as quantize.reconstruct(codes, served rows, served columns), the bf16 tensor the decoder produces,
through quantize.apply as FreeformRun._apply_alpha does. The forward pass therefore always runs the decodable model and
the gradient goes to the float32 masters (a straight-through estimate).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch

from peras.freeform import quantize
from peras.modelio import WEIGHT_SUFFIX

logger = logging.getLogger("peras")

LIMIT = 0.2  # |u| <= LIMIT: each step stays within a factor exp(0.2) = 1.22 of its grid step
HALF_TOP = 14  # the largest mantissa of a vector lies in [2^14, 2^15]
HALF_SMALLEST_NORMAL = 2.0**-14
FLOAT32_TINY = float(np.finfo(np.float32).tiny)
MIN_EXPONENT = -126  # 2^exponent is a normal float32
MAX_EXPONENT = 127 - (HALF_TOP + 2)  # mantissa x 2^exponent stays below 2^128
REDUCTION_ELEMENTS = 1 << 24  # float32 elements per block of a reduction


@dataclass
class ServedSteps:
    """The steps one trained matrix is served with, as stage 2 stores them.

    row == row_mantissas.astype(np.float32) * np.float32(2.0 ** row_exponent) bit for bit, the same for columns."""

    row_exponent: int
    row_mantissas: np.ndarray  # float16 [rows], every value a normal positive float16
    column_exponent: int
    column_mantissas: np.ndarray  # float16 [columns]
    row: np.ndarray  # float32 [rows]
    column: np.ndarray  # float32 [columns]


def _halves(values: np.ndarray, exponent: int) -> np.ndarray:
    # values x 2^-exponent is exact in float64; the cast rounds once, to nearest even
    return (values * (2.0 ** (-exponent))).astype(np.float16)


def served_steps(values) -> tuple[np.ndarray, int, np.ndarray]:
    """(served float32 values, exponent, float16 mantissas) of a vector of positive steps.

    served == mantissas.astype(np.float32) * np.float32(2.0 ** exponent) bit for bit and equals the product
    mantissa x 2^exponent exactly. The exponent is chosen once per vector so that the largest mantissa lies in
    [2^14, 2^15]; every mantissa is the value rounded to float16 precision (11 significant bits) and must be a normal
    float16. The function is idempotent on its own served output. Raises ValueError when the vector is empty, a value
    is not finite or not positive, or the vector's range does not fit (a mantissa below 2^-14, or a served value
    outside the normal float32 range)."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("no steps")
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("steps must be finite and positive")
    exponent = int(np.frexp(values.max())[1]) - 1 - HALF_TOP
    mantissas = _halves(values, exponent)
    if float(mantissas.max()) >= 2.0 ** (HALF_TOP + 1):
        # rounding carried the largest value into the next binade: one exponent up makes the result a fixed point
        exponent += 1
        mantissas = _halves(values, exponent)
    if not MIN_EXPONENT <= exponent <= MAX_EXPONENT:
        raise ValueError(f"steps up to {values.max():.3g} need exponent {exponent}, outside the float32 range")
    smallest = float(mantissas.min())
    if smallest < HALF_SMALLEST_NORMAL:
        raise ValueError(
            f"step range {values.min():.3g} to {values.max():.3g} does not fit one exponent of normal float16 values"
        )
    served = mantissas.astype(np.float32) * np.float32(2.0**exponent)
    exact = served.astype(np.float64) == mantissas.astype(np.float64) * 2.0**exponent
    if not bool(exact.all()) or float(served.min()) < FLOAT32_TINY:
        raise ValueError(f"served steps down to {smallest * 2.0**exponent:.3g} are not normal float32 values")
    return served, exponent, mantissas


def _check_range(grid: np.ndarray, limit: float) -> None:
    """Raise ValueError unless served_steps accepts grid x exp(u) for every u with |u| <= limit.

    Whether served_steps accepts a vector depends on its largest value (the exponent, the float32 range) and on its
    smallest value (the smallest mantissa, the smallest served value), so the four corners decide it."""
    served_steps(grid)
    low, high = float(grid.min()), float(grid.max())
    for low_u in (-limit, limit):
        for high_u in (-limit, limit):
            served_steps(np.array([low * math.exp(low_u), high * math.exp(high_u)]))


def narrowest_codes(codes: torch.Tensor) -> torch.Tensor:
    """Integer codes as int8 when they fit, else int16, else int32 (same device). Raises ValueError for float codes
    or codes beyond the int32 range."""
    if codes.is_floating_point() or codes.is_complex() or codes.dtype == torch.bool:
        raise ValueError(f"codes must be integers, got {codes.dtype}")
    if codes.numel() == 0:
        return codes.to(torch.int8)
    low, high = int(codes.min()), int(codes.max())
    for dtype in (torch.int8, torch.int16, torch.int32):
        info = torch.iinfo(dtype)
        if info.min <= low and high <= info.max:
            return codes.to(dtype)
    raise ValueError(f"codes {low}..{high} exceed the int32 range")


def _as_grid(steps, length: int, what: str) -> np.ndarray:
    if isinstance(steps, torch.Tensor):
        steps = steps.detach().to("cpu", torch.float64).numpy()
    grid = np.asarray(steps, dtype=np.float64).reshape(-1)
    if grid.size != length:
        raise ValueError(f"{what}: {grid.size} steps for {length} values")
    return grid


def _dot_product(grad: torch.Tensor, source: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """sum over all leading positions of grad x (source W^T), in float32, in blocks of bounded size; source W^T is
    recomputed per block in the weight's dtype, as the layer computed it."""
    rows, columns = weight.shape
    grad, source = grad.reshape(-1, rows), source.reshape(-1, columns)
    total = torch.zeros(rows, dtype=torch.float32, device=source.device)
    block = max(1, REDUCTION_ELEMENTS // max(1, rows, columns))
    for start in range(0, source.shape[0], block):
        part = torch.nn.functional.linear(source[start : start + block], weight).to(torch.float32)  # a new tensor
        part *= grad[start : start + block].to(torch.float32)
        total += part.sum(dim=0)
        del part
    return total


def _dot_columns(grad: torch.Tensor, value: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """sum over all leading positions of grad x (value - bias), in float32, in blocks of bounded size."""
    width = value.shape[-1]
    grad, value = grad.reshape(-1, width), value.reshape(-1, width)
    offset = None if bias is None else bias.detach().to(value.device, torch.float32)
    total = torch.zeros(width, dtype=torch.float32, device=value.device)
    block = max(1, REDUCTION_ELEMENTS // max(1, width))
    for start in range(0, value.shape[0], block):
        # a fresh float32 block: .to() returns the saved tensor itself when it is float32 already
        part = value[start : start + block].to(torch.float32, copy=True)
        if offset is not None:
            part -= offset
        part *= grad[start : start + block].to(torch.float32)
        total += part.sum(dim=0)
        del part
    return total


class _Tap(torch.autograd.Function):
    """Identity in the forward pass; the backward pass returns the incoming gradient unchanged and adds
    sum over positions of gradient x (value - bias) to a float32 accumulator, or, when a weight is given,
    sum over positions of gradient x (source W^T) (value is then the output of nn.Linear(source) with a bias).

    anchor is the master vector the reduction belongs to. It is an input only so that the output requires a gradient
    even when nothing upstream does (every model parameter frozen); its own gradient is left to collect()."""

    @staticmethod
    def forward(ctx, value, anchor, accumulator, bias, source=None, weight=None):
        ctx.product = weight is not None
        ctx.save_for_backward(*((source, weight) if ctx.product else (value,)))
        ctx.accumulator = accumulator
        ctx.bias = bias
        return value.view_as(value)

    @staticmethod
    def backward(ctx, grad):
        if ctx.product:
            source, weight = ctx.saved_tensors
            ctx.accumulator.add_(_dot_product(grad, source, weight))
        else:
            (value,) = ctx.saved_tensors
            ctx.accumulator.add_(_dot_columns(grad, value, ctx.bias))
        return grad, None, None, None, None, None


class _Matrix:
    """One trained matrix: its module, codes on the model's device, grid steps (float64, CPU), float32 masters and
    accumulators on the model's device."""

    def __init__(
        self,
        name: str,
        module: torch.nn.Linear,
        codes: torch.Tensor,
        row: np.ndarray,
        column: np.ndarray,
        halves: torch.Tensor | None = None,
    ):
        self.name = name
        self.module = module
        self.param = module.weight
        device = self.param.device
        self.codes = narrowest_codes(codes.detach()).to(device)
        self.halves = None if halves is None else halves.detach().to(device)  # E8 matrices: point = code + half / 2
        self.row_grid = row
        self.column_grid = column
        rows, columns = self.param.shape
        self.u_row = torch.zeros(rows, dtype=torch.float32, device=device, requires_grad=True)
        self.u_column = torch.zeros(columns, dtype=torch.float32, device=device, requires_grad=True)
        self.row_sum = torch.zeros(rows, dtype=torch.float32, device=device)
        self.column_sum = torch.zeros(columns, dtype=torch.float32, device=device)
        self.served: ServedSteps | None = None
        self.flag: bool | None = None  # requires_grad of the weight before attach()
        self.handles: list = []

    def masters(self) -> list[torch.Tensor]:
        return [self.u_row, self.u_column]

    def pre_hook(self, module, args, kwargs):
        if not torch.is_grad_enabled():
            return None
        if args:
            return (_Tap.apply(args[0], self.u_column, self.column_sum, None), *args[1:]), kwargs
        if "input" in kwargs:
            return args, {**kwargs, "input": _Tap.apply(kwargs["input"], self.u_column, self.column_sum, None)}
        return None

    def hook(self, module, args, kwargs, output):
        if not torch.is_grad_enabled():
            return None
        source = args[0] if args else kwargs.get("input")
        if module.bias is None or source is None:
            return _Tap.apply(output, self.u_row, self.row_sum, module.bias)
        return _Tap.apply(output, self.u_row, self.row_sum, None, source, module.weight)


class StepTrainer:
    """Trains the row and column steps of coded nn.Linear matrices.

    matrices yields (name, codes, row grid steps, column grid steps[, halves]) per coded matrix: the integer codes (E8
    labels with their halves) and the row and column scales the quantiser rounded them on (quantize.Quantised.q,
    .row_scale, .column_scale, .halves). The model's
    weights are expected to hold the reconstruction on those grid steps; the trainer does not touch them before the
    first refresh(). Not trained: the input embedding, the output head, and matrices whose grid steps cannot be
    served for every u within the clamp (dropped with a warning; they keep their grid steps).

    Use: attach(); per batch the forward and backward pass, collect(), optimiser.step() on parameters(), refresh();
    detach(). The optimiser must not change the masters between refresh() and the next forward pass. After a forward
    or backward pass that failed (out of memory, a non-finite loss), call discard() before the next batch. Build the
    trainer after the model is on its device: the masters and accumulators stay where the weights were."""

    def __init__(self, model, matrices: Iterable[tuple[str, torch.Tensor, object, object]], limit: float = LIMIT):
        if not 0 < limit < 1:
            raise ValueError(f"limit {limit!r} must lie in (0, 1)")
        self.model = model
        self.limit = float(np.float32(limit))  # the clamped float32 master can be this large
        excluded = set()
        for owner in (model.get_input_embeddings(), model.get_output_embeddings()):
            if owner is not None and getattr(owner, "weight", None) is not None:
                excluded.add(id(owner.weight))
        self.matrices: dict[str, _Matrix] = {}
        seen: set[int] = set()
        for item in matrices:
            name, codes, row, column = item[:4]
            halves = item[4] if len(item) > 4 else None
            param = quantize.parameter(model, name)
            if param is not None and id(param) in excluded:
                logger.info("step training leaves out %s (embedding or output head)", name)
                continue
            module = _linear(model, name)
            if param is None or module is None or module.weight is not param:
                raise ValueError(f"{name} is not the weight of an nn.Linear of the model")
            if id(param) in seen:
                raise ValueError(f"{name}: the parameter is listed twice")
            seen.add(id(param))
            if tuple(codes.shape) != tuple(param.shape):
                raise ValueError(f"{name}: codes {tuple(codes.shape)} for a weight {tuple(param.shape)}")
            rows, columns = param.shape
            row, column = _as_grid(row, rows, name), _as_grid(column, columns, name)
            try:
                _check_range(row, self.limit)
                _check_range(column, self.limit)
            except ValueError as error:
                logger.warning("step training leaves out %s, it keeps its grid steps: %s", name, error)
                continue
            self.matrices[name] = _Matrix(name, module, codes, row, column, halves)
        self.attached = False

    @classmethod
    def from_quantised(cls, model, quantised: dict, limit: float = LIMIT) -> StepTrainer:
        """A trainer over quantize.Quantised records (name -> record)."""
        items = ((name, q.q, q.row_scale, q.column_scale, q.halves) for name, q in quantised.items())
        return cls(model, items, limit)

    def names(self) -> list[str]:
        return list(self.matrices)

    def parameters(self) -> list[torch.Tensor]:
        """The float32 masters (u_row, u_column per trained matrix), for an optimiser."""
        return [u for m in self.matrices.values() for u in m.masters()]

    # hooks ----------------------------------------------------------------------------------------------------------

    def attach(self) -> None:
        """Register the hooks and make every trained weight not require a gradient (remembering its flag)."""
        if self.attached:
            return
        for m in self.matrices.values():
            if any(isinstance(getattr(h, "__self__", None), _Matrix) for h in m.module._forward_pre_hooks.values()):
                raise RuntimeError(f"{m.name}: another step trainer is already attached to this layer")
        for m in self.matrices.values():
            m.flag = m.param.requires_grad
            m.param.requires_grad_(False)
            m.handles = [
                m.module.register_forward_pre_hook(m.pre_hook, with_kwargs=True),
                m.module.register_forward_hook(m.hook, with_kwargs=True),
            ]
        self.attached = True

    def detach(self) -> None:
        """Remove every hook and restore every weight's requires_grad flag; the weights stay at the last refresh."""
        for m in self.matrices.values():
            self._release(m)
        self.attached = False

    def _release(self, m: _Matrix) -> None:
        for handle in m.handles:
            handle.remove()
        m.handles = []
        if m.flag is not None:
            m.param.requires_grad_(m.flag)
            m.flag = None

    # gradients and steps --------------------------------------------------------------------------------------------

    def collect(self) -> bool:
        """Move the accumulated reductions into the masters' .grad (added to a .grad already there) and clear the
        accumulators. Returns False when a reduction is not finite."""
        finite = True
        with torch.no_grad():
            for m in self.matrices.values():
                for master, total in ((m.u_row, m.row_sum), (m.u_column, m.column_sum)):
                    finite = finite and bool(torch.isfinite(total).all())
                    if master.grad is None:
                        master.grad = total.clone()
                    else:
                        master.grad.add_(total)
                    total.zero_()
        return finite

    def discard(self) -> None:
        """Throw away the reductions accumulated since the last collect() and the masters' gradients: what a forward
        or backward pass that failed part-way (out of memory, for instance) left behind."""
        with torch.no_grad():
            for m in self.matrices.values():
                m.row_sum.zero_()
                m.column_sum.zero_()
                for u in m.masters():
                    u.grad = None

    def refresh(self) -> None:
        """Clamp the masters to |u| <= limit, recompute the served steps and write every trained weight in place as
        the bf16 tensor the decoder will produce. Raises FloatingPointError, before changing anything, when a master
        is not finite. A matrix whose steps cannot be served is dropped (warning) and goes back to its grid steps."""
        active = list(self.matrices.values())
        if not active:
            return
        with torch.no_grad():
            bad = [m.name for m in active if not all(bool(torch.isfinite(u).all()) for u in m.masters())]
            if bad:
                raise FloatingPointError(f"non-finite step masters in {len(bad)} matrices: {', '.join(bad[:4])}")
            for m in active:
                for u in m.masters():
                    u.clamp_(-self.limit, self.limit)
            flat = torch.cat([u.reshape(-1) for m in active for u in m.masters()]).cpu().numpy().astype(np.float64)
            position = 0
            for m in active:
                rows, columns = m.u_row.numel(), m.u_column.numel()
                u_row, u_column = flat[position : position + rows], flat[position + rows : position + rows + columns]
                position += rows + columns
                try:
                    row, row_exponent, row_mantissas = served_steps(m.row_grid * np.exp(u_row))
                    column, column_exponent, column_mantissas = served_steps(m.column_grid * np.exp(u_column))
                except ValueError as error:
                    logger.warning("step training drops %s, it goes back to its grid steps: %s", m.name, error)
                    self._drop(m)
                    continue
                self._write(m, row, column)
                m.served = ServedSteps(row_exponent, row_mantissas, column_exponent, column_mantissas, row, column)

    def _write(self, m: _Matrix, row: np.ndarray, column: np.ndarray) -> None:
        device = m.codes.device
        value = quantize.reconstruct(
            m.codes, torch.from_numpy(row).to(device), torch.from_numpy(column).to(device), m.halves
        )
        quantize.apply(self.model, {m.name: value})
        del value

    def _drop(self, m: _Matrix) -> None:
        self._write(m, m.row_grid.astype(np.float32), m.column_grid.astype(np.float32))
        self._release(m)
        for u in m.masters():
            u.grad = None
        del self.matrices[m.name]

    def state(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """A CPU copy of the masters (name -> (u_row, u_column))."""
        return {
            name: (m.u_row.detach().cpu().clone(), m.u_column.detach().cpu().clone())
            for name, m in self.matrices.items()
        }

    def load_state(self, state: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> None:
        """Put back masters from state() (names no longer trained are ignored) and refresh the weights."""
        with torch.no_grad():
            for name, (u_row, u_column) in state.items():
                m = self.matrices.get(name)
                if m is None:
                    continue
                m.u_row.copy_(u_row.to(m.u_row.device, torch.float32))
                m.u_column.copy_(u_column.to(m.u_column.device, torch.float32))
        self.refresh()

    def served(self) -> dict[str, ServedSteps]:
        """Per trained matrix, the steps of the last refresh (what the weights hold and stage 2 stores)."""
        missing = [name for name, m in self.matrices.items() if m.served is None]
        if missing:
            raise RuntimeError(f"no refresh yet for {len(missing)} matrices: {', '.join(missing[:4])}")
        return {name: m.served for name, m in self.matrices.items()}


def _linear(model, name: str) -> torch.nn.Linear | None:
    if not name.endswith(WEIGHT_SUFFIX):
        return None
    try:
        module = model.get_submodule(name[: -len(WEIGHT_SUFFIX)])
    except AttributeError:
        return None
    return module if isinstance(module, torch.nn.Linear) else None
