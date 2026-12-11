"""Rate-controlled quantisation of the freeform track.

Every large matrix W [rows, columns] is stored as an integer matrix Q with separable steps, W ~ diag(a) Q diag(b).
The steps come from sensitivities (peras.freeform.sensitivity): with G[i] the summed squared loss gradient at output
i and X[j] the summed squared input j, a[i] = alpha / sqrt(G[i] + d mean(G)) and b[j] = 1 / sqrt(X[j] + d mean(X)),
so that equal steps cost about equal loss and one global alpha trades bytes for loss. Both step vectors travel
through 256-entry log palettes (container.snap_to_palette) and the decoder rebuilds bf16((a[i] x Q[i, j]) x b[j])
in float32; reconstruct() does exactly the same arithmetic on the training device.

A matrix whose layer input has a factored second moment (peras.feedback.inverse_factor, upper factor U) takes its
column steps from diag(U) instead, b[j] = U[j, j] / sqrt(tokens), which is 1 / sqrt(X[j]) for uncorrelated inputs and
gives every column equal cost after error feedback; such matrices are rounded in stacks by quantise_stack.

With E8 (the switch E8, on unless PERAS_E8=0) a stack's rows are rounded in blocks of eight to the nearest point of
the lattice E8 inside the same feedback recursion (feedback.e8_round): a code is then label + 0.5 x half, with one
half flag per block of eight rows and column, and the eight labels of a block have an even sum. Quantised.q holds the
labels and Quantised.halves the flags; everything else (scales, palettes, reconstruct) is the same arithmetic.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from peras import feedback
from peras.freeform import container
from peras.freeform.rans import SCALE_BITS
from peras.modelio import LM_HEAD_WEIGHT, WEIGHT_SUFFIX, BaseModel, read_safetensors_header

logger = logging.getLogger("peras")

MIN_MATRIX_ELEMENTS = 65_536
DAMPING = 0.01
EMBED_ROW_TAU = 0.75
INITIAL_CODE_RMS = 2.0
BLOCK_ELEMENTS = 1 << 24
HISTOGRAM_WINDOW = 1 << 21
INT16_LIMIT = 32_767
PALETTE_BYTES = 2 * container.PALETTE_SIZE * 4
FINGERPRINT_VALUES = 4096
FEEDBACK_CODE_LIMIT = 1 << 28
E8 = os.environ.get("PERAS_E8", "1") == "1"  # E8 rounding of the feedback stacks (PERAS_E8=0: integer rounding)


@dataclass
class Steps:
    """Step vectors of one matrix for alpha = 1 (float64, CPU)."""

    a: torch.Tensor  # [rows] row steps before the global alpha
    b: torch.Tensor  # [columns] column steps
    row_cap: torch.Tensor | None = None  # [rows] upper bound of alpha x a (embedding rows), inf where unbounded
    feedback: bool = False  # b comes from an inverse factor and the matrix is rounded with error feedback
    plain_b: torch.Tensor | None = None  # [columns] the 1 / sqrt(X) steps that b replaced, for plain rounding

    def without_feedback(self) -> None:
        """Switch to plain rounding: b goes back to the 1 / sqrt(X) steps when they are known."""
        if self.plain_b is not None:
            self.b = self.plain_b
        self.plain_b = None
        self.feedback = False


@dataclass
class Quantised:
    """An integer matrix and its snapped scales; q and the scales live on the device of the input weight."""

    q: torch.Tensor  # int16 or int32 [rows, columns]; with halves the E8 labels
    row_scale: torch.Tensor  # float32 [rows], palette values
    column_scale: torch.Tensor  # float32 [columns], palette values
    row_palette: np.ndarray  # float32 [256]
    row_index: np.ndarray  # uint8 [rows]
    column_palette: np.ndarray
    column_index: np.ndarray
    halves: torch.Tensor | None = None  # bool [rows / 8, columns]: E8 point = label + 0.5 x half; None: integer codes
    served: container.ServedScales | None = (
        None  # trained scales stored as they are (row_scale, column_scale hold them)
    )

    def to_matrix_tensor(self, name: str) -> container.MatrixTensor:
        """The container record of this matrix (copies q, the halves and the scales to the CPU)."""
        return container.MatrixTensor(
            name=name,
            shape=[int(d) for d in self.q.shape],
            q=self.q.cpu().numpy(),
            row_scale=self.row_scale.cpu().numpy().astype(np.float32),
            column_scale=self.column_scale.cpu().numpy().astype(np.float32),
            row_palette=self.row_palette,
            row_index=self.row_index,
            column_palette=self.column_palette,
            column_index=self.column_index,
            halves=None if self.halves is None else self.halves.cpu().numpy().astype(bool),
            served=self.served,
        )


@dataclass
class Scales:
    """Snapped row and column scales of one matrix at one alpha, with their palettes (numpy, float32 / uint8)."""

    row_scale: np.ndarray
    row_palette: np.ndarray
    row_index: np.ndarray
    column_scale: np.ndarray
    column_palette: np.ndarray
    column_index: np.ndarray

    def quantised(self, q: torch.Tensor, halves: torch.Tensor | None = None) -> Quantised:
        """The Quantised record of codes q (E8 labels when halves is given) with these scales (scales as float32
        tensors on q's device)."""
        row = torch.from_numpy(self.row_scale).to(q.device)
        column = torch.from_numpy(self.column_scale).to(q.device)
        return Quantised(
            q, row, column, self.row_palette, self.row_index, self.column_palette, self.column_index, halves
        )


@dataclass
class CodingEstimate:
    """Estimated entropy-coded size of one integer matrix under the container's context model."""

    bits: float
    contexts: int
    alphabet: int
    escapes: int


def parameter(model, name: str) -> torch.nn.Parameter | None:
    """The model parameter stored under a checkpoint tensor name, or None when the name does not resolve."""
    try:
        return model.get_parameter(name)
    except (AttributeError, KeyError):
        return None


def _module(model, name: str) -> torch.nn.Module | None:
    if not name.endswith(WEIGHT_SUFFIX):
        return None
    try:
        return model.get_submodule(name[: -len(WEIGHT_SUFFIX)])
    except AttributeError:
        return None


def matrix_names(model, base: BaseModel, min_elements: int = MIN_MATRIX_ELEMENTS) -> list[str]:
    """Base tensors stored as integer matrices, in file order: 2-D float tensors of at least min_elements values
    owned by an nn.Linear or by the input embedding. A tied head is not listed (it is an alias of the embedding),
    nor is any tensor whose parameter is shared with an earlier listed one."""
    embedding = model.get_input_embeddings()
    names: list[str] = []
    seen: set[int] = set()
    for name, info in base.tensors.items():
        if len(info.shape) != 2 or math.prod(info.shape) < min_elements or info.dtype not in ("BF16", "F16", "F32"):
            continue
        if base.tied and name == LM_HEAD_WEIGHT and name != base.embedding_name:
            continue
        param = parameter(model, name)
        if param is None or tuple(param.shape) != tuple(info.shape) or id(param) in seen:
            continue
        module = _module(model, name)
        is_embedding = embedding is not None and param is embedding.weight
        if not is_embedding and not isinstance(module, torch.nn.Linear):
            continue
        seen.add(id(param))
        names.append(name)
    return names


def _inverse_root(values: torch.Tensor | None, length: int, damping: float) -> tuple[torch.Tensor, bool]:
    """1 / sqrt(v + damping x mean(v)) as float64; (ones, False) when v is missing or unusable."""
    if values is None or values.numel() != length:
        return torch.ones(length, dtype=torch.float64), False
    values = values.detach().to("cpu", torch.float64).clamp_min(0.0)
    mean = float(values.mean())
    if not math.isfinite(mean) or mean <= 0.0 or not bool(torch.isfinite(values).all()):
        return torch.ones(length, dtype=torch.float64), False
    return 1.0 / torch.sqrt(values + damping * mean), True


def snapped(values: torch.Tensor) -> torch.Tensor:
    """The palette values that container.snap_to_palette assigns to positive values (float64, CPU)."""
    return torch.from_numpy(container.snap_to_palette(values.numpy())[0].astype(np.float64))


def embedding_row_cap(weight: torch.Tensor, b: torch.Tensor, tau: float = EMBED_ROW_TAU) -> torch.Tensor:
    """Per-row bound tau x rms(W[v, :] / b) of the row step (float64, CPU); inf for an all-zero row.

    With a row step at most this bound, the largest |W[v, j] / b[j]| is at least step / tau, so every non-zero row
    keeps at least one non-zero code and with it its direction."""
    column = snapped(b).to(weight.device, torch.float32)
    rms = torch.sqrt(((weight.float() / column[None, :]) ** 2).mean(dim=1)).to("cpu", torch.float64)
    cap = tau * rms
    return torch.where(rms > 0, cap, torch.full_like(cap, math.inf))


def factor_column_steps(upper: torch.Tensor, weight_sum: float) -> torch.Tensor | None:
    """Column steps diag(upper) / sqrt(weight_sum) (float64, CPU) in the units of 1 / sqrt(X); None when unusable.

    upper factors the inverse of the per-token second moment, X sums x^2 over weight_sum tokens."""
    if upper.dim() != 2 or upper.shape[0] != upper.shape[1] or not weight_sum > 0:
        return None
    steps = torch.diagonal(upper).detach().to("cpu", torch.float64) / math.sqrt(float(weight_sum))
    if not bool(torch.isfinite(steps).all()) or not bool((steps > 0).all()):
        return None
    return steps


def plan(
    model,
    base: BaseModel,
    stats: dict[str, tuple[torch.Tensor, torch.Tensor]],
    min_elements: int = MIN_MATRIX_ELEMENTS,
    damping: float = DAMPING,
    tau: float = EMBED_ROW_TAU,
    factors: dict[str, tuple[torch.Tensor, float]] | None = None,
) -> dict[str, Steps]:
    """Row and column steps for alpha = 1 of every matrix (matrix_names order) from the sensitivities.

    factors maps a matrix name to (upper factor of its input's inverse second moment, token weight); a matrix with
    a usable factor and usable G takes factor_column_steps as b (keeping the 1 / sqrt(X) steps as plain_b) and is
    marked for feedback rounding. A matrix without
    usable statistics gets constant steps scaled so that its codes have the median spread of the other matrices at
    the same alpha. The embedding rows carry the row cap of embedding_row_cap."""
    factors = factors or {}
    embedding = model.get_input_embeddings()
    steps: dict[str, Steps] = {}
    fallback: list[str] = []
    spreads: list[float] = []
    for name in matrix_names(model, base, min_elements):
        param = parameter(model, name)
        weight = param.detach()
        rows, columns = weight.shape
        g, x = stats.get(name, (None, None))
        a, g_ok = _inverse_root(g, rows, damping)
        b, x_ok = _inverse_root(x, columns, damping)
        column = factor_column_steps(*factors[name]) if g_ok and name in factors else None
        replaced = column is not None and column.numel() == columns
        plain_b = b if replaced and x_ok else None
        if replaced:
            b, x_ok = column, True
        cap = embedding_row_cap(weight, b, tau) if embedding is not None and param is embedding.weight else None
        steps[name] = Steps(a, b, cap, feedback=replaced, plain_b=plain_b)
        if g_ok and x_ok:
            spreads.append(_code_rms(weight, a, b))
        else:
            fallback.append(name)
    reference = float(np.median(spreads)) if spreads else 1.0
    for name in fallback:
        weight = parameter(model, name).detach()
        rms = float(torch.sqrt((weight.float() ** 2).mean()))
        scale = rms / reference if rms > 0 else 1.0
        rows, columns = weight.shape
        steps[name].a = torch.full((rows,), scale, dtype=torch.float64)
        steps[name].b = torch.ones(columns, dtype=torch.float64)
        logger.warning("no usable sensitivities for %s: constant steps", name)
    return steps


def _code_rms(weight: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> float:
    """Root-mean-square of W / (a b) for alpha = 1."""
    device = weight.device
    scaled = weight.float() / a.to(device, torch.float32)[:, None] / b.to(device, torch.float32)[None, :]
    return float(torch.sqrt((scaled**2).mean()))


def initial_alpha(model, steps: dict[str, Steps]) -> float:
    """A starting alpha: the median matrix gets codes of root-mean-square INITIAL_CODE_RMS (about 3 bits)."""
    spreads = [_code_rms(parameter(model, name).detach(), s.a, s.b) for name, s in steps.items()]
    spreads = [s for s in spreads if math.isfinite(s) and s > 0]
    return float(np.median(spreads)) / INITIAL_CODE_RMS if spreads else 1.0


def snap_scales(a: torch.Tensor, b: torch.Tensor, alpha: float, row_cap: torch.Tensor | None = None) -> Scales:
    """row_scale = snap(min(alpha a, row_cap)) and column_scale = snap(b) with their palettes."""
    if not alpha > 0 or not math.isfinite(alpha):
        raise ValueError(f"alpha {alpha!r} is not a positive number")
    rows = (float(alpha) * a.detach().to("cpu", torch.float64)).numpy()
    if row_cap is not None:
        rows = np.minimum(rows, row_cap.detach().to("cpu", torch.float64).numpy())
    row_scale, row_palette, row_index = container.snap_to_palette(rows)
    column_scale, column_palette, column_index = container.snap_to_palette(b.detach().to("cpu", torch.float64).numpy())
    return Scales(row_scale, row_palette, row_index, column_scale, column_palette, column_index)


def _narrowest(codes: torch.Tensor) -> torch.Tensor:
    """Integer codes as int16 when they fit, else int32; float codes go through feedback.to_codes (clamped so that
    the cast is exact). The range test compares the smallest and largest code as Python integers, so no code can
    wrap and no wide copy of the matrix is made."""
    if codes.is_floating_point():
        codes = feedback.to_codes(codes)
    if codes.numel() == 0:
        return codes.to(torch.int16)
    low, high = int(codes.min()), int(codes.max())
    return codes.to(torch.int16 if -INT16_LIMIT <= low and high <= INT16_LIMIT else torch.int32)


def quantise(
    weight: torch.Tensor, a: torch.Tensor, b: torch.Tensor, alpha: float, row_cap: torch.Tensor | None = None
) -> Quantised:
    """Q = round(W / (row_scale x column_scale)) with row_scale = snap(min(alpha a, row_cap)), column_scale =
    snap(b). Q is int16 when it fits, else int32; everything is computed on the weight's device."""
    if weight.dim() != 2:
        raise ValueError(f"quantise expects a matrix, got shape {tuple(weight.shape)}")
    scales = snap_scales(a, b, alpha, row_cap)
    device = weight.device
    row = torch.from_numpy(scales.row_scale).to(device)
    column = torch.from_numpy(scales.column_scale).to(device)
    codes = weight.detach().to(torch.float32) / row[:, None]
    codes /= column[None, :]
    codes.round_()
    if not bool(torch.isfinite(codes).all()):
        raise ValueError("weight has non-finite values")
    return scales.quantised(_narrowest(codes))


def quantise_e8_plain(
    weight: torch.Tensor, a: torch.Tensor, b: torch.Tensor, alpha: float, row_cap: torch.Tensor | None = None
) -> Quantised:
    """quantise() with E8 instead of the integers and no feedback: every block of eight rows of every column goes to
    its nearest E8 point of W / (row_scale x column_scale). rows must be a multiple of eight. Used to measure the
    codec on E8 matrices."""
    rows, columns = weight.shape
    if rows % feedback.E8_ROWS:
        raise ValueError(f"E8 needs a multiple of {feedback.E8_ROWS} rows, got {rows}")
    scales = snap_scales(a, b, alpha, row_cap)
    device = weight.device
    row = torch.from_numpy(scales.row_scale).to(device)
    column = torch.from_numpy(scales.column_scale).to(device)
    y = (weight.detach().to(torch.float32) / row[:, None]) / column[None, :]
    blocks = (
        y.reshape(rows // feedback.E8_ROWS, feedback.E8_ROWS, columns).transpose(1, 2).reshape(-1, feedback.E8_ROWS)
    )
    point, in_half = feedback.nearest_e8(blocks)
    point = point.reshape(rows // feedback.E8_ROWS, columns, feedback.E8_ROWS).transpose(1, 2).reshape(rows, columns)
    halves = in_half.reshape(rows // feedback.E8_ROWS, columns)
    labels = torch.round(point - 0.5 * halves.to(point.dtype).repeat_interleave(feedback.E8_ROWS, dim=0))
    return scales.quantised(_narrowest(labels), halves)


def quantise_stack(
    weights: torch.Tensor, steps: list[Steps], alpha: float, upper: torch.Tensor | None, e8: bool | None = None
) -> tuple[list[Quantised], torch.Tensor]:
    """Round a stack of same-shaped matrices [stack, rows, columns] with feedback.lattice_round on the snapped scales,
    or with feedback.e8_round when e8 (default: the switch E8) and the stack has a factor and a multiple of eight
    rows.

    The arithmetic runs in float32 on weights' device; upper [stack, columns, columns] is the stack's inverse factor
    (None: plain rounding). Returns one Quantised per matrix (codes and scales on that device) and the float32
    values [stack, rows, columns], which equal reconstruct() of each record bit for bit. A stack whose codes could
    approach the int32 range is rounded without feedback."""
    if weights.dim() != 3 or weights.shape[0] != len(steps):
        raise ValueError(f"expected a stack of {len(steps)} matrices, got shape {tuple(weights.shape)}")
    weights = weights.detach().to(torch.float32)
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("weight has non-finite values")
    scales = [snap_scales(s.a, s.b, alpha, s.row_cap) for s in steps]
    device = weights.device
    row = torch.stack([torch.from_numpy(s.row_scale) for s in scales]).to(device)
    column = torch.stack([torch.from_numpy(s.column_scale) for s in scales]).to(device)
    largest = float((weights.abs() / (row[:, :, None] * column[:, None, :])).max()) if weights.numel() else 0.0
    if upper is not None and largest > FEEDBACK_CODE_LIMIT:
        logger.warning("codes near the int32 range: a stack of %d matrices is rounded without feedback", len(steps))
        upper = None
    lattice_e8 = (E8 if e8 is None else e8) and upper is not None and weights.shape[1] % feedback.E8_ROWS == 0
    if lattice_e8:
        labels, halves, values = feedback.e8_round(weights, row, column, upper.to(device))
        del weights
        return [s.quantised(_narrowest(c), h) for s, c, h in zip(scales, labels, halves)], values
    codes, values = feedback.lattice_round(weights, row, column, None if upper is None else upper.to(device))
    del weights
    return [s.quantised(_narrowest(c)) for s, c in zip(scales, codes)], values


def reconstruct(
    q: torch.Tensor, row_scale: torch.Tensor, column_scale: torch.Tensor, halves: torch.Tensor | None = None
) -> torch.Tensor:
    """bf16((row_scale[i] x Q[i, j]) x column_scale[j]) in float32, the decoder's arithmetic order; with halves, Q is
    the E8 point label + 0.5 x half."""
    out = q.to(torch.float32) if halves is None else feedback.e8_points(q, halves.to(q.device))
    out *= row_scale.to(out.device, torch.float32)[:, None]
    out *= column_scale.to(out.device, torch.float32)[None, :]
    return out.to(torch.bfloat16)


def _levels(mean: torch.Tensor) -> torch.Tensor:
    halves = torch.round(2.0 * torch.log2(mean.clamp_min(1e-30)))
    return (halves.clamp(container.LEVEL_FLOOR, container.LEVEL_CEILING) - container.LEVEL_FLOOR).to(torch.int64)


def _context_levels(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Row and column levels and (t0, contexts) exactly as container.magnitude_levels computes them."""
    rows, columns = q.shape
    magnitude = q.abs().to(torch.int32)
    row_sum = magnitude.sum(dim=1, dtype=torch.float64)
    column_sum = magnitude.sum(dim=0, dtype=torch.float64)
    overall = max(float(row_sum.sum()) / (rows * columns), 1e-30)
    row_level = _levels(row_sum / columns)
    column_level = _levels((column_sum / rows) / overall)
    high = int(row_level.max()) + int(column_level.max())
    low = max(int(row_level.min()) + int(column_level.min()), high - container.MAX_CONTEXTS + 1)
    return row_level, column_level, low, high - low + 1


def _alphabet(q: torch.Tensor, scale_bits: int) -> tuple[int, int, bool]:
    """(low, high, has_escapes) of the coded symbol range, as container._model_matrix picks it."""
    q_min, q_max = int(q.min()), int(q.max())
    window_low = max(q_min, -HISTOGRAM_WINDOW)
    window_high = min(q_max, HISTOGRAM_WINDOW)
    span = window_high - window_low + 1
    marginal = torch.zeros(span, dtype=torch.int64, device=q.device)
    flat = q.reshape(-1)
    for start in range(0, flat.numel(), BLOCK_ELEMENTS):
        block = flat[start : start + BLOCK_ELEMENTS].to(torch.int64)
        inside = block[(block >= window_low) & (block <= window_high)]
        marginal += torch.bincount(inside - window_low, minlength=span)
    threshold = max(1, q.numel() >> (scale_bits + 2))
    common = torch.nonzero(marginal >= threshold).flatten()
    centre = window_low + int(torch.argmax(marginal))
    half = (min(container.MAX_ALPHABET, 1 << scale_bits) - 2) // 2
    window = max(q_min, centre - half), min(q_max, centre + half)
    if common.numel() == 0:
        low, high = window
    else:
        low, high = window_low + int(common[0]), window_low + int(common[-1])
        if high - low + 1 > 2 * half + 1:
            low, high = max(low, window[0]), min(high, window[1])
    return low, high, low > q_min or high < q_max


def _e8_estimate(q: torch.Tensor, halves: torch.Tensor, scale_bits: int) -> CodingEstimate:
    """coding_estimate of E8 labels q [rows, columns] with halves [rows / 8, columns], under the container's E8
    model (container._model_e8): the context map of the labels' magnitudes, one table per (context, coset), the
    eighth label of every block coded with its table restricted to the parity the block needs, one half flag per
    block and column, 32 bits per escape. CodingEstimate.contexts counts the tables (two per context)."""
    rows, columns = q.shape
    if rows % feedback.E8_ROWS or tuple(halves.shape) != (rows // feedback.E8_ROWS, columns):
        raise ValueError(f"E8 labels {tuple(q.shape)} do not match halves {tuple(halves.shape)}")
    row_level, column_level, t0, contexts = _context_levels(q)
    low, high, has_escapes = _alphabet(q, scale_bits)
    alphabet = high - low + 1 + (1 if has_escapes else 0)
    cap = max(1, q.numel() // (container.SYMBOLS_PER_TABLE_ENTRY * alphabet * 2))
    if contexts > cap:
        t0, contexts = t0 + contexts - cap, cap
    tables = 2 * contexts
    device = q.device
    coset = halves.to(torch.int64).repeat_interleave(feedback.E8_ROWS, dim=0)
    context = (row_level[:, None] + column_level[None, :] - t0).clamp_(0, contexts - 1)
    key = context * 2 + coset
    symbol = q.to(torch.int64) - low
    escapes = 0
    if has_escapes:
        outside = (symbol < 0) | (symbol >= alphabet - 1)
        escapes = int(outside.sum())
        symbol[outside] = alphabet - 1
    counts = torch.bincount((key * alphabet + symbol).reshape(-1), minlength=tables * alphabet)
    table = counts.reshape(tables, alphabet).to(torch.float64)
    totals = table.sum(dim=1)
    # the two parity masses of every table; the escape symbol belongs to both
    label_parity = torch.remainder(torch.arange(alphabet, device=device) + low, 2)
    if has_escapes:
        label_parity[-1] = -1
    even = table[:, label_parity == 0].sum(dim=1)
    odd = table[:, label_parity == 1].sum(dim=1)
    escape_mass = table[:, -1] if has_escapes else torch.zeros(tables, dtype=torch.float64, device=device)
    mass = torch.stack([even + escape_mass, odd + escape_mass], dim=1)
    share = table[key, symbol]  # count of each element's symbol in its table
    position = torch.arange(rows, device=device) % feedback.E8_ROWS
    first = position < feedback.E8_ROWS - 1
    bits = float(torch.log2(totals[key[first]] / share[first]).sum())
    eighth = q.to(torch.int64).reshape(rows // feedback.E8_ROWS, feedback.E8_ROWS, columns)
    need = torch.remainder(eighth[:, :-1].sum(dim=1), 2)  # the parity of the eighth label, [rows / 8, columns]
    last_key, last_share = key[~first], share[~first]
    bits += float(torch.log2(mass[last_key.reshape(-1), need.reshape(-1)] / last_share.reshape(-1)).sum())
    flags = int(halves.sum())
    blocks = halves.numel()
    for count in (flags, blocks - flags):
        if count:
            bits += count * math.log2(blocks / count)
    return CodingEstimate(bits + 32.0 * escapes, tables, alphabet, escapes)


def coding_estimate(
    q: torch.Tensor, scale_bits: int = SCALE_BITS, halves: torch.Tensor | None = None
) -> CodingEstimate:
    """Order-0 entropy of Q per context of the container's row/column magnitude model, plus 32 bits per escape.

    The contexts are capped as the container caps them (at most one table entry per SYMBOLS_PER_TABLE_ENTRY values,
    the lowest levels merged first). With halves, the E8 model of _e8_estimate."""
    if q.dim() != 2 or q.numel() == 0:
        raise ValueError(f"coding_estimate expects a non-empty matrix, got shape {tuple(q.shape)}")
    if halves is not None:
        return _e8_estimate(q, halves.to(q.device), scale_bits)
    rows, columns = q.shape
    row_level, column_level, t0, contexts = _context_levels(q)
    low, high, has_escapes = _alphabet(q, scale_bits)
    alphabet = high - low + 1 + (1 if has_escapes else 0)
    cap = max(1, q.numel() // (container.SYMBOLS_PER_TABLE_ENTRY * alphabet))
    if contexts > cap:
        t0, contexts = t0 + contexts - cap, cap
    counts = torch.zeros(contexts * alphabet, dtype=torch.int64, device=q.device)
    column_part = (column_level - t0)[None, :]
    escapes = 0
    block_rows = max(1, BLOCK_ELEMENTS // columns)
    for start in range(0, rows, block_rows):
        symbol = q[start : start + block_rows].to(torch.int64) - low
        if has_escapes:
            outside = (symbol < 0) | (symbol >= alphabet - 1)
            escapes += int(outside.sum())
            symbol[outside] = alphabet - 1
        context = (row_level[start : start + block_rows, None] + column_part).clamp_(0, contexts - 1)
        counts += torch.bincount((context * alphabet + symbol).reshape(-1), minlength=contexts * alphabet)
    table = counts.reshape(contexts, alphabet).to(torch.float64)
    totals = table.sum(dim=1, keepdim=True)
    used = table > 0
    bits = float((table[used] * torch.log2((totals.expand_as(table))[used] / table[used])).sum())
    return CodingEstimate(bits + 32.0 * escapes, contexts, alphabet, escapes)


def fast_bits(q: torch.Tensor, scale_bits: int = SCALE_BITS, halves: torch.Tensor | None = None) -> float:
    """Estimated entropy-coded stream size of Q in bits (container.coded_bits within a few percent)."""
    return coding_estimate(q, scale_bits, halves).bits


def matrix_bytes(
    q: torch.Tensor, scale_bits: int = SCALE_BITS, halves: torch.Tensor | None = None, served: bool = False
) -> float:
    """Estimated artifact bytes of one matrix: coded stream plus palettes, indices, levels and frequency tables
    (E8: two tables per context and the two entries of the half-flag table; served scales: two exponents and a
    float16 per row and column instead of the palettes and indices)."""
    rows, columns = q.shape
    estimate = coding_estimate(q, scale_bits, halves)
    scales = 8 + 2 * (rows + columns) if served else PALETTE_BYTES + rows + columns
    side = scales + (rows + columns) + 2 * estimate.contexts * estimate.alphabet
    if halves is not None:
        side += 2 * 2  # the half-flag table
    return estimate.bits / 8.0 + side


def apply(model, weights: dict[str, torch.Tensor], keep_originals: bool = False) -> dict[str, torch.Tensor]:
    """Copy each weight into the model parameter of that name, in place. Returns clones of the replaced values when
    keep_originals is set, else an empty dict. Raises KeyError for a name that does not resolve or a wrong shape."""
    originals: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, weight in weights.items():
            param = parameter(model, name)
            if param is None or tuple(param.shape) != tuple(weight.shape):
                raise KeyError(f"{name} does not resolve to a parameter of shape {tuple(weight.shape)}")
            if keep_originals:
                originals[name] = param.detach().clone()
            param.copy_(weight.to(param.device, param.dtype))
    return originals


def restore(model, originals: dict[str, torch.Tensor]) -> None:
    """Put back the values that apply(..., keep_originals=True) returned."""
    apply(model, originals)


def parameter_bits(param: torch.Tensor) -> np.ndarray:
    """bf16 bit patterns (uint16) of a tensor, in its shape."""
    bf16 = param.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return bf16.view(torch.int16).numpy().view(np.uint16)


class _BaseBits:
    """Bit patterns of base tensors; bf16 tensors are memory-mapped instead of read."""

    def __init__(self, base: BaseModel):
        self.base = base
        self.starts: dict[Path, int] = {}

    def __call__(self, name: str) -> np.ndarray:
        info = self.base.tensors[name]
        if info.dtype != "BF16" or info.numel == 0:
            return self.base.read_bits(name)
        if info.file not in self.starts:
            self.starts[info.file] = read_safetensors_header(info.file)[1]
        offset = self.starts[info.file] + info.begin
        return np.memmap(info.file, dtype="<u2", mode="r", offset=offset, shape=tuple(info.shape))


def _fingerprint(bits: np.ndarray) -> bytes:
    flat = bits.reshape(-1)
    head, tail = flat[:FINGERPRINT_VALUES], flat[-FINGERPRINT_VALUES:]
    return hashlib.blake2b(np.ascontiguousarray(head).tobytes() + np.ascontiguousarray(tail).tobytes()).digest()


def build_tensors(base: BaseModel, model, quantised: dict[str, Quantised]) -> list:
    """The container records of every base tensor in the base model's tensor order.

    Matrices in `quantised` become MatrixTensor; every other tensor is raw bf16, taken from the model parameter of
    the same name and shape when `model` is given (trained norms and biases) and from the base files otherwise. A
    tied head, a second name of a quantised parameter, and a raw tensor whose bits equal an earlier raw tensor's
    become aliases of the first such tensor. A base tensor that no model parameter holds but whose input bits equal
    those of one that a parameter holds (_file_twins: a second copy of the weights under other names, such as the
    consolidated.safetensors of the mistralai repositories) takes that tensor's place: an alias of its values, coded
    or trained, instead of a raw copy of the input."""
    base_bits = _BaseBits(base)
    by_param: dict[int, str] = {}
    if model is not None:
        for name in quantised:
            param = parameter(model, name)
            if param is not None:
                by_param[id(param)] = name
    tied_source = base.embedding_name if base.tied and LM_HEAD_WEIGHT in base.tensors else None
    twin_of = _file_twins(base, model, base_bits) if model is not None else {}

    out: list = []
    first_of_matrix: dict[str, str] = {}
    raw_seen: dict[tuple, list[tuple[str, np.ndarray]]] = {}
    for name, info in base.tensors.items():
        shape = [int(d) for d in info.shape]
        served = twin_of.get(name, name)
        source = _matrix_source(served, model, quantised, by_param, tied_source)
        if source is not None:
            if source in first_of_matrix:
                out.append(container.AliasTensor(name, shape, first_of_matrix[source]))
            else:
                first_of_matrix[source] = name
                out.append(quantised[source].to_matrix_tensor(name))
            continue
        bits = _raw_bits(served, info.shape, model, base_bits)
        key = (tuple(shape), _fingerprint(bits))
        twin = next((other for other, seen in raw_seen.get(key, []) if np.array_equal(seen, bits)), None)
        if twin is not None:
            out.append(container.AliasTensor(name, shape, twin))
            continue
        raw_seen.setdefault(key, []).append((name, bits))
        out.append(container.RawTensor(name, shape, bits))
    return _tie_raw_head(out, base, tied_source)


def _file_twins(base: BaseModel, model, base_bits: _BaseBits) -> dict[str, str]:
    """{name: twin} for every base tensor that no model parameter holds whose input bits equal those of exactly one
    base tensor of the same shape and dtype that a parameter holds. A tensor equal to several (norm weights that all
    start at one) stays raw at its input values, as it would be without a twin. Empty when every base tensor has a
    parameter."""
    owned = [name for name in base.tensors if parameter(model, name) is not None]
    owned_set = set(owned)
    orphans = [name for name in base.tensors if name not in owned_set]
    if not orphans:
        return {}
    keyed: dict[tuple, list[str]] = {}
    for name in owned:
        info = base.tensors[name]
        keyed.setdefault((info.shape, info.dtype, _fingerprint(base_bits(name))), []).append(name)
    twins: dict[str, str] = {}
    for name in orphans:
        info = base.tensors[name]
        bits = base_bits(name)
        candidates = keyed.get((info.shape, info.dtype, _fingerprint(bits)), [])
        equal = [other for other in candidates if np.array_equal(bits, base_bits(other))]
        if len(equal) == 1:
            twins[name] = equal[0]
    logger.info(
        "%d base tensors without a model parameter, %d of them copies of model tensors (stored as aliases)",
        len(orphans),
        len(twins),
    )
    return twins


def _matrix_source(name, model, quantised, by_param, tied_source) -> str | None:
    """The quantised matrix whose values this base tensor holds, or None for a raw tensor."""
    if name in quantised:
        return name
    if name == LM_HEAD_WEIGHT and tied_source in quantised:
        return tied_source
    if model is not None:
        param = parameter(model, name)
        if param is not None and id(param) in by_param:
            return by_param[id(param)]
    return None


def _raw_bits(name: str, shape: tuple[int, ...], model, base_bits: _BaseBits) -> np.ndarray:
    if model is not None:
        param = parameter(model, name)
        if param is not None and tuple(param.shape) == tuple(shape) and param.is_floating_point():
            return parameter_bits(param)
    return base_bits(name)


def _tie_raw_head(tensors: list, base: BaseModel, tied_source: str | None) -> list:
    """For a tied model whose head and embedding are both raw, store the embedding once and alias the other name,
    whichever comes first; a tied head always serves the embedding's values."""
    if tied_source is None:
        return tensors
    index = {t.name: i for i, t in enumerate(tensors)}
    head, embedding = tensors[index[LM_HEAD_WEIGHT]], tensors[index[tied_source]]
    if isinstance(head, container.AliasTensor) or not isinstance(embedding, container.RawTensor):
        return tensors
    first, second = sorted((index[LM_HEAD_WEIGHT], index[tied_source]))
    stored = container.RawTensor(tensors[first].name, list(embedding.shape), embedding.bits)
    tensors[first] = stored
    tensors[second] = container.AliasTensor(tensors[second].name, list(tensors[second].shape), stored.name)
    return _drop_alias_chains(tensors)


def _drop_alias_chains(tensors: list) -> list:
    """Point every alias at a stored tensor (never at another alias)."""
    kinds = {t.name: t for t in tensors}
    for i, tensor in enumerate(tensors):
        if isinstance(tensor, container.AliasTensor):
            target = tensor.of
            while isinstance(kinds[target], container.AliasTensor):
                target = kinds[target].of
            tensors[i] = container.AliasTensor(tensor.name, tensor.shape, target)
    return tensors
