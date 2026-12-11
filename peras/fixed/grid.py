"""Per-group choice of scale and zero point for b-bit group quantisation of a weight matrix.

A weight row is cut into groups of `group` consecutive input columns. Each group stores unsigned codes `u` in
[0, 2^b - 1], one zero point `z` in the same range and one bf16 scale `s`; the served weight is bf16((u - z) * s), so
every group's grid is s * {-z, ..., 2^b - 1 - z}, consecutive multiples of the scale that always contain 0.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch

logger = logging.getLogger("peras")

MIN_SCALE = 2.0**-24
DEFAULT_CLIP_RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45)
DEFAULT_CHUNK_ELEMENTS = 1 << 23
EXHAUSTIVE_ZERO_BITS = 3
ZERO_NEIGHBOURS = 2
IMPORTANCE_FLOOR = 1e-4


class QuantisedWeight(NamedTuple):
    """One quantised matrix [out, in]: codes uint8 [out, in], zero points uint8 [out, in / g], scales float32 holding
    bf16-exact positive values [out, in / g]."""

    codes: torch.Tensor
    zero: torch.Tensor
    scale: torch.Tensor


def to_bf16_exact(values: torch.Tensor) -> torch.Tensor:
    """Round to the nearest bf16 value (ties to even) and return float32."""
    return values.to(torch.bfloat16).to(torch.float32)


def bf16_scale(scale: torch.Tensor) -> torch.Tensor:
    """A positive bf16-exact float32 scale: clamp to MIN_SCALE, then round to bf16."""
    return to_bf16_exact(scale.float().clamp_min(MIN_SCALE))


def _check_shapes(weight: torch.Tensor, bits: int, group: int) -> tuple[int, int, int]:
    if weight.dim() != 2:
        raise ValueError(f"weight must be 2-D, got shape {tuple(weight.shape)}")
    if not 2 <= bits <= 8:
        raise ValueError(f"bits {bits} not in 2..8")
    out_features, in_features = weight.shape
    if group <= 0 or in_features % group:
        raise ValueError(f"in_features {in_features} is not a multiple of group size {group}")
    return out_features, in_features, in_features // group


def _finite(weight: torch.Tensor) -> torch.Tensor:
    weight = weight.detach().float()
    if not torch.isfinite(weight).all():
        logger.warning("weight has non-finite values: replacing them by 0 before quantising")
        weight = torch.nan_to_num(weight, nan=0.0, posinf=0.0, neginf=0.0)
    return weight


def dequantise(codes: torch.Tensor, zero: torch.Tensor, scale: torch.Tensor, group: int) -> torch.Tensor:
    """The served weight bf16((u - z) * bf16(scale)) as float32 [out, in]."""
    out_features, in_features = codes.shape
    groups = in_features // group
    q = codes.view(out_features, groups, group).float() - zero.float()[..., None]
    return to_bf16_exact(q * bf16_scale(scale)[..., None]).view(out_features, in_features)


def round_to_grid(weight: torch.Tensor, zero: torch.Tensor, scale: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    """Nearest codes uint8 [out, in] for given zero points and scales (the scale is rounded to bf16 first)."""
    out_features, in_features, groups = _check_shapes(weight, bits, group)
    qmax = (1 << bits) - 1
    x = weight.float().view(out_features, groups, group)
    codes = torch.round(x / bf16_scale(scale)[..., None]) + zero.float()[..., None]
    return codes.clamp_(0, qmax).to(torch.uint8).view(out_features, in_features)


def _prepare_importance(importance: torch.Tensor | None, in_features: int, groups: int, group: int, device):
    """Column weights [1, G, g] (None when unweighted): non-finite and negative entries are zeroed and a small floor
    keeps every column in the objective."""
    if importance is None:
        return None
    c = importance.detach().float().to(device).reshape(-1)
    if c.numel() != in_features:
        raise ValueError(f"importance has {c.numel()} entries, expected {in_features}")
    c = torch.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    mean = float(c.mean())
    if mean <= 0.0:
        return None
    return (c + IMPORTANCE_FLOOR * mean).view(1, groups, group)


def _zero_candidates(lo: torch.Tensor, hi: torch.Tensor, bits: int, symmetric: bool) -> list[torch.Tensor]:
    """Zero-point tensors [R, G] to try: the symmetric midpoint, every value for small b, else the neighbours of the
    min-max zero point."""
    qmax = (1 << bits) - 1
    if symmetric:
        return [torch.full_like(lo, float(1 << (bits - 1)))]
    if bits <= EXHAUSTIVE_ZERO_BITS:
        return [torch.full_like(lo, float(z)) for z in range(qmax + 1)]
    span = (hi - lo).clamp_min(MIN_SCALE)
    natural = torch.round(-lo / (span / qmax)).clamp(0, qmax)
    return [(natural + d).clamp(0, qmax) for d in range(-ZERO_NEIGHBOURS, ZERO_NEIGHBOURS + 1)]


def _base_scale(lo: torch.Tensor, hi: torch.Tensor, zero: torch.Tensor, qmax: int) -> torch.Tensor:
    """The smallest scale whose grid with this zero point reaches both lo <= 0 and hi >= 0."""
    below = torch.where(zero > 0, -lo / zero.clamp_min(1.0), torch.zeros_like(lo))
    above = torch.where(zero < qmax, hi / (qmax - zero).clamp_min(1.0), torch.zeros_like(hi))
    base = torch.maximum(below, above)
    fallback = (torch.maximum(hi, -lo) / qmax).clamp_min(MIN_SCALE)
    return torch.where(base > 0, base, fallback)


def _evaluate(x, c, scale, zero, qmax):
    """Weighted squared error [R, G] and the signed integer grid positions q = u - z for a candidate."""
    s = scale[..., None]
    z = zero[..., None]
    q = (torch.round(x / s) + z).clamp_(0, qmax) - z
    diff = x - to_bf16_exact(q * s)
    sq = diff * diff
    if c is not None:
        sq = sq * c
    return sq.sum(-1), q


def _refit(x, c, q, scale):
    """Least-squares scale for fixed grid positions, kept when the positions are all zero, rounded to bf16."""
    weighted_q = q if c is None else q * c
    num = (weighted_q * x).sum(-1)
    den = (weighted_q * q).sum(-1)
    fitted = torch.where(den > 0, num / den.clamp_min(1e-30), scale)
    return bf16_scale(torch.where(fitted > 0, fitted, scale))


def _minmax_params(lo: torch.Tensor, hi: torch.Tensor, bits: int, symmetric: bool):
    """Scale (bf16-exact) and zero point of a grid spanning [lo, hi]."""
    qmax = (1 << bits) - 1
    if symmetric:
        mid = 1 << (bits - 1)
        zero = torch.full_like(lo, float(mid))
        scale = torch.maximum(-lo / mid, hi / max(1, qmax - mid))
    else:
        scale = (hi - lo) / qmax
        zero = torch.round(-lo / scale.clamp_min(MIN_SCALE)).clamp(0, qmax)
    return bf16_scale(scale), zero


def _tried(x, c, bits, symmetric, ratios):
    """Every grid the search tries for the groups x [..., g], in the search's order: (error, scale, zero), each [...]:
    the min-max grid, then per zero point each clipping ratio and the least-squares refit of its scale."""
    qmax = (1 << bits) - 1
    lo = x.amin(-1).clamp_max(0.0)
    hi = x.amax(-1).clamp_min(0.0)
    scale, zero = _minmax_params(lo, hi, bits, symmetric)
    err, q = _evaluate(x, c, scale, zero, qmax)
    yield err, scale, zero
    for zero in _zero_candidates(lo, hi, bits, symmetric):
        base = _base_scale(lo, hi, zero, qmax)
        for ratio in ratios:
            scale = bf16_scale(base * ratio)
            err, q = _evaluate(x, c, scale, zero, qmax)
            yield err, scale, zero
            scale = _refit(x, c, q, scale)
            err, _ = _evaluate(x, c, scale, zero, qmax)
            yield err, scale, zero


def _search_chunk(x, c, bits, symmetric, ratios):
    """Best (scale, zero) per group of x [R, G, g]: the first of the tried grids with the smallest error."""
    best = None
    for err, scale, zero in _tried(x, c, bits, symmetric, ratios):
        if best is None:
            best = [torch.full_like(err, float("inf")), torch.ones_like(scale), torch.zeros_like(zero)]
        better = err < best[0]
        best[0] = torch.where(better, err, best[0])
        best[1] = torch.where(better, scale, best[1])
        best[2] = torch.where(better, zero, best[2])
    return best[1], best[2]


def _search_many(x, c, bits, symmetric, ratios, count):
    """The `count` best distinct grids per group, best first: (scale, zero), each [..., count]. The first is
    _search_chunk's grid; a grid the search finds more than once counts once, and where fewer than `count` distinct
    grids exist the best one fills the remaining places."""
    tried = list(_tried(x, c, bits, symmetric, ratios))
    err = torch.stack([t[0] for t in tried], -1)
    scale = torch.stack([t[1] for t in tried], -1)
    zero = torch.stack([t[2] for t in tried], -1)
    err = torch.where(torch.isfinite(err), err, torch.full_like(err, float("inf")))
    # repeats: order by (zero, scale) with stable sorts, so that of equal grids the first tried comes first
    order = torch.argsort(scale, dim=-1, stable=True)
    order = order.gather(-1, torch.argsort(zero.gather(-1, order), dim=-1, stable=True))
    s, z = scale.gather(-1, order), zero.gather(-1, order)
    repeat = torch.zeros_like(s, dtype=torch.bool)
    repeat[..., 1:] = (s[..., 1:] == s[..., :-1]) & (z[..., 1:] == z[..., :-1])
    err = err.masked_fill(torch.zeros_like(repeat).scatter(-1, order, repeat), float("inf"))
    picked = torch.sort(err, dim=-1, stable=True).indices[..., :count]  # equal errors: the first tried first
    usable = torch.isfinite(err.gather(-1, picked))
    picked = torch.where(usable, picked, picked[..., :1])
    scale, zero = scale.gather(-1, picked), zero.gather(-1, picked)
    none = ~usable[..., :1]  # no tried grid had a finite error: _search_chunk's fallback, scale 1 and zero point 0
    return torch.where(none, torch.ones_like(scale), scale), torch.where(none, torch.zeros_like(zero), zero)


def search_groups(
    weight: torch.Tensor,
    bits: int,
    group: int,
    importance: torch.Tensor | None = None,
    *,
    symmetric: bool = False,
    ratios: tuple[float, ...] = DEFAULT_CLIP_RATIOS,
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
) -> QuantisedWeight:
    """Per (row, group), the zero point and bf16 scale that minimise the (column-weighted) squared error of the served
    weight, over every zero point (b <= 3; neighbours of the min-max one above), a grid of clipping ratios and a
    least-squares refit of the scale for the rounded codes. Runs on the weight's device in row chunks."""
    out_features, in_features, groups = _check_shapes(weight, bits, group)
    if not ratios or any(not 0.0 < r <= 4.0 for r in ratios):
        raise ValueError(f"clip ratios {ratios} must be in (0, 4]")
    weight = _finite(weight)
    device = weight.device
    c = _prepare_importance(importance, in_features, groups, group, device)
    rows = max(1, chunk_elements // max(1, in_features))
    scales, zeros = [], []
    for start in range(0, out_features, rows):
        x = weight[start : start + rows].view(-1, groups, group)
        scale, zero = _search_chunk(x, c, bits, symmetric, ratios)
        scales.append(scale)
        zeros.append(zero)
    scale = torch.cat(scales)
    zero = torch.cat(zeros).to(torch.uint8)
    codes = round_to_grid(weight, zero, scale, bits, group)
    return QuantisedWeight(codes, zero, bf16_scale(scale))


def group_importance(importance: torch.Tensor | None, in_features: int, group: int, device) -> torch.Tensor | None:
    """The column weights search_groups uses for a layer, as [in / group, group] (None when unweighted)."""
    groups = in_features // group
    c = _prepare_importance(importance, in_features, groups, group, device)
    return None if c is None else c.view(groups, group)


def search_cells(
    cells: torch.Tensor,
    bits: int,
    importance: torch.Tensor | None = None,
    *,
    symmetric: bool = False,
    ratios: tuple[float, ...] = DEFAULT_CLIP_RATIOS,
    candidates: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """search_groups' search for any batch of groups at once: cells [..., group] holds one group of weights in its
    last dimension, importance its column weights (from group_importance, broadcastable to cells; None unweighted).
    Returns (scale float32 bf16-exact and positive, zero float32 holding integers in 0 .. 2^bits - 1), each
    cells.shape[:-1]; for cells = weight.view(out, in / group, group) and the layer's group_importance these are
    search_groups' scale and zero point. With candidates > 1 both get a last dimension of that size holding the
    search's best distinct grids, best first (_search_many): the first is the grid returned for candidates = 1."""
    if not 2 <= bits <= 8:
        raise ValueError(f"bits {bits} not in 2..8")
    if candidates < 1:
        raise ValueError(f"candidates {candidates} must be at least 1")
    x = cells.detach().float()
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    c = None if importance is None else importance.to(x.device, torch.float32)
    if candidates == 1:
        scale, zero = _search_chunk(x, c, bits, symmetric, ratios)
    else:
        scale, zero = _search_many(x, c, bits, symmetric, ratios, candidates)
    return bf16_scale(scale), zero


def minmax_groups(weight: torch.Tensor, bits: int, group: int, *, symmetric: bool = False) -> QuantisedWeight:
    """Plain min-max quantisation: the grid spans each group's [min, max] (with 0 inside), round to nearest."""
    out_features, in_features, groups = _check_shapes(weight, bits, group)
    x = _finite(weight).view(out_features, groups, group)
    scale, zero = _minmax_params(x.amin(-1).clamp_max(0.0), x.amax(-1).clamp_min(0.0), bits, symmetric)
    zero = zero.to(torch.uint8)
    return QuantisedWeight(round_to_grid(x.view(out_features, in_features), zero, scale, bits, group), zero, scale)


def weight_error(weight: torch.Tensor, quantised: QuantisedWeight, group: int, importance=None) -> float:
    """Sum of (column-weighted) squared differences between the weight and its served value."""
    diff = weight.float() - dequantise(quantised.codes, quantised.zero, quantised.scale, group)
    sq = diff * diff
    if importance is not None:
        sq = sq * importance.float().to(sq.device).view(1, -1)
    return float(sq.sum())
