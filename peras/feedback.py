"""Error-feedback rounding, shared by both tracks.

A linear layer sees inputs x with second moment H = E[x x^T]. A row of the weight matrix that is off by e changes
the layer's output energy by e H e^T, so rounding errors on correlated inputs can cancel each other. The columns are
rounded one after another; with U the upper Cholesky factor of the inverse of H (inverse = U^T U), the error left in
column j, once the columns still to come have absorbed what they can, costs (error[j] / U[j, j])^2, and the best
correction of the later columns is -(error[j] / U[j, j]) * U[j, j+1:]. Two consequences are used here:

- on a free lattice the step of column j should be proportional to U[j, j] (equal cost per column), and
- on any grid the corrected weight, not the original one, is what gets rounded.

Every function takes a stack of same-shaped matrices [stack, rows, columns] so that the column loop, which is
sequential by nature, runs once for all layers of one shape.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch

logger = logging.getLogger("peras")

BLOCK_COLUMNS = 128
DAMPING = 0.01
DAMPING_RETRIES = 3
CODE_LIMIT = float(2**31 - 2**7)  # the largest float32 below 2^31: codes clamped to it convert to int32 exactly


def to_codes(values: torch.Tensor) -> torch.Tensor:
    """Round float values to int32 codes, clamped to +-CODE_LIMIT so that the cast is exact on every device; NaN
    becomes 0, since what a NaN casts to differs between devices."""
    return torch.round(values).nan_to_num_(nan=0.0).clamp_(-CODE_LIMIT, CODE_LIMIT).to(torch.int32)


def inverse_factor(gram: torch.Tensor, weight_sum: float, damping: float = DAMPING) -> torch.Tensor | None:
    """Upper Cholesky factor U (float32) of the inverse of gram / weight_sum + damping x mean(diagonal) x I.

    gram is a sum of (weighted) outer products x x^T [n, n]. The factorisation runs in float64 on gram's device and
    is retried with ten times the damping when the matrix is not positive definite; None when it never succeeds or
    the statistics are unusable. U is the transpose of the lower factor of the inverse, which is exactly triangular
    on every LAPACK build (an upper factor asked for directly can come back with a filled lower triangle)."""
    if gram.dim() != 2 or gram.shape[0] != gram.shape[1] or not weight_sum > 0:
        return None
    h = gram.detach().to(torch.float64)
    h = (h + h.T).mul_(0.5 / float(weight_sum))
    diagonal = torch.diagonal(h)
    mean = float(diagonal.mean())
    if not (mean > 0 and bool(torch.isfinite(h).all())):
        return None
    added = 0.0
    for attempt in range(DAMPING_RETRIES):
        target = damping * (10.0**attempt) * mean
        diagonal.add_(target - added)
        added = target
        lower, info = torch.linalg.cholesky_ex(h)
        if int(info) != 0:
            continue
        inverse = torch.cholesky_inverse(lower)
        del lower
        lower, info = torch.linalg.cholesky_ex(inverse)
        del inverse
        if int(info) == 0 and bool(torch.isfinite(lower).all()):
            return lower.T.contiguous().to(torch.float32)
    logger.warning("second moment of size %d could not be factorised", h.shape[0])
    return None


def to_bf16(values: torch.Tensor) -> torch.Tensor:
    """Round float32 values to the nearest bf16 value (ties to even), returned in float32."""
    return values.to(torch.float32).to(torch.bfloat16).to(torch.float32)


def lattice_value(codes: torch.Tensor, row_step: torch.Tensor, column_step: torch.Tensor) -> torch.Tensor:
    """The decoder's weight for integer codes [..., rows, n]: bf16((row_step x code) x column_step) in float32."""
    row = row_step.to(torch.float32)[..., :, None]
    column = column_step.to(torch.float32)[..., None, :]
    return to_bf16((row * codes.to(torch.float32)) * column)


def _check_stack(weight: torch.Tensor, upper: torch.Tensor | None) -> tuple[int, int, int]:
    if weight.dim() != 3:
        raise ValueError(f"expected a stack [stack, rows, columns], got shape {tuple(weight.shape)}")
    stack, rows, columns = weight.shape
    if upper is not None and tuple(upper.shape) != (stack, columns, columns):
        raise ValueError(f"factor shape {tuple(upper.shape)} does not match {stack} matrices of {columns} columns")
    return stack, rows, columns


def lattice_round(
    weight: torch.Tensor,
    row_step: torch.Tensor,
    column_step: torch.Tensor,
    upper: torch.Tensor | None = None,
    block: int = BLOCK_COLUMNS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Integer codes for W ~ diag(row_step) Q diag(column_step), with error feedback when `upper` is given.

    weight [stack, rows, n], row_step [stack, rows], column_step [stack, n], upper [stack, n, n] or None; the steps
    must already hold the float32 values the decoder will use. The arithmetic runs in weight's dtype. Returns
    (codes int32 [stack, rows, n] within +-CODE_LIMIT, value float32 [stack, rows, n]) where value is exactly the
    decoder's bf16 weight, and that value, bf16 rounding included, is what the feedback compensates."""
    _, rows, columns = _check_stack(weight, upper)
    dtype = weight.dtype
    row = row_step.to(dtype)
    column = column_step.to(dtype)
    if upper is None:
        # (weight / row) / column, the order of quantize.quantise, so both give the same codes
        codes = to_codes((weight / row[:, :, None]) / column[:, None, :])
        return codes, lattice_value(codes, row_step, column_step)

    work = weight.clone()
    upper = upper.to(dtype)
    codes = torch.empty(weight.shape, dtype=torch.int32, device=weight.device)
    value = torch.empty(weight.shape, dtype=torch.float32, device=weight.device)
    row32 = row_step.to(torch.float32)
    column32 = column_step.to(torch.float32)
    for start in range(0, columns, block):
        stop = min(start + block, columns)
        local = work[:, :, start:stop].clone()
        errors = torch.empty_like(local)
        for k in range(stop - start):
            j = start + k
            current = local[:, :, k]
            code = to_codes(current / (row * column[:, j : j + 1]))
            served = to_bf16((row32 * code.to(torch.float32)) * column32[:, j : j + 1])
            codes[:, :, j] = code
            value[:, :, j] = served
            error = (current - served.to(dtype)) / upper[:, j, j][:, None]
            errors[:, :, k] = error
            if k + 1 < stop - start:
                local[:, :, k + 1 :] -= error[:, :, None] * upper[:, j, j + 1 : stop][:, None, :]
        if stop < columns:
            work[:, :, stop:] -= torch.bmm(errors, upper[:, start:stop, stop:])
    return codes, value


E8_ROWS = 8  # E8 rounds the rows of one column in blocks of eight


def nearest_d8(x: torch.Tensor) -> torch.Tensor:
    """Nearest point of D8 (integer vectors with an even sum) to each row of x [blocks, 8] (Conway and Sloane):
    round every coordinate, and where the sum is odd move the coordinate with the largest rounding error one step
    the other way. Ties go to the first such coordinate and to the upper step, on every device."""
    point = torch.round(x)
    odd = torch.remainder(point.sum(dim=1), 2.0) != 0
    if bool(odd.any()):
        residual = x[odd] - point[odd]
        k = residual.abs().argmax(dim=1)
        moved = point[odd]
        step = torch.where(residual.gather(1, k[:, None])[:, 0] >= 0, 1.0, -1.0).to(x.dtype)
        moved[torch.arange(moved.shape[0], device=x.device), k] += step
        point[odd] = moved
    return point


def nearest_e8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Nearest point of E8 = D8 u (D8 + 1/2) to each row of x [blocks, 8], and whether it lies in the half coset
    (D8 on a tie)."""
    whole = nearest_d8(x)
    half = nearest_d8(x - 0.5) + 0.5
    in_half = ((x - half) ** 2).sum(dim=1) < ((x - whole) ** 2).sum(dim=1)
    return torch.where(in_half[:, None], half, whole), in_half


def e8_round(
    weight: torch.Tensor,
    row_step: torch.Tensor,
    column_step: torch.Tensor,
    upper: torch.Tensor,
    block: int = BLOCK_COLUMNS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """lattice_round's error-feedback recursion with E8 in place of the integers: in every column the rows are
    taken in blocks of eight and rounded jointly to the nearest E8 point of code space, and the error of the served
    bf16 value is fed back exactly as lattice_round feeds it. rows must be a multiple of eight.

    Returns (labels int32 [stack, rows, n], halves bool [stack, rows / 8, n], value float32 [stack, rows, n]): a
    point is label + 0.5 x half, every block of eight labels has an even sum, and value is the decoder's weight
    bf16((row_step x point) x column_step)."""
    stack, rows, columns = _check_stack(weight, upper)
    if rows % E8_ROWS:
        raise ValueError(f"E8 rounding needs a multiple of {E8_ROWS} rows, got {rows}")
    dtype = weight.dtype
    row = row_step.to(dtype)
    column = column_step.to(dtype)
    work = weight.clone()
    upper = upper.to(dtype)
    labels = torch.empty(weight.shape, dtype=torch.int32, device=weight.device)
    halves = torch.empty((stack, rows // E8_ROWS, columns), dtype=torch.bool, device=weight.device)
    value = torch.empty(weight.shape, dtype=torch.float32, device=weight.device)
    row32 = row_step.to(torch.float32)
    column32 = column_step.to(torch.float32)
    for start in range(0, columns, block):
        stop = min(start + block, columns)
        local = work[:, :, start:stop].clone()
        errors = torch.empty_like(local)
        for k in range(stop - start):
            j = start + k
            current = local[:, :, k]
            y = current / (row * column[:, j : j + 1])
            point, in_half = nearest_e8(y.reshape(-1, E8_ROWS))
            # + 0.0 turns a coordinate rounded to -0.0 into the +0.0 the decoder rebuilds from the integer label
            point = point.reshape(stack, rows).clamp_(-CODE_LIMIT, CODE_LIMIT) + 0.0
            in_half = in_half.reshape(stack, rows // E8_ROWS)
            served = to_bf16((row32 * point.to(torch.float32)) * column32[:, j : j + 1])
            shift = in_half.to(point.dtype).repeat_interleave(E8_ROWS, dim=1) * 0.5
            labels[:, :, j] = torch.round(point - shift).to(torch.int32)
            halves[:, :, j] = in_half
            value[:, :, j] = served
            error = (current - served.to(dtype)) / upper[:, j, j][:, None]
            errors[:, :, k] = error
            if k + 1 < stop - start:
                local[:, :, k + 1 :] -= error[:, :, None] * upper[:, j, j + 1 : stop][:, None, :]
        if stop < columns:
            work[:, :, stop:] -= torch.bmm(errors, upper[:, start:stop, stop:])
    return labels, halves, value


def e8_points(labels: torch.Tensor, halves: torch.Tensor) -> torch.Tensor:
    """Code-space points label + 0.5 x half (float32) of E8 labels [..., rows, n] and halves [..., rows / 8, n]."""
    return labels.to(torch.float32) + 0.5 * halves.to(torch.float32).repeat_interleave(E8_ROWS, dim=-2)


def grid_value(codes: torch.Tensor, zero: torch.Tensor, scale: torch.Tensor, group: int) -> torch.Tensor:
    """The served weight of group-quantised codes [..., rows, n]: bf16((code - zero) x scale) in float32."""
    lead = codes.shape[:-1]
    groups = codes.shape[-1] // group
    signed = codes.to(torch.float32).reshape(*lead, groups, group) - zero.to(torch.float32)[..., None]
    return to_bf16(signed * scale.to(torch.float32)[..., None]).reshape(codes.shape)


def grid_round(
    weight: torch.Tensor,
    zero: torch.Tensor,
    scale: torch.Tensor,
    bits: int,
    group: int,
    upper: torch.Tensor | None = None,
    block: int = BLOCK_COLUMNS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Codes on fixed per-group grids, with error feedback when `upper` is given.

    weight [stack, rows, n]; zero and scale [stack, rows, n / group] (zero in 0 .. 2^bits - 1, scale positive and
    bf16-exact). Returns (codes uint8 [stack, rows, n], latent [stack, rows, n] in weight's dtype). The latent is the
    corrected weight each code was rounded from, pulled into the code's cell, so rounding the latent on the same grid
    gives the codes back and its distance to the cell edges says how close each code was to its neighbour."""
    codes, _, _, latent = _grid_feedback(weight, zero, scale, bits, group, upper, block, None)
    return codes, latent


GridSearch = Callable[[torch.Tensor, int], tuple[torch.Tensor, torch.Tensor]]


def best_grid(
    cells: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, factor: torch.Tensor | None, bits: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Of the candidate grids of one group, scale and zero [stack, rows, m], the one whose codes leave the smallest
    error once the group's own feedback has run: cells [stack, rows, group] (the group's current columns) are rounded
    on every candidate as grid_round rounds them, each column's error fed forward inside the group through factor
    [stack, group, group] (the group's block of the upper factor), and the sum over the group of the squared errors
    in units of the pivots decides. That sum is exactly the group's share of the output error given the columns as
    they are, where the search's own error only weighs each column as if it were rounded alone. The first candidate
    wins ties; without a factor, or with one candidate, the first is returned. Returns (scale, zero) [stack, rows]."""
    if factor is None or scale.shape[-1] == 1:
        return scale[..., 0], zero[..., 0]
    dtype = cells.dtype
    top = float((1 << bits) - 1)
    group = cells.shape[-1]
    scale_t, zero_t = scale.to(dtype), zero.to(dtype)
    scale32, zero32 = scale.to(torch.float32), zero.to(torch.float32)
    factor = factor.to(dtype)
    y = cells[:, :, None, :].repeat(1, 1, scale.shape[-1], 1)
    total = torch.zeros_like(scale_t)
    for k in range(group):
        current = y[..., k]
        code = torch.round(current / scale_t + zero_t).clamp_(0.0, top)
        served = to_bf16((code.to(torch.float32) - zero32) * scale32)
        error = (current - served.to(dtype)) / factor[:, k, k][:, None, None]
        total += error * error
        if k + 1 < group:
            y[..., k + 1 :] -= error[..., None] * factor[:, k, k + 1 :][:, None, None, :]
    total = torch.nan_to_num(total, nan=float("inf"), posinf=float("inf"))
    best = total.argmin(-1, keepdim=True)
    return scale.gather(-1, best)[..., 0], zero.gather(-1, best)[..., 0]


def grid_refit_round(
    weight: torch.Tensor,
    zero: torch.Tensor,
    scale: torch.Tensor,
    bits: int,
    group: int,
    search: GridSearch,
    upper: torch.Tensor | None = None,
    block: int = BLOCK_COLUMNS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """grid_round where the grid of every group is searched again when the column loop reaches the group.

    search(columns, g) receives the group's current columns [stack, rows, group] (the original weights plus the
    corrections fed forward from every earlier column) and the group's index g, and returns the group's scale
    (float32, positive, bf16-exact) and zero point (integer values in 0 .. 2^bits - 1), each [stack, rows]; the
    group's columns are then rounded on that grid and their errors fed forward as in grid_round. A search may
    return several candidate grids instead, each [stack, rows, m], best first: the one that leaves the smallest
    error after the group's own feedback is used (best_grid). zero and scale
    [stack, rows, n / group] are the starting grids, replaced group by group. Blocks are widened to whole groups so
    that every column of a group is current when its grid is searched. Returns (codes uint8, zero uint8 and scale
    float32 [stack, rows, n / group] as searched, latent in weight's dtype on the searched grids)."""
    if group > block or block % group:
        block = max(group, block - block % group)
    return _grid_feedback(weight, zero, scale, bits, group, upper, block, search)


def _grid_feedback(weight, zero, scale, bits, group, upper, block, search):
    _, rows, columns = _check_stack(weight, upper)
    if columns % group:
        raise ValueError(f"{columns} columns are not a multiple of group size {group}")
    dtype = weight.dtype
    top = float((1 << bits) - 1)
    zero_t = zero.to(dtype)
    scale_t = scale.to(dtype)
    scale32 = scale.to(torch.float32)
    zero32 = zero.to(torch.float32)
    if search is not None:
        # written group by group below; the copies keep the caller's tensors as they were
        zero_t, scale_t, scale32, zero32 = (t.clone() for t in (zero_t, scale_t, scale32, zero32))
    codes = torch.empty(weight.shape, dtype=torch.uint8, device=weight.device)
    latent = torch.empty_like(weight)
    work = weight.clone()
    if upper is not None:
        upper = upper.to(dtype)
    margin = 0.5 - 1e-3
    for start in range(0, columns, block):
        stop = min(start + block, columns)
        local = work[:, :, start:stop].clone()
        errors = torch.empty_like(local)
        for k in range(stop - start):
            j = start + k
            g = j // group
            if search is not None and j % group == 0:
                found_scale, found_zero = search(local[:, :, k : k + group], g)
                if found_scale.dim() == 3:  # candidate grids: the group's own recursion chooses
                    inside = None if upper is None else upper[:, j : j + group, j : j + group]
                    found_scale, found_zero = best_grid(
                        local[:, :, k : k + group], found_scale, found_zero, inside, bits
                    )
                scale32[:, :, g] = found_scale
                zero32[:, :, g] = found_zero
                scale_t[:, :, g] = found_scale.to(dtype)
                zero_t[:, :, g] = found_zero.to(dtype)
            current = local[:, :, k]
            position = current / scale_t[:, :, g] + zero_t[:, :, g]
            code = torch.round(position).clamp_(0.0, top).to(torch.uint8)
            codes[:, :, j] = code
            code = code.to(dtype)
            cell = torch.minimum(torch.maximum(position, code - margin), code + margin)
            latent[:, :, j] = (cell - zero_t[:, :, g]) * scale_t[:, :, g]
            if upper is None:
                continue
            served = to_bf16((code.to(torch.float32) - zero32[:, :, g]) * scale32[:, :, g])
            error = (current - served.to(dtype)) / upper[:, j, j][:, None]
            errors[:, :, k] = error
            if k + 1 < stop - start:
                local[:, :, k + 1 :] -= error[:, :, None] * upper[:, j, j + 1 : stop][:, None, :]
        if upper is not None and stop < columns:
            work[:, :, stop:] -= torch.bmm(errors, upper[:, start:stop, stop:])
    return codes, zero32.to(torch.uint8), scale32, latent


def output_error(delta: torch.Tensor, gram: torch.Tensor) -> torch.Tensor:
    """sum over rows of delta_row gram delta_row^T for a stack: [stack]. delta [stack, rows, n], gram [stack, n, n]."""
    delta = delta.to(torch.float64)
    return torch.einsum("bri,bij,brj->b", delta, gram.to(torch.float64), delta)
