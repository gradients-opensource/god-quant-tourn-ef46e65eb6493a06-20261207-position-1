"""Second moments of layer inputs, gathered batch by batch, and the bookkeeping to use them within a memory budget.

A Gram accumulates sum_t w_t x_t x_t^T for one layer input of width n in n x n float32 values. Which layers can
afford one is decided up front from the device's free memory (affordable); the layers that cannot fall back to the
diagonal, which every caller keeps anyway. Matrices of one shape are later rounded together as a stack (stacks).
"""

from __future__ import annotations

import contextlib
import logging

import torch

from peras import feedback

logger = logging.getLogger("peras")

GRAM_BYTES_PER_VALUE = 4
FACTOR_WORKSPACE = 10  # float64 copies alive while one matrix is factorised, in units of the float32 matrix
TF32_EXACT_DTYPES = (torch.bfloat16, torch.float16)  # at most 11 significant bits, which TF32 inputs keep exactly


def _on_cuda(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda


def _exact_in_tf32(x: torch.Tensor, weight: torch.Tensor | None) -> bool:
    """Whether the rows that enter the product are exact in TF32: bf16 or float16 inputs (at most 11 significant
    bits, TF32 reads 11) scaled by sqrt of weights that are all 0 or 1. Products of two such values have at most 22
    significant bits and are exact in the float32 accumulator, so only the order of the additions changes."""
    if x.dtype not in TF32_EXACT_DTYPES:
        return False
    if weight is None:
        return True
    return bool(((weight == 0) | (weight == 1)).all())


@contextlib.contextmanager
def _tf32_matmul(enabled: bool):
    """torch.backends.cuda.matmul.allow_tf32 set for the duration when enabled, restored afterwards."""
    if not enabled:
        yield
        return
    matmul = torch.backends.cuda.matmul
    before = matmul.allow_tf32
    matmul.allow_tf32 = True
    try:
        yield
    finally:
        matmul.allow_tf32 = before


class Gram:
    """Running sum of weighted outer products of the rows of a layer's input."""

    def __init__(self, columns: int, device, dtype: torch.dtype = torch.float32):
        self.sum = torch.zeros(columns, columns, device=device, dtype=dtype)
        self.weight = 0.0

    def add(self, x: torch.Tensor, weight: torch.Tensor | None = None) -> None:
        """Add the rows of x [..., columns]; weight [...] holds one non-negative weight per row (None: every row
        counts once). Rows with zero weight, padding for instance, are left out. When the update fails (out of
        memory, for instance) the Gram stays as it was. On CUDA the product runs on TF32 tensor cores when that is
        exact (_exact_in_tf32), else in plain float32."""
        flat = x.detach().reshape(-1, x.shape[-1])
        if weight is None:
            flat = flat.to(self.sum.device, self.sum.dtype)
            added = float(flat.shape[0])
        else:
            w = weight.detach().reshape(-1).to(torch.float32)
            if w.numel() != flat.shape[0]:
                raise ValueError(f"{w.numel()} weights for {flat.shape[0]} rows")
            keep = w > 0
            flat = (
                flat[keep].to(self.sum.device, self.sum.dtype)
                * w[keep].to(self.sum.device, self.sum.dtype).sqrt()[:, None]
            )
            added = float(w[keep].sum())
        if flat.shape[0]:
            with _tf32_matmul(_on_cuda(self.sum) and _exact_in_tf32(x, weight)):
                self.sum.addmm_(flat.T, flat)
        self.weight += added

    def diagonal(self) -> torch.Tensor:
        """Weighted mean of x[j]^2 per column (float64, CPU); zeros before any row was added."""
        values = torch.diagonal(self.sum).detach().to("cpu", torch.float64)
        return values / self.weight if self.weight > 0 else torch.zeros_like(values)

    def factor(self, damping: float = feedback.DAMPING) -> torch.Tensor | None:
        """feedback.inverse_factor of the accumulated moment (float32, on the Gram's device), or None."""
        return feedback.inverse_factor(self.sum, self.weight, damping)


def gram_bytes(columns: int) -> int:
    """Bytes of one stored Gram matrix or factor of that width."""
    return GRAM_BYTES_PER_VALUE * columns * columns


def affordable(widths: dict[str, int], budget_bytes: float) -> list[str]:
    """The names whose Gram matrices fit budget_bytes together, narrow inputs first, in the order of `widths`.

    The budget must also cover the float64 workspace of factorising the widest chosen matrix, which is reserved
    before anything is granted."""
    chosen: list[str] = []
    used = 0
    for name in sorted(widths, key=lambda item: widths[item]):
        size = gram_bytes(widths[name])
        if used + size + FACTOR_WORKSPACE * size > budget_bytes:
            break
        chosen.append(name)
        used += size
    keep = set(chosen)
    return [name for name in widths if name in keep]


def stacks(shapes: dict[str, tuple[int, int]], with_factor: set[str], limit_bytes: float) -> list[list[str]]:
    """Group names into stacks of identical (rows, columns) for feedback.lattice_round / grid_round.

    Names in with_factor are stacked only with others in with_factor, and a stack's factors stay within limit_bytes
    (at least one matrix per stack). Order inside a stack and of the stacks follows `shapes`."""
    groups: dict[tuple[int, int, bool], list[list[str]]] = {}
    order: list[list[str]] = []
    for name, (rows, columns) in shapes.items():
        has_factor = name in with_factor
        key = (int(rows), int(columns), has_factor)
        per_matrix = gram_bytes(columns) if has_factor else GRAM_BYTES_PER_VALUE * rows * columns
        capacity = max(1, int(limit_bytes // max(1, per_matrix)))
        open_stacks = groups.setdefault(key, [])
        if not open_stacks or len(open_stacks[-1]) >= capacity:
            open_stacks.append([])
            order.append(open_stacks[-1])
        open_stacks[-1].append(name)
    return order
