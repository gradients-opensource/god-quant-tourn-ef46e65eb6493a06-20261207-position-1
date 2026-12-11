"""Training batch size and gradient checkpointing from measured steps.

After the first batch size whose step works (the starting size), `climb` times one step without gradient
checkpointing at that size and steps at 2x, 4x, 8x of it (up to a cap), and keeps the measured step of most padded
tokens per second whose peak memory stays under HEADROOM of every device involved (less what training will still
allocate) and whose step time still lets the shortest stage run its minimum of steps; the starting size always
counts. The trials stop once a size does not fit, does not grow the batch, or no longer raises the throughput of its
mode, and before a trial whose estimated cost would take the probe over its time budget.

The tracks supply the measurement (a callable that runs one trial and never raises) and decide where the probe runs:
only on CUDA and never on a relaunched worker.

Switches (module constants, read at every call; the environment sets them at import). Both are off: nothing
beyond the starting size is measured, as in commit 9ca59dd, until a run on a GPU has compared them.
- BATCH_PROBE (PERAS_BATCH_PROBE=1 turns it on): the steps at 2x, 4x, 8x;
- CHECKPOINT_PROBE (PERAS_CHECKPOINT_PROBE=1 turns it on): the step without gradient checkpointing.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import torch

from peras.cuda_health import is_out_of_memory  # noqa: F401 - the one classifier, also reached as throughput.is_out_of_memory

logger = logging.getLogger("peras")

BATCH_PROBE = os.environ.get("PERAS_BATCH_PROBE", "0") == "1"
CHECKPOINT_PROBE = os.environ.get("PERAS_CHECKPOINT_PROBE", "0") == "1"
HEADROOM = 0.88  # share of a device's total memory that a probed step's peak may reach
MAX_FACTOR = 8  # the largest batch probed, as a multiple of the starting size
MIN_BATCHES = 16  # a probed batch holds at most 1/MIN_BATCHES of the train sample's tokens
TIME_SHARE = 0.05  # the probe's share of the time of the stages it serves
COST_FACTOR = 3.0  # estimated seconds of a trial (two timed steps and the batch) / seconds of one step


@dataclass(frozen=True)
class Trial:
    """One measured size: requested batch tokens, gradient checkpointing, seconds of a step (None: the step failed),
    padded tokens of the measured batch, peak allocated bytes per device name, and whether it ran out of memory."""

    tokens: int
    checkpointing: bool
    seconds: float | None = None
    padded: int = 0
    peaks: Mapping[str, int] = field(default_factory=dict)
    out_of_memory: bool = False

    @property
    def rate(self) -> float:
        """Padded tokens per second (0 for a failed step)."""
        if self.seconds is None or self.seconds <= 0 or self.padded <= 0:
            return 0.0
        return self.padded / self.seconds


@dataclass(frozen=True)
class Choice:
    """The size and mode training runs with, the seconds of its step, and every trial in order (the start first)."""

    tokens: int
    checkpointing: bool
    seconds: float
    trials: tuple[Trial, ...]


def fits(trial: Trial, limits: Mapping[str, float]) -> bool:
    """Whether the step worked and its peak stays under the limit of every device in `limits` (a device without a
    reading does not fit)."""
    if trial.seconds is None:
        return False
    return all(trial.peaks.get(name, float("inf")) <= limit for name, limit in limits.items())


def climb(
    measure: Callable[[int, bool], Trial],
    start: Trial,
    *,
    limits: Mapping[str, float],
    cap: int,
    budget: float,
    max_step_seconds: float,
    upward: bool,
    without_checkpointing: bool,
    now: Callable[[], float] = time.time,
) -> Choice:
    """The batch size and checkpointing mode of most padded tokens per second among the start (which always counts)
    and the trials that fit `limits` and take at most max_step_seconds per step.

    measure(tokens, checkpointing) runs one trial and never raises. When without_checkpointing and the start used
    checkpointing, the start's size is timed without it. When upward, the sizes 2x, 4x, ... up to `cap` follow: each
    first without checkpointing while that still fits, else with the start's mode; the climb stops at a size where
    nothing fits, whose batch is not larger than the last one, or whose throughput does not beat the best of its mode.
    A trial runs only when the seconds spent since the call plus its estimate (COST_FACTOR x the last working step's
    seconds per padded token x its tokens) stay within `budget`."""
    started = now()
    trials = [start]
    best = start
    best_of_mode = {start.checkpointing: start}
    reference = start

    def affordable(tokens: int) -> bool:
        estimate = COST_FACTOR * (reference.seconds or 0.0) * tokens / max(1, reference.padded)
        return now() - started + estimate <= budget

    def accepted(trial: Trial) -> bool:
        return fits(trial, limits) and trial.seconds <= max_step_seconds

    def run(tokens: int, checkpointing: bool) -> Trial:
        nonlocal reference
        trial = measure(tokens, checkpointing)
        trials.append(trial)
        if trial.seconds is not None:
            reference = trial
        return trial

    if start.seconds is None:
        return Choice(start.tokens, start.checkpointing, float("inf"), tuple(trials))
    without = False
    if without_checkpointing and start.checkpointing and affordable(start.tokens):
        trial = run(start.tokens, False)
        if accepted(trial):
            without = True
            best_of_mode[False] = trial
            if trial.rate > best.rate:
                best = trial
    tokens, last_padded = start.tokens, start.padded
    while upward and 2 * tokens <= cap:
        tokens *= 2
        modes = [False, start.checkpointing] if without else [start.checkpointing]
        got = None
        for mode in modes:
            if not affordable(tokens):
                logger.info("batch probe: stopped before %d tokens, its estimate exceeds the time budget", tokens)
                return _choice(best, trials)
            trial = run(tokens, mode)
            if accepted(trial):
                got = trial
                break
            if not mode:
                without = False
        if got is None or got.padded <= last_padded:
            break
        last_padded = got.padded
        previous = best_of_mode.get(got.checkpointing)
        if previous is not None and got.rate <= previous.rate:
            break
        best_of_mode[got.checkpointing] = got
        if got.rate > best.rate:
            best = got
    return _choice(best, trials)


def _choice(best: Trial, trials: list[Trial]) -> Choice:
    return Choice(best.tokens, best.checkpointing, float(best.seconds), tuple(trials))


def typical_batch(examples, max_tokens: int) -> list[int]:
    """Indices of a typical batch: examples of median length and longer, until max_tokens padded tokens."""
    order = sorted(range(len(examples)), key=lambda i: len(examples[i].input_ids))
    middle = order[len(order) // 2 :]
    chosen, longest = [], 0
    for index in middle:
        longest = max(longest, len(examples[index].input_ids))
        if chosen and (len(chosen) + 1) * longest > max_tokens:
            break
        chosen.append(index)
    return chosen


def cap_for(start: int, examples) -> int:
    """The largest batch probed: MAX_FACTOR x the start, and at most 1/MIN_BATCHES of the sample's tokens (never
    under the start)."""
    tokens = sum(len(e.input_ids) for e in examples)
    return max(start, min(MAX_FACTOR * start, tokens // MIN_BATCHES))


# --------------------------------------------------------------------------------------------------------------
# CUDA memory readings (replaced by stubs in the tests)


def cuda_devices(devices: Iterable[torch.device]) -> list[torch.device]:
    """The distinct CUDA devices among `devices`, in order."""
    found: list[torch.device] = []
    for device in devices:
        device = torch.device(device)
        if device.type == "cuda" and device not in found:
            found.append(device)
    return found


def reset_peaks(devices: Iterable[torch.device]) -> None:
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)


def peaks(devices: Iterable[torch.device]) -> dict[str, int]:
    """torch.cuda.max_memory_allocated of every device since its last reset_peaks, by device name."""
    return {str(device): int(torch.cuda.max_memory_allocated(device)) for device in devices}


def limit(device: torch.device, reserve: float = 0.0) -> float:
    """HEADROOM x the device's total memory, less `reserve` bytes that training still allocates after the probe."""
    total = torch.cuda.get_device_properties(device).total_memory
    return HEADROOM * total - reserve
