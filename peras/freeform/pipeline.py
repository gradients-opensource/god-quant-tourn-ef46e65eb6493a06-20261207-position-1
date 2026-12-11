"""Freeform track pipeline.

R0  publish a lossless artifact (every tensor raw bf16) so a valid output exists within minutes.
R1  sensitivities G, X of every matrix from forward and backward passes on train rows, and in the same pass the
    second moment (Gram) of the input of every linear matrix that fits the memory budget.
plan  steps from the sensitivities; a matrix whose Gram factorises takes its column steps from the inverse factor
    and is rounded with error feedback, in stacks of equal shapes.
R2  search the global step multiplier alpha for the point of smallest expected effective size (point_score); a
    local model of ln(r - 1) against ln(alpha) aims at r_aim, then nearby draws try other roundings. Every
    evaluation quantises all matrices and measures r on the search rows. A matrix whose coded size would be at least
    RAW_FRACTION of its bf16 size stays raw. On a task without curvature: the largest alpha whose r stays at or under
    the landing target, by bracketing and bisection. A fresh run starts at R2_FIRST_FACTOR x alpha0. While no point
    is admissible, a search goes on past its own window and count of evaluations, moving alpha down,
    as long as one more evaluation and R4's own work fit before the exit time.
R3  with the matrices fixed, distil the raw tensors (norm weights, biases) towards the bf16 teacher, then search
    alpha again.
R4  encode, run decoder/decode.py on the result, check the decoded shards bit for bit against the intended tensors,
    measure r on the decoded model and publish it when its score beats the published one's (with a curvature the
    selection's point_score, else the effective size).
R5  while time allows one more evaluation and an encode, search on around the best point, then R4 once.

Every stage is sized from the remaining time and keeps the time R4 needs; any failure after R0 leaves the last
published artifact in place.

A relaunched worker (task.attempt > 0, after the worker before it died) halves its batch tokens per attempt. When a
valid output is in place it skips R0 and takes the published artifact's score from the state file (peras.relaunch),
recomputed from the exact bytes in the output; without a state that names the published file it uses ln(bytes), a
lower bound of that score, so that only a provably better artifact replaces it. R2 starts from the recorded alpha.
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

import peras
from peras import budget, cuda_health, feedback, manifest, memory, moments, relaunch, selfcheck, throughput
from peras.clock import Clock
from peras.contract import DEFAULT_CAP, DEFAULT_KNEE, TRACK_FREEFORM, Target, Task
from peras.data import (
    Example,
    batch_indices,
    collate,
    in_vocabulary,
    load_calibration,
    load_train_examples,
    max_length_for,
    regroup,
)
from peras.freeform import container, quantize, sensitivity, steptrain
from peras.freeform.rans import pick_lanes
from peras.modelio import LM_HEAD_WEIGHT, BaseModel, free_cuda_bytes, load_model
from peras.scoring import (
    distillation_loss,
    example_losses,
    output_head,
    ratio_of_means,
    ratio_sigma,
    supervised_distillation_loss,
)

logger = logging.getLogger("peras")

DECODER_PYTHON_ENV = "PERAS_DECODER_PYTHON"
DECODER_PATH = Path(peras.__file__).resolve().parent.parent / "decoder" / "decode.py"
REPORT_NAME = "freeform_report.json"
GENERATION_NAME = "payload-{:04d}.bin"
GENERATION_PATTERN = re.compile(r"payload-(\d+)\.bin")
MAX_BYTES_FACTOR = 1.25
SEED = 0

# Train tokens R3 draws its batches from: as many as the run can train on, up to the whole train split, the fixed
# track's rule (fixed.pipeline.TRAIN_TOKENS; DODI, 21 Nov 2026). The former 2^22 tokens (11,778 rows of task
# a15b846a's 28,857) made R3 stop at R3_MAX_EPOCHS on every H100 run (2,924 and 2,956 steps, about 670 s of a window of
# about 1,630 s) and repeat each row four times; the whole split is 4 epochs of about 7,000 steps there. R1's
# statistics keep their own R1_TOKEN_LIMIT.
TRAIN_TOKEN_BUDGET = 14_000_000
HOLDOUT_FRACTION = 0.2
HOLDOUT_MAX_ROWS = 256
CPU_BATCH_TOKENS = 4096
GPU_BATCH_TOKENS = (1024, 16384)
GPU_MEMORY_SHARE = 0.4
GRAM_MEMORY_SHARE = 0.45
DEDICATED_GRAM_SHARE = 0.7
DEDICATED_STACK_SHARE = 0.6
CPU_GRAM_BYTES = 4 << 30
CPU_GRAM_RAM_SHARE = 0.2
FACTOR_TIME_FRACTION = 0.15
MIN_GRAM_TOKENS_PER_COLUMN = 2.0
ROUND_COPIES = 5
RAW_FRACTION = 0.9

R1_TIME_FRACTION = 0.15
R1_TOKEN_LIMIT = 1 << 20
R2_TIME_FRACTION = 0.4
R2_MAX_EVALS = 10
R2_STEP = 4.0
# The first evaluation of a fresh run is at R2_FIRST_FACTOR x alpha0 (quantize.initial_alpha). At alpha0 the first
# evaluation of all three real-model runs so far was above the cap or far above the aim: r = 1.2247 and 1.2285 (a
# fine-tuned 0.5e9 Qwen2, two commits) and 1.08386 (a 1.1e9 Llama-family model), with the aim at 1.036 to 1.04; with
# r - 1 growing as alpha^2.2 the aim sat at 0.46, 0.46 and 0.69 of alpha0. Two model families, measured on CPUs with
# 36 to 51 thousand statistics tokens: the factor is provisional until GPU runs. A relaunched worker starts from its
# recorded alpha instead.
R2_FIRST_FACTOR = 0.5
R3_MAX_EVALS = 6
R3_STEP = 1.25
R3_TIME_FRACTION = 0.6
R3_MIN_SECONDS = 20.0
R3_MAX_EPOCHS = 4
R3_LEARNING_RATE = 2e-4
R3_CE_WEIGHT = 0.25
R3_STATE_BYTES = 12  # Adam moments (8 bytes) and the float32 master gradient (4) of a trained raw parameter
# R3 trains the row and column steps of the coded matrices (steptrain) instead of the raw tensors; on by default since
# 22 Nov 2026 (PERAS_STEP_TRAIN=0 trains the raw tensors as before). The pod controls of 18 Nov 2026 found the steps
# carry R3's gain and the raw tensors none; on the H100 (task a15b846a, scored by the validator's functions on the eval
# rows) steps at a coarser alpha beat raw-tensor training in both pairings: 592.3 against about 683 MB effective
# (21-22 Nov, the former selection) and 592.25 against 605.8 MB (22 Nov, the trend selection and all train rows), the
# raw tensors' gain on the calibration rows (0.004 to 0.0055) not showing on the eval rows. DODI's decision of 22 Nov
# 2026: on by default from that task's evidence.
STEP_TRAIN = os.environ.get("PERAS_STEP_TRAIN", "1") == "1"
STEP_LEARNING_RATE = 5e-4
# With STEP_TRAIN, R3 trains the steps at a coarser alpha than the best point's, chosen on the search's local trend so
# that the untrained r there is r_aim + STEP_GAIN, the r the training is expected to win back; on by default with
# STEP_TRAIN since 22 Nov 2026 (PERAS_STEP_TRAIN_COARSE=0 trains at the best point's alpha). Measured on the first GPU
# gate (21 Nov 2026, 1.54e9 model, one H100 SXM), the reason for the coarser alpha: at the best point's
# alpha 2,513 steps lowered r from 1.03773 to 1.03581 (0.0019) and nothing converted it into bytes, so S was 0.5 %
# worse than without step training. At most a factor STEP_COARSE_MAX above the best point's alpha.
STEP_TRAIN_COARSE = os.environ.get("PERAS_STEP_TRAIN_COARSE", "1") == "1"
STEP_GAIN = 0.002
STEP_COARSE_MAX = 1.1
R3_PROBE_MIN_STEPS = 20  # a probed R3 step takes at most 1 / R3_PROBE_MIN_STEPS of the R3 window
SEARCH_TOLERANCE = 0.02
SEARCH_RANGE = 1e4
# while no point of the searched raw tensors and epoch is admissible, every move goes down by at least this factor from
# the smallest measured alpha (and at most the stage's step), so a run of inadmissible points cannot stall or go back up
RESCUE_STEP = 1.25
EVAL_SLACK = 1.2

STEPPED = "stepped"
OUT_OF_MEMORY = "out of memory"
NOT_FINITE = "not finite"

MIN_MARGIN = 0.002
SIGMA_FALLBACK = 0.02
CLIFF_SIGMAS = 2.0
MODEL_SIGMA = 0.002
CAP_Z = 3.09
KAPPA_FALLBACK = 5.0
KAPPA_RANGE = (1.0, 20.0)
EXPONENT_FALLBACK = 2.0
EXPONENT_RANGE = (1.0, 6.0)
MIN_EXCESS = 1e-4
DRAW_STEP = 0.03
DRAW_COUNT = 10
DRAW_SEPARATION = 0.01
R5_MAX_EVALS = 2 * DRAW_COUNT + 10
# Selection by the local trend: with TREND_SELECT and a curvature, a point is scored at the r of the least-squares line
# ln(r - 1) = u + p ln(alpha) through the TREND_NEIGHBOURS points nearest it (same raw tensors, rounding epoch, no
# trained steps; within a factor 1 + TREND_WINDOW in alpha), with the line's standard error added to its sigma, not
# at its own measured r (local_trend, FreeformRun._rescore). Measured on two H100 sessions (21 and 22 Nov 2026, four
# freeform runs): one rounding deviates from that line by 0.0014 to 0.0064 (sd near the knee), and the deviation is a
# property of the calibration rows that the scored rows do not share, so the measured minimum among 20 to 35 roundings
# chose luck. Task a15b846a published a point measured 0.0096 under its trend; on the eval rows it scored r 1.0487
# (its trend 1.0453), a penalty of x1.21; the unselected point of the other run scored 0.0006 over its measurement.
# A Monte Carlo on this search with those scatters (lab_18_trend_select_20261122, 128 worlds, 300 paired trials each:
# smooth and kinked curves, scatter 0.0015 to 0.0065, bootstrap sigma 1.3 and 2 times the scatter, rho 0 and 0.3)
# gives +0.8 % in ln S on average, +1 to +3 % at the scatter of a15b846a, -0.24 % in the worst band (a kink at the
# knee with scatter 0.0015); the point's own reading stays in its line (leaving it out lost up to 3 % on kinks), and a
# window of 15 % with 6 neighbours beat 25 % with 8 there. PERAS_TREND_SELECT=0 scores by the measured r as before.
TREND_SELECT = os.environ.get("PERAS_TREND_SELECT", "1") == "1"
TREND_NEIGHBOURS = 6
TREND_WINDOW = 0.15
TREND_MIN_POINTS = 4

PROBE_SYMBOLS = 1 << 26
FALLBACK_ENCODE_RATE = 5e6
FALLBACK_DECODE_RATE = 1e7
FALLBACK_DISK_RATE = 2e8
R4_SAFETY = 1.5
R4_FIXED_SECONDS = 30.0
PARALLEL_EFFICIENCY = 0.5
DECODE_TIMEOUT_SECONDS = 900.0
DECODE_TIME_LIMIT = 450.0
MIN_CHUNK_SYMBOLS = 1 << 27
HEADER_BYTES = 4096
HEADER_BYTES_PER_TENSOR = 64
MANIFEST_BYTES = 256


@dataclass
class Point:
    """One evaluated alpha: measured r, its noise, the r the search aimed at when the point was measured (`target`;
    on a cliff task the landing target, which also decides feasibility), estimated bytes, effective size S at the
    measured r, the raw state and rounding epoch (FreeformRun.epoch) it was measured under, and its score (the
    expected log of S, see point_score; infinite when the point is not admissible). Without a score, a point scores
    as on a cliff task: ln(estimated bytes) when r <= target, else infinite."""

    stage: str
    alpha: float
    r: float
    sigma: float
    target: float
    estimated_bytes: float
    size: float
    raw_state: int
    epoch: int = 0
    score: float | None = None
    steps_state: int | None = None  # FreeformRun.step_states index: the point serves R3's trained steps
    r_trend: float = math.nan  # the local trend's r at alpha when the score was taken from it (FreeformRun._rescore)
    trend_se: float = math.nan  # that trend's standard error in r

    def __post_init__(self) -> None:
        if self.score is None:
            self.score = _cliff_score(self.estimated_bytes, self.r, self.target)

    @property
    def feasible(self) -> bool:
        """Admissible: the score is finite (on a cliff task, r <= target)."""
        return self.score < math.inf


def _limits(target: Target) -> tuple[float, float]:
    """(knee, cap) of a task, with the contract's defaults where the task has none; the knee never exceeds the cap."""
    cap = target.cap if target.cap is not None and target.cap > 0 else DEFAULT_CAP
    knee = min(target.knee if target.knee is not None and target.knee > 0 else DEFAULT_KNEE, cap)
    return knee, cap


def noise_scale(sigma: float) -> float:
    """Standard deviation s of the scored r around the measured r: the bootstrap's sigma (SIGMA_FALLBACK when it is
    not finite) combined with MODEL_SIGMA, s^2 = sigma^2 + MODEL_SIGMA^2."""
    noise = sigma if math.isfinite(sigma) else SIGMA_FALLBACK
    return math.hypot(noise, MODEL_SIGMA)


def _normal_pdf(a: float) -> float:
    return math.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)


def _normal_cdf(a: float) -> float:
    return 0.5 * math.erfc(-a / math.sqrt(2.0))


def expected_square_excess(x: float, s: float) -> float:
    """E[max(0, x + e)^2] for e normal with mean 0 and standard deviation s: s^2 [(a^2 + 1) Phi(a) + a phi(a)] with
    a = x / s, and max(0, x)^2 when s is 0."""
    if not s > 0:
        return max(0.0, x) ** 2
    a = x / s
    return s * s * max(0.0, (a * a + 1.0) * _normal_cdf(a) + a * _normal_pdf(a))


def optimal_offset(kappa: float, curvature: float, s: float) -> float:
    """x* minimising -kappa x + curvature E[max(0, x + e)^2] (e normal, standard deviation s): the offset from the
    knee at which one more unit of r saves as much log size as it costs in expected penalty. Bisection on a for
    -kappa + 2 curvature s [phi(a) + a Phi(a)] = 0, a = x / s, whose left side increases with a."""
    if not (curvature > 0 and s > 0 and kappa > 0):
        return 0.0
    goal = kappa / (2.0 * curvature * s)
    low, high = -40.0, 40.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if _normal_pdf(middle) + middle * _normal_cdf(middle) < goal:
            low = middle
        else:
            high = middle
        if high - low < 1e-12:
            break
    return 0.5 * (low + high) * s


def landing_target(target: Target, sigma: float, kappa: float = KAPPA_FALLBACK) -> float:
    """Where r should land. With a curvature c: the aim knee + x* (optimal_offset with s = noise_scale(sigma) and
    kappa = -d ln(bytes) / d r), at most cap - CAP_Z s. On a cliff task (no curvature): cap - 2 sigma, never above
    the knee."""
    knee, cap = _limits(target)
    if not target.curvature:
        noise = sigma if math.isfinite(sigma) else SIGMA_FALLBACK
        return min(knee, cap - CLIFF_SIGMAS * noise)
    s = noise_scale(sigma)
    return min(knee + optimal_offset(kappa, target.curvature, s), cap - CAP_Z * s)


def _cliff_score(total_bytes: float, r: float, landing: float) -> float:
    """ln(bytes) when r is at or under the landing target, else infinite."""
    if not r <= landing:
        return math.inf
    return math.log(total_bytes) if total_bytes > 0 else -math.inf


def point_score(total_bytes: float, r: float, sigma: float, target: Target) -> float:
    """The selection score of a point, smaller is better.

    With a curvature c: E[ln S] = ln(bytes) + c E[max(0, r + e - knee)^2] when the scored ratio is r + e with e
    normal of standard deviation s = noise_scale(sigma); infinite when r is not finite or r + CAP_Z s exceeds the
    cap (a one in a thousand risk of ranking last). On a cliff task: ln(bytes) when r <= landing_target, else
    infinite (feasibility as before, smaller bytes better)."""
    knee, cap = _limits(target)
    if not target.curvature:
        return _cliff_score(total_bytes, r, landing_target(target, sigma))
    s = noise_scale(sigma)
    if not (math.isfinite(r) and r + CAP_Z * s <= cap and total_bytes > 0):
        return math.inf
    return math.log(total_bytes) + target.curvature * expected_square_excess(r - knee, s)


def expected_size(score: float) -> float:
    """exp(score): the expected-size score as bytes (infinite when it overflows)."""
    try:
        return math.exp(score)
    except OverflowError:
        return math.inf


def byte_slope(points: list[Point], knee: float) -> float:
    """kappa = -d ln(bytes) / d r between the two points nearest the knee (one on each side when there are such),
    clamped to KAPPA_RANGE; KAPPA_FALLBACK without two points of distinct r. Points with a non-finite r, r above
    the cap or no bytes must be left out by the caller."""
    pairs = [(p.r, math.log(p.estimated_bytes)) for p in points]
    below = [q for q in pairs if q[0] <= knee]
    above = [q for q in pairs if q[0] > knee]
    if below and above:
        first, second = max(below), min(above)
    elif len(pairs) >= 2:
        first, second = sorted(pairs, key=lambda q: abs(q[0] - knee))[:2]
    else:
        return KAPPA_FALLBACK
    change = second[0] - first[0]
    if not abs(change) > 1e-12:
        return KAPPA_FALLBACK
    slope = -(second[1] - first[1]) / change
    low, high = KAPPA_RANGE
    return min(high, max(low, slope)) if math.isfinite(slope) else KAPPA_FALLBACK


def _log_excess(r: float) -> float:
    """ln(r - 1), with r - 1 taken as MIN_EXCESS when it is smaller (r can be below 1)."""
    return math.log(max(r - 1.0, MIN_EXCESS))


def trend_exponent(points: list[Point], aim: float) -> float:
    """p of the local model ln(r - 1) = u + p ln(alpha): EXPONENT_FALLBACK from fewer than two points, else the slope
    between the two points nearest `aim` (one on each side when there are such), clamped to EXPONENT_RANGE."""
    if len(points) < 2:
        return EXPONENT_FALLBACK
    below = [p for p in points if p.r <= aim]
    above = [p for p in points if p.r > aim]
    if below and above:
        first, second = max(below, key=lambda p: p.r), min(above, key=lambda p: p.r)
    else:
        first, second = sorted(points, key=lambda p: abs(p.r - aim))[:2]
    distance = math.log(second.alpha) - math.log(first.alpha)
    if not abs(distance) > 1e-12:
        return EXPONENT_FALLBACK
    slope = (_log_excess(second.r) - _log_excess(first.r)) / distance
    low, high = EXPONENT_RANGE
    return min(high, max(low, slope)) if math.isfinite(slope) else EXPONENT_FALLBACK


def local_trend(points: list[Point], alpha: float, cap: float) -> tuple[float, float] | None:
    """(r, standard error of that r) at alpha on the least-squares line ln(r - 1) = u + p ln(alpha) through the at
    most TREND_NEIGHBOURS points nearest alpha on a log scale and within a factor 1 + TREND_WINDOW of it, among those
    with a finite r at or under the cap (r - 1 as _log_excess takes it). The slope is clamped to EXPONENT_RANGE and the
    standard error is the line's at alpha, from the residuals (n - 2 degrees of freedom). None with fewer than
    TREND_MIN_POINTS such points or without spread in alpha."""
    x0 = math.log(alpha)
    reach = math.log1p(TREND_WINDOW)
    near = [
        (abs(math.log(p.alpha) - x0), math.log(p.alpha), _log_excess(p.r))
        for p in points
        if math.isfinite(p.r) and p.r <= cap and p.alpha > 0 and abs(math.log(p.alpha) - x0) <= reach
    ]
    near = sorted(near)[:TREND_NEIGHBOURS]
    n = len(near)
    if n < TREND_MIN_POINTS:
        return None
    xs, ys = [x for _, x, _ in near], [y for _, _, y in near]
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if not sxx > 1e-12:
        return None
    low, high = EXPONENT_RANGE
    slope = min(high, max(low, sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx))
    residual = sum((y - my - slope * (x - mx)) ** 2 for x, y in zip(xs, ys)) / (n - 2)
    excess = math.exp(my + slope * (x0 - mx))
    se = excess * math.sqrt(residual * (1.0 / n + (x0 - mx) ** 2 / sxx))
    return 1.0 + excess, se


def coarse_step_alpha(points: list[Point], best: Point, aim: float, gain: float = STEP_GAIN) -> float:
    """The alpha R3 trains the steps at with STEP_TRAIN_COARSE: where the local model ln(r - 1) = u + p ln(alpha)
    through the best point (p = trend_exponent of `points`) puts r at aim + gain, never below the best point's alpha
    and at most STEP_COARSE_MAX times it."""
    exponent = trend_exponent(points, aim)
    alpha = best.alpha * math.exp((_log_excess(aim + gain) - _log_excess(best.r)) / exponent)
    if not math.isfinite(alpha):
        return best.alpha
    return min(max(alpha, best.alpha), STEP_COARSE_MAX * best.alpha)


def effective_size(total_bytes: float, r: float, target: Target) -> float:
    """S = bytes x exp(curvature x max(0, r - knee)^2); infinite above the cap."""
    knee, cap = _limits(target)
    if not r <= cap:
        return math.inf
    if not target.curvature:
        return float(total_bytes)
    return float(total_bytes) * math.exp(target.curvature * max(0.0, r - knee) ** 2)


def measure(model, rows: list[Example], device) -> tuple[float, float]:
    """(r, sigma) on rows that carry a reference loss; r is computed exactly as scoring.loss_ratio does (inf when a
    student loss is not finite)."""
    student = example_losses(model, rows, device)
    references = [e.reference_loss for e in rows]
    r, _ = ratio_of_means(student, references)
    return r, ratio_sigma(student, references)


def pick_device() -> torch.device:
    """The first CUDA device when there is one, else the CPU."""
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def gram_device(device: torch.device) -> torch.device:
    """Where the second moments live: the second GPU when there is one, else the model's device."""
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        return torch.device("cuda:1")
    return device


def memory_budget(device: torch.device, share: float = GRAM_MEMORY_SHARE) -> float:
    """Bytes the second moments or the stacked rounding may use on `device`: `share` of the free memory of a GPU
    (read after emptying the cache, whose blocks count as used), min(CPU_GRAM_BYTES, CPU_GRAM_RAM_SHARE x the
    memory this process may fill: the host's physical memory capped by the container's limit, memory.total_bytes) on
    the CPU, whatever the share."""
    if device.type == "cuda":
        return share * free_cuda_bytes(device)
    return float(min(CPU_GRAM_BYTES, CPU_GRAM_RAM_SHARE * memory.total_bytes()))


def batch_tokens(model, device: torch.device) -> int:
    """Padded tokens per training batch, from the free device memory and the model's width and vocabulary."""
    if device.type != "cuda":
        return CPU_BATCH_TOKENS
    config = model.config
    vocab = int(getattr(config, "vocab_size", 0) or model.get_input_embeddings().weight.shape[0])
    hidden = int(getattr(config, "hidden_size", 4096))
    layers = int(getattr(config, "num_hidden_layers", 32))
    per_token = 16 * vocab + 48 * hidden * layers
    free = free_cuda_bytes(device)
    low, high = GPU_BATCH_TOKENS
    return int(min(high, max(low, GPU_MEMORY_SHARE * free / per_token)))


def decode_payload(artifact_dir: Path, output_dir: Path, timeout: float) -> float:
    """Run decoder/decode.py on artifact_dir into a fresh output_dir; returns the wall time. Raises on failure.

    The decoder runs in its own process group, so a timeout also ends the chunk decoders it started."""
    python = os.environ.get(DECODER_PYTHON_ENV) or sys.executable
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    started = time.time()
    process = subprocess.Popen(
        [python, str(DECODER_PATH), str(artifact_dir), str(output_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(artifact_dir.parent),
        start_new_session=True,
    )
    try:
        _, stderr = process.communicate(timeout=max(1.0, timeout))
    except subprocess.TimeoutExpired:
        _kill_group(process)
        raise
    if process.returncode != 0:
        lines = [line for line in stderr.splitlines() if line.strip()]
        raise RuntimeError(f"decoder exited with {process.returncode}: {lines[-1] if lines else 'no stderr'}")
    return time.time() - started


def _kill_group(process: subprocess.Popen) -> None:
    """SIGKILL a process group started with start_new_session and reap its leader."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()
    process.communicate()


def _speedup(workers: int) -> float:
    """Assumed speed-up of `workers` parallel coder processes over one."""
    return max(1.0, PARALLEL_EFFICIENCY * workers)


def _fresh_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def _bits_tensor(bits: np.ndarray) -> torch.Tensor:
    """uint16 bf16 patterns as an int16 torch tensor (a copy)."""
    return torch.from_numpy(np.array(bits, dtype=np.uint16).view(np.int16))


@dataclass
class Stack:
    """Matrices of one shape rounded together with error feedback: names and their inverse factors [n, cols, cols]."""

    names: list[str]
    upper: torch.Tensor


def _byte_class(name: str) -> str:
    """The class of a coded matrix for the byte-share line: embedding, head, attention, mlp or other."""
    if "embed_tokens" in name or name.endswith("wte.weight"):
        return "embedding"
    if "lm_head" in name:
        return "head"
    if ".self_attn." in name or ".attention." in name:
        return "attention"
    if ".mlp." in name:
        return "mlp"
    return "other"


class FreeformRun:
    """State of one freeform task across the stages."""

    attempt = 0  # the task's attempt number, set by execute (0: first worker)
    inherited = False  # a valid output of an earlier attempt is in place: R0 is skipped
    start_alpha: float | None = None  # where R2 starts on a relaunch (the published artifact's alpha), else alpha0
    published_entry: dict | None = None  # what the state file records as published

    def __init__(self, task: Task, clock: Clock):
        self.task = task
        self.clock = clock
        self.base = BaseModel(task.model_dir)
        self.max_bytes = int(MAX_BYTES_FACTOR * self.base.bf16_bytes)
        self.shapes = {name: tuple(info.shape) for name, info in self.base.tensors.items()}
        self.generation = 0
        self.published_size = math.inf
        self.published_score = math.inf
        self.published_point: Point | None = None
        self.points: list[Point] = []
        self.raw_states: list[dict[str, torch.Tensor]] = []
        self.history: list[dict] = []
        self.stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.steps: dict[str, quantize.Steps] = {}
        self.grams: dict[str, moments.Gram] = {}
        self.stacks: list[Stack] = []
        self.epoch = 0
        self.disk_rate = FALLBACK_DISK_RATE
        self.encode_rate = FALLBACK_ENCODE_RATE
        self.decode_rate = FALLBACK_DECODE_RATE
        self.decoder_startup = 1.0
        self.chunk_symbols = container.CHUNK_SYMBOLS
        self.eval_seconds = 0.0
        self.round_seconds = 0.0
        self.r4_seconds = 0.0
        self.alpha0 = 1.0

    def execute(self) -> None:
        """Run R0-R5; each stage failure is logged and the run continues with what it has. A relaunched worker first
        takes over what an earlier attempt published (_inherit) and then skips R0 when a valid output is in place."""
        self.attempt = self.task.attempt
        # what the validator priced for this task (peras/budget.py); information for the log, no plan depends on it
        budget.safely(
            lambda: budget.log_start(
                "freeform",
                self.task.hours,
                self.base.bf16_bytes / 2,
                self.task.baseline_stats,
                max(1, torch.cuda.device_count()),
            )
        )
        if self.attempt:
            self._stage("inherit", self._inherit)
        if self.inherited:
            logger.info("R0 skipped: the earlier attempt's output stays (expected size %.0f)", self._published_bound())
        else:
            self._stage("R0", self.r0)
        if not self._stage("load", self.prepare):
            return
        self._stage("R1", self.r1)
        if not self._stage("plan", self.make_plan) or not self.steps:
            logger.info("freeform: nothing to quantise, the published artifact stays")
            return
        self._stage("probe", self.probe)
        self._stage("R2", lambda: self.r2(self.start_alpha))
        self._encode_best()
        self._stage("R3", self.r3)
        self._encode_best()
        self._stage("R5", self.r5)

    def _encode_best(self) -> None:
        """R4 on the best point of the current rounding epoch. When a stack fell back to plain rounding after points
        were measured (a new epoch), the old points no longer describe what would be encoded: R2 searches again,
        starting from the old best alpha and on that point's raw tensors (so a search after R3 keeps what R3 trained),
        before R4. Repeats while stacks keep falling back (at most once per stack); a point R4 already tried here is
        not encoded a second time."""
        attempted = None
        while True:
            epoch = self.epoch
            stale = self._stale_best()
            if self.best() is None and stale is not None:
                logger.info("freeform: points of an earlier rounding epoch are stale, R2 searches again")
                self._stage("R2", lambda: self.r2(stale.alpha, stale.raw_state))
            best = self.best()
            if best is not None and best is not self.published_point and best is not attempted:
                attempted = best
                self._stage("R4", lambda: self.r4(best))
            if self.epoch == epoch:
                return

    def _stage(self, name: str, action: Callable[[], object]) -> bool:
        """Run a stage; False (logged) when it raised. A failure other than out-of-memory while the process uses CUDA
        has the device probed after the handler has ended (cuda_health.exit_if_broken): a worker under the supervisor
        whose device no longer works ends there for a relaunch."""
        started = time.time()
        try:
            action()
        except Exception as exc:
            logger.error("freeform %s failed after %.1f s:\n%s", name, time.time() - started, traceback.format_exc())
            probe = cuda_health.needs_probe(exc)
        else:
            logger.info("freeform %s done in %.1f s, %.0f s left", name, time.time() - started, self.clock.remaining())
            memory.log_stage(TRACK_FREEFORM, name)
            return True
        memory.log_stage(TRACK_FREEFORM, name, "failed")
        if probe:
            cuda_health.exit_if_broken(self.task.output_dir, f"freeform {name}")
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                logger.warning("emptying the CUDA cache failed")
        return False

    # relaunch -----------------------------------------------------------------------------------------------------

    def _inherit(self) -> None:
        """What a relaunched worker takes over. Generation numbers continue after every name the output or the state
        file holds, so that no publication overwrites the published file. With a valid output, R0 is skipped and the
        published score is the state's entry for the published file name (the pending entry when the dead worker was
        publishing that file), recomputed from the exact bytes in the output; R2 starts from its alpha. Without an
        entry for that name the score is ln(bytes), which is at most the score of any artifact of those bytes."""
        task = self.task
        state = relaunch.read_state(task.scratch_dir, TRACK_FREEFORM)
        entries = [e for e in (relaunch.entry(state, "pending"), relaunch.entry(state, "published")) if e]
        self.generation = max([self.generation] + [_generation_of(str(e.get("name"))) for e in entries])
        if not manifest.has_valid_output(task.output_dir, task.task_id, TRACK_FREEFORM):
            logger.info("relaunch %d: no valid output in place, the normal pipeline runs from R0", self.attempt)
            return
        # until the published score is known nothing may replace the output (a failure below leaves it so)
        self.inherited, self.published_score = True, -math.inf
        listed = json.loads((task.output_dir / manifest.MANIFEST_NAME).read_text(encoding="utf-8"))["files"]
        files = {str(f["name"]): int(f["bytes"]) for f in listed}
        self.generation = max([self.generation] + [_generation_of(name) for name in files])
        total = sum(files.values()) + (task.output_dir / manifest.MANIFEST_NAME).stat().st_size
        entry = next((e for e in entries if e.get("name") in files), None)
        r, sigma = relaunch.number(entry, "r"), relaunch.number(entry, "sigma")
        scored_r, scored_sigma = relaunch.number(entry, "scored_r"), relaunch.number(entry, "scored_sigma")
        if scored_r is not None and scored_sigma is not None:
            # the artifact was scored at its point's local trend (TREND_SELECT): the relaunch scores it so again
            r, sigma = scored_r, scored_sigma
        if entry is None or r is None or sigma is None:
            self.published_size = float(total)
            self.published_score = math.log(total)
            logger.warning(
                "relaunch %d: a valid output of %d bytes but no state that describes it: an artifact is published only "
                "when its expected size is under those bytes",
                self.attempt,
                total,
            )
            return
        self.published_size = effective_size(total, r, task.target)
        self.published_score = self._publication_score(total, r, sigma)
        self.published_entry = {**entry, "bytes": total, "score": self.published_score}
        alpha = relaunch.number(entry, "alpha")
        if alpha is not None and math.isfinite(alpha) and alpha > 0:
            self.start_alpha = alpha
        logger.info(
            "relaunch %d: %s published (%d bytes, r %.5f, sigma %.4f, expected size %.0f), R2 starts at alpha %s, "
            "next generation %d",
            self.attempt,
            entry.get("name"),
            total,
            r,
            sigma,
            expected_size(self.published_score),
            f"{self.start_alpha:.5g}" if self.start_alpha is not None else "alpha0",
            self.generation + 1,
        )

    def _published_bound(self) -> float:
        return expected_size(self.published_score) if math.isfinite(self.published_score) else math.inf

    def _entry(
        self,
        name: str,
        stage: str,
        total: float,
        r: float,
        sigma: float,
        point: Point | None,
        scored_r: float | None = None,
        scored_sigma: float | None = None,
    ) -> dict:
        """A publication as the state file records it: r and sigma are the artifact's own measurement; scored_r and
        scored_sigma, when given and different, the r and sigma it was scored at (its point's local trend,
        TREND_SELECT), from which the score is taken and a relaunch takes it again."""
        scored = scored_r is not None and scored_sigma is not None and (scored_r, scored_sigma) != (r, sigma)
        entry = {
            "name": name,
            "stage": stage,
            "score": self._publication_score(total, *((scored_r, scored_sigma) if scored else (r, sigma))),
            "bytes": total,
            "r": r,
            "sigma": sigma,
            "alpha": point.alpha if point is not None else None,
        }
        if scored:
            entry["scored_r"], entry["scored_sigma"] = scored_r, scored_sigma
        return entry

    def _published_score_now(self) -> float:
        """The published artifact's score at what is known now: when its point (of this rounding epoch) has a local
        trend, the trend may have moved with the points measured near it since, so the score is taken again from the
        current trend (_scored) with the artifact's own measurement; else the recorded score."""
        point, entry = self.published_point, self.published_entry
        if point is None or entry is None or point.epoch != self.epoch or not math.isfinite(point.r_trend):
            return self.published_score
        measured, measured_sigma = entry.get("r"), entry.get("sigma")
        if measured is None or measured_sigma is None:
            return self.published_score
        r, sigma = self._scored(point, measured, measured_sigma)
        return self._publication_score(entry["bytes"], r, sigma)

    def _save_state(self, pending: dict | None = None) -> None:
        relaunch.write_state(self.task.scratch_dir, TRACK_FREEFORM, self.attempt, self.published_entry, pending)

    # R0 -----------------------------------------------------------------------------------------------------------

    def r0(self) -> None:
        started = time.time()
        tensors = quantize.build_tensors(self.base, None, {})
        name, stage = self._next_generation()
        payload = stage / name
        container.write_payload(tensors, payload)
        elapsed = max(time.time() - started, 1e-3)
        self.disk_rate = self.base.bf16_bytes / elapsed
        self._save_state(pending=self._entry(name, "R0", payload.stat().st_size + MANIFEST_BYTES, 1.0, 0.0, None))
        total = self._publish(name, payload)
        self.published_size = effective_size(total, 1.0, self.task.target)
        self.published_score = self._publication_score(total, 1.0, 0.0)
        self.published_entry = self._entry(name, "R0", total, 1.0, 0.0, None)
        self._save_state()
        self._record(name, total, 1.0, None, "R0")
        logger.info("R0 published %s: %d bytes (bf16 %d) in %.1f s", name, total, self.base.bf16_bytes, elapsed)

    def _publish(self, name: str, payload: Path) -> int:
        task = self.task
        return manifest.publish(task.output_dir, task.task_id, TRACK_FREEFORM, {name: payload}, self.max_bytes)

    def _next_generation(self) -> tuple[str, Path]:
        self.generation += 1
        name = GENERATION_NAME.format(self.generation)
        return name, _fresh_dir(self.task.scratch_dir / f"generation-{self.generation:04d}")

    # loading ------------------------------------------------------------------------------------------------------

    def prepare(self) -> None:
        torch.manual_seed(SEED)
        self.device = pick_device()
        self.model, tokenizer = load_model(self.task.model_dir, self.device, tie_head=self.base.tied)
        self.teacher = copy.deepcopy(self.model).eval()
        self.teacher.requires_grad_(False)
        self.gram_device = gram_device(self.device)
        self.grams = self._allocate_grams()
        self.batch_tokens = relaunch.halved(
            batch_tokens(self.model, self.device), self.attempt, sensitivity.MIN_BATCH_TOKENS
        )
        max_len = max_length_for(self.base.config)
        rows = int(self.model.get_input_embeddings().weight.shape[0])
        train = in_vocabulary(self._train_examples(tokenizer, max_len), rows)
        calibration = self._calibration()
        usable = in_vocabulary(calibration, rows)
        if len(usable) < len(calibration):
            logger.warning(
                "%d calibration rows hold token ids beyond the %d embedding rows", len(calibration) - len(usable), rows
            )
        calibration = usable
        seen = {tuple(e.input_ids) for e in calibration}
        train = [e for e in train if tuple(e.input_ids) not in seen]
        self.search_rows = self._with_teacher_reference(calibration) if calibration else []
        self.train = train
        if not self.search_rows:
            rows, self.train = self._hold_out(train)
            logger.warning("no usable calibration rows: searching on %d held-out train rows", len(rows))
            self.search_rows = self._with_teacher_reference(rows)
            if not self.search_rows:
                raise ValueError("no rows to measure r on")
        logger.info(
            "loaded on %s: %d train rows, %d search rows, batch %d tokens",
            self.device,
            len(self.train),
            len(self.search_rows),
            self.batch_tokens,
        )

    def _allocate_grams(self) -> dict[str, moments.Gram]:
        """Grams for the coded linear matrices that fit memory_budget, narrow inputs first; none on any failure."""
        try:
            embedding = self.model.get_input_embeddings()
            targets = sensitivity.linear_targets(self.model, self.base, {id(embedding.weight)})
            coded = set(quantize.matrix_names(self.model, self.base))
            widths = {name: int(m.in_features) for name, m in targets.items() if name in coded}
            budget = memory_budget(self.gram_device, self._share(GRAM_MEMORY_SHARE, DEDICATED_GRAM_SHARE))
            names = moments.affordable(widths, budget)
            grams = {name: moments.Gram(widths[name], self.gram_device) for name in names}
        except Exception as error:
            logger.warning("no second moments: %s", error)
            if self.gram_device.type == "cuda":
                torch.cuda.empty_cache()
            return {}
        logger.info(
            "second moments for %d of %d linear matrices on %s: %.0f MiB of a %.0f MiB budget",
            len(grams),
            len(widths),
            self.gram_device,
            sum(moments.gram_bytes(widths[n]) for n in grams) / 2**20,
            budget / 2**20,
        )
        return grams

    def _share(self, shared: float, dedicated: float) -> float:
        """The memory share for the second moments and stacks: `dedicated` when they have a GPU of their own (nothing
        else lives on the second GPU), `shared` when they sit beside the models."""
        return dedicated if self.gram_device != self.device else shared

    def _train_examples(self, tokenizer, max_len: int) -> list[Example]:
        try:
            return load_train_examples(self.task, tokenizer, max_len, TRAIN_TOKEN_BUDGET, seed=SEED)
        except Exception:
            logger.exception("train split unusable")
            return []

    def _calibration(self) -> list[Example]:
        try:
            return load_calibration(self.task.calibration_path)[0]
        except Exception:
            logger.exception("calibration file unusable: measuring r on held-out train rows")
            return []

    @staticmethod
    def _hold_out(train: list[Example]) -> tuple[list[Example], list[Example]]:
        if len(train) < 2:
            return list(train), []
        count = min(HOLDOUT_MAX_ROWS, max(1, int(HOLDOUT_FRACTION * len(train))))
        return train[:count], train[count:]

    def _with_teacher_reference(self, rows: list[Example]) -> list[Example]:
        """The rows with the bf16 teacher's own loss as reference, so that r compares like with like."""
        losses = example_losses(self.teacher, rows, self.device) if rows else []
        usable = [loss is not None and math.isfinite(loss) and loss > 0 for loss in losses]
        kept = [Example(e.input_ids, e.labels, loss) for e, loss, ok in zip(rows, losses, usable) if ok]
        filed = [(loss, e.reference_loss) for e, loss, ok in zip(rows, losses, usable) if ok and e.reference_loss]
        if filed:
            agreement = sum(a for a, _ in filed) / sum(b for _, b in filed)
            logger.info("teacher loss / file reference loss on %d rows: %.5f", len(filed), agreement)
        if not kept and rows:
            logger.warning("none of %d search rows has a supervised position and a positive teacher loss", len(rows))
        return kept

    # R1 -----------------------------------------------------------------------------------------------------------

    def r1(self) -> None:
        if not self.train:
            raise ValueError("no train rows for sensitivities")
        budget = R1_TIME_FRACTION * max(0.0, self.clock.remaining())
        deadline = self.clock.deadline_in(budget)
        started = time.time()
        self.stats = sensitivity.collect(
            self.model,
            self.base,
            self.train,
            self.device,
            deadline,
            max_tokens=self.batch_tokens,
            token_limit=R1_TOKEN_LIMIT,
            seed=SEED,
            grams=self.grams,
        )
        logger.info("statistics: %.1f s, %d second moments", time.time() - started, len(self.grams))

    def make_plan(self) -> None:
        started = time.time()
        try:
            factors = self._factorise()
        except Exception as error:
            logger.warning("factorising the second moments failed, plain rounding for every matrix: %s", error)
            factors = {}
            self._free_memory()
        finally:
            self.grams = {}
        factored = time.time()
        self.steps = quantize.plan(self.teacher, self.base, self.stats, factors=factors)
        try:
            self.stacks = self._build_stacks(factors)
        except Exception as error:
            logger.warning("stacking the inverse factors failed, plain rounding for every matrix: %s", error)
            self.stacks = []
            factors.clear()
            self._free_memory()
            self.steps = quantize.plan(self.teacher, self.base, self.stats)
        self.matrix_ids = {id(quantize.parameter(self.model, name)) for name in self.steps}
        self.raw_states = [self._snapshot_raw()]
        self.step_states: list[dict[str, steptrain.ServedSteps]] = []
        self.alpha0 = quantize.initial_alpha(self.teacher, self.steps)
        symbols = sum(quantize.parameter(self.teacher, n).numel() for n in self.steps)
        self.symbols = symbols
        self.fixed_bytes = self._fixed_bytes(symbols)
        logger.info(
            "plan: %d matrices (%d with error feedback in %d stacks), %d coded values, alpha0 %.4g; "
            "factorisation %.1f s, plan %.1f s",
            len(self.steps),
            sum(len(stack.names) for stack in self.stacks),
            len(self.stacks),
            symbols,
            self.alpha0,
            factored - started,
            time.time() - factored,
        )

    def _factorise(self) -> dict[str, tuple[torch.Tensor, float]]:
        """name -> (inverse factor, token weight) for the filled Grams, largest matrices first, releasing each Gram.

        A Gram of fewer than MIN_GRAM_TOKENS_PER_COLUMN x width tokens is not used: feedback would fit the sample
        and raise both loss and bytes. The time of the first factorisation of each input width is measured; a matrix
        whose factorisation would end after FACTOR_TIME_FRACTION of the remaining time stays on plain rounding, and
        the narrower ones after it are still factorised. The cache is emptied first, so that the solver's own
        allocations outside PyTorch's pool find the memory R1 left cached."""
        self._free_memory()
        weights = {name: quantize.parameter(self.teacher, name).numel() for name in self.grams}
        order = sorted(self.grams, key=lambda name: -weights[name])
        deadline = time.time() + FACTOR_TIME_FRACTION * max(0.0, self.clock.remaining())
        measured: dict[int, float] = {}
        factors: dict[str, tuple[torch.Tensor, float]] = {}
        skipped = 0
        for name in order:
            gram = self.grams.pop(name)
            width = int(gram.sum.shape[0])
            if gram.weight < MIN_GRAM_TOKENS_PER_COLUMN * width:
                logger.warning(
                    "second moment of %s: %.0f tokens for %d columns, plain rounding", name, gram.weight, width
                )
                continue
            if time.time() + _factor_guess(measured, width) > deadline:
                skipped += 1
                continue
            started = time.time()
            failure = None
            try:
                upper = gram.factor(feedback.DAMPING)
                if upper is not None:
                    factors[name] = (upper, self._token_weight(name, gram))
            except Exception as error:
                failure = str(error)
            upper = None
            if failure is not None:
                logger.warning("factorising %s failed, plain rounding for it: %s", name, failure)
                del gram
                self._free_memory()
            measured[width] = max(measured.get(width, 0.0), time.time() - started)
            gram = None
        if skipped:
            logger.warning("factorisation skipped for time: %d of %d matrices stay plain", skipped, len(order))
        return factors

    def _token_weight(self, name: str, gram: moments.Gram) -> float:
        """The Gram's token weight in the units of X: weight x sum(X) / trace(Gram), so that the factor's column
        steps compare with 1 / sqrt(X) even when the Gram saw other batches than X (a batch skipped after its
        forward pass, a Gram that stopped growing). The Gram's own weight when X is unusable."""
        x = self.stats.get(name, (None, None))[1]
        trace = float(torch.trace(gram.sum).double())
        total = float(x.sum()) if x is not None and x.numel() == gram.sum.shape[0] else math.nan
        if not (math.isfinite(total) and total > 0 and math.isfinite(trace) and trace > 0):
            return gram.weight
        return gram.weight * total / trace

    def _build_stacks(self, factors: dict[str, tuple[torch.Tensor, float]]) -> list[Stack]:
        """Stacks of the feedback matrices of each shape with one factor tensor per stack; the per-matrix factors are
        dropped from `factors`. A stack's rounding work (ROUND_COPIES float32 copies of its matrices and the stacking
        copy of its factors) stays within memory_budget of the factors' device."""
        shapes: dict[tuple[int, int], dict[str, tuple[int, int]]] = {}
        for name, steps in self.steps.items():
            if steps.feedback and name in factors:
                shape = tuple(int(d) for d in quantize.parameter(self.teacher, name).shape)
                shapes.setdefault(shape, {})[name] = shape
        if not shapes:
            factors.clear()
            return []
        budget = memory_budget(self.gram_device, self._share(GRAM_MEMORY_SHARE, DEDICATED_STACK_SHARE))
        stacks: list[Stack] = []
        for (rows, columns), members in shapes.items():
            per_matrix = ROUND_COPIES * 4 * rows * columns + moments.gram_bytes(columns)
            capacity = max(1, int(budget // per_matrix))
            for names in moments.stacks(members, set(members), capacity * moments.gram_bytes(columns)):
                stacks.append(Stack(names, torch.stack([factors.pop(name)[0] for name in names])))
        factors.clear()
        for name, steps in self.steps.items():
            if steps.feedback and not any(name in stack.names for stack in stacks):
                steps.without_feedback()
        return stacks

    def _free_memory(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _fixed_bytes(self, symbols: int) -> float:
        """Bytes that do not depend on alpha: raw tensors, header, manifest and rANS lane states."""
        raw = 0
        for name, info in self.base.tensors.items():
            if name in self.steps or (self.base.tied and name == LM_HEAD_WEIGHT and name != self.base.embedding_name):
                continue
            raw += 2 * info.numel
        header = HEADER_BYTES + HEADER_BYTES_PER_TENSOR * len(self.base.tensors)
        return raw + header + MANIFEST_BYTES + 4 * pick_lanes(symbols, 1 << 15)

    # throughput probe -------------------------------------------------------------------------------------------

    def probe(self) -> None:
        """Measure encode and decode throughput on the first matrices; sets the time kept for R4."""
        try:
            self._measure_codec()
        finally:
            self._update_r4_estimate()

    def _measure_codec(self) -> None:
        picked: list[container.MatrixTensor] = []
        symbols = 0
        for name, steps in self.steps.items():
            weight = quantize.parameter(self.teacher, name).detach()
            rows = max(1, min(weight.shape[0], (PROBE_SYMBOLS - symbols) // weight.shape[1]))
            cap = None if steps.row_cap is None else steps.row_cap[:rows]
            if quantize.E8 and steps.feedback and rows >= feedback.E8_ROWS:
                # the codec is measured on E8 matrices when the feedback stacks are rounded with E8
                rows -= rows % feedback.E8_ROWS
                cap = None if steps.row_cap is None else steps.row_cap[:rows]
                coded = quantize.quantise_e8_plain(weight[:rows], steps.a[:rows], steps.b, self.alpha0, cap)
            else:
                coded = quantize.quantise(weight[:rows], steps.a[:rows], steps.b, self.alpha0, cap)
            picked.append(coded.to_matrix_tensor(name))
            symbols += coded.q.numel() + (0 if coded.halves is None else coded.halves.numel())
            if symbols >= PROBE_SYMBOLS:
                break
        root = _fresh_dir(self.task.scratch_dir / "probe")
        tiny = _fresh_dir(root / "tiny")
        container.write_payload([container.RawTensor("probe", [4], np.zeros(4, dtype=np.uint16))], tiny / "probe.bin")
        self.decoder_startup = decode_payload(tiny, root / "tiny-out", self.clock.remaining())
        artifact = _fresh_dir(root / "matrices")
        started = time.time()
        container.write_payload(picked, artifact / "probe.bin")
        self.encode_rate = symbols / max(time.time() - started, 1e-3)
        elapsed = decode_payload(artifact, root / "matrices-out", self.clock.remaining())
        # the decoder start-up is subtracted, but never more than half the run, so that a fast decode of a small probe
        # cannot turn the difference of two similar times into an absurd rate
        self.decode_rate = symbols / max(elapsed - self.decoder_startup, 0.5 * elapsed, 1e-3)
        shutil.rmtree(root, ignore_errors=True)
        logger.info(
            "probe on %d values: encode %.3g/s, decode %.3g/s, decoder start %.2f s",
            symbols,
            self.encode_rate,
            self.decode_rate,
            self.decoder_startup,
        )

    def _update_r4_estimate(self) -> None:
        chunks = max(1, math.ceil(self.symbols / self.chunk_symbols))
        workers = _speedup(container.parallel_workers(chunks))
        encode = self.symbols / (self.encode_rate * workers)
        decode = self.decoder_startup + self.symbols / (self.decode_rate * workers)
        disk = 2.0 * self.base.bf16_bytes / self.disk_rate
        self.r4_seconds = R4_SAFETY * (encode + decode + disk + 2.0 * self.eval_seconds) + R4_FIXED_SECONDS

    # evaluation and search ----------------------------------------------------------------------------------------

    def _apply_alpha(self, alpha: float, keep: bool = False) -> tuple[float, dict[str, quantize.Quantised]]:
        """Quantise every matrix of the teacher at alpha and put the reconstruction into the student.

        A matrix whose estimated coded size is at least RAW_FRACTION of its bf16 size goes into the student at its
        original values and is left out of the result, so it is stored raw. Returns the estimated artifact bytes
        and, when keep is set, the quantised matrices moved to the CPU."""
        estimated = self.fixed_bytes
        kept: dict[str, quantize.Quantised] = {}
        raw = []
        shares: dict[str, float] = {}
        for name, coded, value in self._quantised(alpha):
            # the names are released before the next matrix is rounded, so a stack's values die with its last matrix
            try:
                coded_bytes = quantize.matrix_bytes(coded.q, halves=coded.halves)
                raw_bytes = 2 * coded.q.numel()
                if coded_bytes >= RAW_FRACTION * raw_bytes:
                    quantize.apply(self.model, {name: quantize.parameter(self.teacher, name).detach()})
                    estimated += raw_bytes
                    raw.append(name)
                    shares["raw"] = shares.get("raw", 0.0) + raw_bytes
                    continue
                quantize.apply(self.model, {name: value})
                estimated += coded_bytes
                shares[_byte_class(name)] = shares.get(_byte_class(name), 0.0) + coded_bytes
                if keep:
                    coded.q, coded.row_scale = coded.q.cpu(), coded.row_scale.cpu()
                    coded.column_scale = coded.column_scale.cpu()
                    if coded.halves is not None:
                        coded.halves = coded.halves.cpu()
                    kept[name] = coded
            finally:
                del coded, value
        if raw:
            logger.info("alpha=%.5g: %d matrices not worth coding stay raw (%s)", alpha, len(raw), ", ".join(raw[:4]))
        if keep and estimated > 0:
            # where the bytes go (estimated, as the search counts them): which tensors would repay their own precision
            shares["fixed"] = float(self.fixed_bytes)
            logger.info(
                "byte share at alpha=%.5g: %s",
                alpha,
                ", ".join(f"{k} {v / 1e6:.1f} MB ({100 * v / estimated:.1f} %)" for k, v in sorted(shares.items())),
            )
        return estimated, kept

    def _quantised(self, alpha: float):
        """Yield (name, Quantised, value) for every matrix at alpha: the stacks with error feedback, then the rest
        with plain rounding; value is the decoder's weight (float32 or bf16) on the rounding device."""
        for stack in list(self.stacks):
            rounded = self._round_stack(stack, alpha) or []
            while rounded:
                yield rounded.pop(0)
        stacked = {name for stack in self.stacks for name in stack.names}
        for name, steps in self.steps.items():
            if name not in stacked:
                weight = quantize.parameter(self.teacher, name).detach()
                coded = quantize.quantise(weight, steps.a, steps.b, alpha, steps.row_cap)
                yield name, coded, quantize.reconstruct(coded.q, coded.row_scale, coded.column_scale)

    def _round_stack(self, stack: Stack, alpha: float) -> list[tuple[str, quantize.Quantised, torch.Tensor]] | None:
        """Feedback rounding of one stack on its factors' device. When that fails (out of memory for instance) the
        stack is dropped for the rest of the run, its matrices go back to plain rounding with their 1 / sqrt(X)
        column steps and the rounding epoch advances, so best() ignores the points measured before; returns None
        then."""
        steps = [self.steps[name] for name in stack.names]
        failure = None
        try:
            coded, values = self._stack_rounding(stack, steps, alpha)
        except Exception as error:
            failure = str(error)
        if failure is not None:
            # after the handler, so that the exception's traceback no longer holds the stack's tensors
            logger.warning(
                "feedback rounding of %d matrices failed, plain rounding from now on: %s", len(steps), failure
            )
            for step in steps:
                step.without_feedback()
            self.stacks.remove(stack)
            self.epoch += 1
            self._free_memory()
            return None
        return [(name, coded[index], values[index]) for index, name in enumerate(stack.names)]

    def _stack_rounding(
        self, stack: Stack, steps: list[quantize.Steps], alpha: float
    ) -> tuple[list[quantize.Quantised], torch.Tensor]:
        """quantize.quantise_stack of the stack's teacher weights on its factors' device; the stacked copy is held by
        quantise_stack alone, which releases it once rounded."""
        device = stack.upper.device
        return quantize.quantise_stack(
            torch.stack(
                [quantize.parameter(self.teacher, name).detach().to(device, torch.float32) for name in stack.names]
            ),
            steps,
            alpha,
            stack.upper,
        )

    def evaluate(self, alpha: float, stage: str, raw_state: int) -> Point:
        """Quantise at alpha on the current raw tensors, measure r and record the point; its `target` is the aim of
        the search at that moment (see _aim), computed with this point included."""
        started = time.time()
        estimated, _ = self._apply_alpha(alpha)
        self.round_seconds = time.time() - started
        r, sigma = measure(self.model, self.search_rows, self.device)
        elapsed = time.time() - started
        task_target = self.task.target
        size = effective_size(estimated, r, task_target)
        score = point_score(estimated, r, sigma, task_target)
        point = Point(stage, alpha, r, sigma, math.nan, estimated, size, raw_state, self.epoch, score)
        self.points.append(point)
        self._rescore(raw_state)
        if task_target.curvature:
            point.target = self._aim(self._search_points(raw_state))
        else:
            point.target = landing_target(task_target, sigma)
        if elapsed > self.eval_seconds:
            # the R4 reserve holds two evaluations at R4_SAFETY (_update_r4_estimate); it grows with the evaluation time
            # here, so that a search which stops by _can_evaluate leaves R4 the time it will need
            self.r4_seconds += 2.0 * R4_SAFETY * (elapsed - self.eval_seconds)
            self.eval_seconds = elapsed
        logger.info(
            "%s eval alpha=%.5g r=%.5f%s aim=%.5f sigma=%.4f bytes=%.0f S=%.0f expected=%.0f (%.1f s, rounding %.1f s)",
            stage,
            alpha,
            r,
            f" trend={point.r_trend:.5f}" if math.isfinite(point.r_trend) else "",
            point.target,
            sigma,
            estimated,
            point.size,
            expected_size(point.score),
            elapsed,
            self.round_seconds,
        )
        return point

    def _rescore(self, raw_state: int) -> None:
        """With TREND_SELECT and a curvature: score every point of these raw tensors and this rounding epoch, except
        those that serve trained steps, at its local trend (local_trend, the trend's standard error combined with
        its sigma); a point without TREND_MIN_POINTS neighbours, or with an r that is not finite or is above the cap,
        keeps the score of its measured r. Every evaluation calls it, so a point's score follows the points measured
        after it."""
        target = self.task.target
        if not (TREND_SELECT and target.curvature):
            return
        _, cap = _limits(target)
        group = [p for p in self._search_points(raw_state) if p.steps_state is None]
        for p in group:
            trend = local_trend(group, p.alpha, cap) if math.isfinite(p.r) and p.r <= cap else None
            if trend is None:
                p.r_trend, p.trend_se = math.nan, math.nan
                p.score = point_score(p.estimated_bytes, p.r, p.sigma, target)
            else:
                p.r_trend, p.trend_se = trend
                p.score = point_score(p.estimated_bytes, p.r_trend, math.hypot(p.sigma, p.trend_se), target)

    def _scored(self, point: Point | None, r: float, sigma: float) -> tuple[float, float]:
        """The (r, sigma) a measurement of `point`'s rounding is scored at: the point's local trend moved by the
        difference between this measurement and the point's own (R4 measures the decoded artifact again) with the
        trend's standard error combined into sigma, when the point has a trend; else the measurement itself."""
        if point is None or not math.isfinite(point.r_trend) or not math.isfinite(point.r):
            return r, sigma
        return point.r_trend + (r - point.r), math.hypot(sigma, point.trend_se)

    def _can_evaluate(self, deadline: float, reserve: float | None = None) -> bool:
        """One more evaluation (x EVAL_SLACK) fits before `deadline` and leaves `reserve` (the R4 reserve when None)
        before the exit time."""
        need = EVAL_SLACK * self.eval_seconds
        reserve = self.r4_seconds if reserve is None else reserve
        return time.time() + need <= deadline and self.clock.remaining() - reserve > need

    def _r4_need(self) -> float:
        """Seconds R4's own work takes at the current estimates: encoding, decoding, the disk and one evaluation (R4
        rounds and measures once), without R4_SAFETY. The R4 reserve is that with a second evaluation, all of it x
        R4_SAFETY, plus R4_FIXED_SECONDS (_update_r4_estimate; evaluate keeps it so), so this is reserve / R4_SAFETY
        minus one evaluation."""
        return self.r4_seconds / R4_SAFETY - self.eval_seconds

    def _admissible(self) -> bool:
        """Whether any point of this rounding epoch is admissible (best() exists), on whichever raw tensors."""
        return self.best() is not None

    def _go_on(self, evaluations: int, max_evals: int, deadline: float, stage: str, past: list) -> bool:
        """Whether a search makes one more evaluation: within its count and window as before; past them while no point
        of this epoch is admissible (the run has nothing to encode but the lossless copy) and one more evaluation plus
        R4's own work (_r4_need, not the whole reserve) fit before the exit time. Logs why it stops, and one line when
        it first goes past its window or count (`past` holds that flag for one search)."""
        if evaluations < max_evals and self._can_evaluate(deadline):
            return True
        admissible = self._admissible()
        if admissible or not self._can_evaluate(self.clock.exit_time, self._r4_need()):
            if evaluations < max_evals or not admissible:
                logger.info("%s search stops: no time for another evaluation", stage)
            return False
        if not past:
            past.append(True)
            logger.info(
                "%s search goes on past its window or its %d evaluations: no admissible point yet, %.0f s left",
                stage,
                max_evals,
                self.clock.remaining(),
            )
        return True

    def _search_points(self, raw_state: int) -> list[Point]:
        """The points measured on the raw tensors of `raw_state` in the current rounding epoch."""
        return [p for p in self.points if p.raw_state == raw_state and p.epoch == self.epoch]

    def _aim(self, points: list[Point]) -> float:
        """r_aim = landing_target with kappa = byte_slope of the points with a finite r at or under the cap, and the
        sigma of the measured point nearest the knee (SIGMA_FALLBACK's handling when there is none)."""
        target = self.task.target
        knee, cap = _limits(target)
        usable = [p for p in points if math.isfinite(p.r) and p.r <= cap and p.estimated_bytes > 0]
        finite = [p for p in points if math.isfinite(p.r)]
        nearest = min(usable or finite, key=lambda p: abs(p.r - knee), default=None)
        sigma = nearest.sigma if nearest is not None else math.inf
        return landing_target(target, sigma, byte_slope(usable, knee))

    def search(self, start: float, step: float, max_evals: int, stage: str, deadline: float, raw_state: int) -> None:
        """Search alpha on the raw tensors of `raw_state`, at most max_evals evaluations before `deadline`.

        With a curvature, by a local model ln(r - 1) = u + p ln(alpha) aimed at r_aim (_next_alpha); once the model
        proposes an alpha within SEARCH_TOLERANCE of a measured one, the rest of the evaluations go to nearby draws
        around the best point (_draw). `start` is evaluated first unless it was already measured (within
        DRAW_SEPARATION) on these raw tensors in this epoch. On a cliff task: _bracket_search.

        While no point of this epoch is admissible, neither max_evals nor `deadline` stops the search, only the exit
        time (one more evaluation and R4's own work must fit before it, _go_on). While no point of these raw tensors
        and this epoch is admissible, every move goes down by at least RESCUE_STEP (_next_alpha), and there are no
        nearby draws (an epoch that advances during the draws leaves only inadmissible points to draw around)."""
        if not self.task.target.curvature:
            self._bracket_search(start, step, max_evals, stage, deadline, raw_state)
            return
        alpha = None if self._measured_near(start, raw_state, DRAW_SEPARATION) else start
        drawing = False
        evaluations, past = 0, []
        while evaluations < max_evals or not self._admissible():
            if alpha is None:
                points = self._search_points(raw_state)
                drawing = drawing and any(p.feasible for p in points)
                if not drawing:
                    alpha = self._next_alpha(points, start, step)
                    if alpha is not None and self._measured_near(alpha, raw_state, SEARCH_TOLERANCE):
                        logger.info("%s search: the trend has converged near alpha=%.5g, nearby draws", stage, alpha)
                        alpha, drawing = None, True
                    elif alpha is None:
                        logger.info("%s search stops: the next alpha leaves the search range", stage)
                        return
                if drawing:
                    alpha = self._draw(points, start)
                    if alpha is None:
                        logger.info("%s search stops: no nearby draw left", stage)
                        return
            if not self._go_on(evaluations, max_evals, deadline, stage, past):
                return
            self.evaluate(alpha, stage, raw_state)
            evaluations += 1
            alpha = None

    def _measured_near(self, alpha: float, raw_state: int, tolerance: float) -> bool:
        """Whether a point of these raw tensors and this epoch has an alpha within `tolerance` (relative) of alpha."""
        return any(abs(alpha / p.alpha - 1.0) <= tolerance for p in self._search_points(raw_state))

    def _next_alpha(self, points: list[Point], start: float, step: float) -> float | None:
        """The alpha the local model ln(r - 1) = u + p ln(alpha) puts at r_aim, None when it leaves SEARCH_RANGE.

        The reference is the measured point nearest r_aim among those with a finite r at or under the cap; p is
        trend_exponent. A move goes at most a factor `step` beyond the measured alphas in its direction, and never
        to or above the smallest alpha whose r was not finite or above the cap (it then lands halfway on a log scale
        between that alpha and the largest usable one below it). Without a usable point every r was far too coarse:
        the move is a full step down from the smallest measured alpha. Without an admissible point the move goes at
        least a factor RESCUE_STEP under the smallest measured alpha, so that it cannot stall (a model that has
        converged next to an inadmissible point) or go back up."""
        _, cap = _limits(self.task.target)
        measured = [p.alpha for p in points]
        usable = [p for p in points if math.isfinite(p.r) and p.r <= cap]
        bad = [p.alpha for p in points if not (math.isfinite(p.r) and p.r <= cap)]
        if not usable:
            alpha = min(measured) / step
        else:
            aim = self._aim(points)
            reference = min(usable, key=lambda p: abs(p.r - aim))
            exponent = trend_exponent(usable, aim)
            alpha = reference.alpha * math.exp((_log_excess(aim) - _log_excess(reference.r)) / exponent)
            alpha = min(max(alpha, min(measured) / step), max(measured) * step)
            if bad and alpha >= min(bad):
                lower = [p.alpha for p in usable if p.alpha < min(bad)]
                alpha = math.sqrt(max(lower) * min(bad)) if lower else min(bad) / step
        if not any(p.feasible for p in points):
            alpha = min(alpha, min(measured) / RESCUE_STEP)
        if not start / SEARCH_RANGE <= alpha <= start * SEARCH_RANGE:
            return None
        return alpha

    def _draw(self, points: list[Point], start: float) -> float | None:
        """The next nearby draw: alpha_best x (1 + d) for d = +3 %, -3 %, +6 %, -6 %, ... up to DRAW_COUNT steps,
        the first one not within DRAW_SEPARATION of a measured alpha, inside SEARCH_RANGE and under the smallest alpha
        whose r was not finite or above the cap. alpha_best is the admissible point of smallest score (fewer bytes on
        a tie), else the point nearest r_aim. Every draw is a different rounding with its own true r."""
        _, cap = _limits(self.task.target)
        admissible = [p for p in points if p.feasible]
        if admissible:
            centre = min(admissible, key=lambda p: (p.score, p.estimated_bytes)).alpha
        else:
            aim = self._aim(points)
            centre = min(points, key=lambda p: abs(p.r - aim) if math.isfinite(p.r) else math.inf).alpha
        bad = [p.alpha for p in points if not (math.isfinite(p.r) and p.r <= cap)]
        ceiling = min(bad, default=math.inf)
        for index in range(1, DRAW_COUNT + 1):
            for sign in (1.0, -1.0):
                alpha = centre * (1.0 + sign * index * DRAW_STEP)
                if not (start / SEARCH_RANGE <= alpha <= start * SEARCH_RANGE and alpha < ceiling):
                    continue
                if any(abs(alpha / p.alpha - 1.0) <= DRAW_SEPARATION for p in points):
                    continue
                return alpha
        return None

    def _bracket_search(
        self, start: float, step: float, max_evals: int, stage: str, deadline: float, raw_state: int
    ) -> None:
        """Cliff tasks: bracket on a log scale by factors of `step`, then bisect, for the largest feasible alpha. While
        no point of this epoch is feasible the bracketing goes on down by full steps past max_evals and `deadline` (as
        in search)."""
        low = high = None
        alpha = start
        evaluations, past = 0, []
        while evaluations < max_evals or not self._admissible():
            if not self._go_on(evaluations, max_evals, deadline, stage, past):
                return
            point = self.evaluate(alpha, stage, raw_state)
            evaluations += 1
            if point.feasible:
                low = alpha if low is None else max(low, alpha)
            else:
                high = alpha if high is None else min(high, alpha)
            if low is None:
                alpha /= step
            elif high is None:
                alpha *= step
            elif high <= low * (1.0 + SEARCH_TOLERANCE):
                return
            else:
                alpha = math.sqrt(low * high)
            if not start / SEARCH_RANGE <= alpha <= start * SEARCH_RANGE:
                return

    def best(self) -> Point | None:
        """The admissible point of smallest score among those measured in the current rounding epoch."""
        return self._smallest(self.epoch)

    def _stale_best(self) -> Point | None:
        """The admissible point of smallest score among those of earlier rounding epochs."""
        return self._smallest(None)

    def _smallest(self, epoch: int | None) -> Point | None:
        """Admissible point of smallest score of `epoch`, or of every earlier epoch when epoch is None."""
        feasible = [
            p
            for p in self.points
            if p.feasible
            and math.isfinite(p.size)
            and (p.epoch == epoch if epoch is not None else p.epoch < self.epoch)
        ]
        if epoch is None:
            # among stale points of equal score the one with the latest raw tensors (R3's) and then the lower r wins,
            # so that a search after a fallback starts from what R3 trained
            return min(feasible, key=lambda p: (p.score, -p.raw_state, p.r)) if feasible else None
        # on equal scores fewer bytes win; on equal bytes too the first point stays, so R4 does not re-encode it
        return min(feasible, key=lambda p: (p.score, p.estimated_bytes)) if feasible else None

    # R2 / R3 ------------------------------------------------------------------------------------------------------

    def r2(self, start: float | None = None, raw_state: int = 0) -> None:
        """Search alpha from `start` (R2_FIRST_FACTOR x alpha0 when None, a fresh run) on the raw tensors of `raw_state`
        (0: the original ones).

        The raw tensors are put back first: every point records the raw state it was measured on and R4 encodes that
        state, so a search that follows R3 must not measure on whatever R3 left in the model."""
        window = R2_TIME_FRACTION * max(0.0, self.clock.remaining() - self.r4_seconds)
        alpha = R2_FIRST_FACTOR * self.alpha0 if start is None else start
        self._restore_raw(raw_state)
        self.search(alpha, R2_STEP, R2_MAX_EVALS, "R2", time.time() + window, raw_state=raw_state)
        self._update_r4_estimate()
        best = self.best()
        logger.info("R2 best: %s", best)

    def r3(self) -> None:
        best = self.best()
        if best is None:
            logger.info("R3 skipped: no feasible point to refine")
            return
        reserve = self.r4_seconds + R3_MAX_EVALS * EVAL_SLACK * self.eval_seconds
        window = R3_TIME_FRACTION * (self.clock.remaining() - reserve)
        if window < R3_MIN_SECONDS or not self.train:
            logger.info("R3 skipped: %.0f s available, %d train rows", window, len(self.train))
            return
        self._restore_raw(best.raw_state)
        if STEP_TRAIN:
            self._r3_steps(best, time.time() + window)
            return
        self._apply_alpha(best.alpha)
        if self.epoch != best.epoch:
            logger.warning("R3 stopped: a stack fell back to plain rounding, R2 searches again before R4")
            return
        steps = self._train_raw(time.time() + window)
        self.raw_states.append(self._snapshot_raw())
        logger.info("R3 trained raw tensors for %d steps", steps)
        state = len(self.raw_states) - 1
        self.search(best.alpha, R3_STEP, R3_MAX_EVALS, "R3", self.clock.exit_time, raw_state=state)
        logger.info("R3 best: %s", self.best())

    def _r3_steps(self, best: Point, deadline: float) -> None:
        """R3 with STEP_TRAIN: at the best point's alpha and raw tensors, train the row and column steps of the coded
        matrices (the codes fixed) by distillation until the deadline, then measure the model as trained and record
        it as one more point with the trained steps (steps_state); R4 serves those steps when that point is encoded.
        """
        alpha = best.alpha
        if STEP_TRAIN_COARSE:
            searched = [p for p in self._search_points(best.raw_state) if math.isfinite(p.r)]
            alpha = coarse_step_alpha(searched, best, self._aim(searched)) if searched else best.alpha
            logger.info(
                "R3 step training at alpha=%.5g (best point's %.5g, aiming %.4f above its aim)",
                alpha,
                best.alpha,
                STEP_GAIN,
            )
        estimated, kept = self._apply_alpha(alpha, keep=True)
        if self.epoch != best.epoch:
            logger.warning("R3 stopped: a stack fell back to plain rounding, R2 searches again before R4")
            return
        trainer = steptrain.StepTrainer.from_quantised(self.model, kept)
        if not trainer.names():
            logger.info("R3 step training: no matrix to train")
            return
        steps = self._train_steps(trainer, deadline)
        if steps == 0:
            logger.info("R3 step training: no step fitted before the deadline")
            quantize.apply(self.model, {})
            self._apply_alpha(best.alpha)
            return
        served = trainer.served()
        for name, st in served.items():
            rows, columns = kept[name].q.shape
            estimated += (8 + 2 * (rows + columns)) - (quantize.PALETTE_BYTES + rows + columns)
        self.step_states.append(served)
        started = time.time()
        r, sigma = measure(self.model, self.search_rows, self.device)
        task_target = self.task.target
        score = point_score(estimated, r, sigma, task_target)
        size = effective_size(estimated, r, task_target)
        point = Point("R3", alpha, r, sigma, math.nan, estimated, size, best.raw_state, self.epoch, score)
        point.steps_state = len(self.step_states) - 1
        self.points.append(point)
        point.target = (
            self._aim(self._search_points(best.raw_state))
            if task_target.curvature
            else landing_target(task_target, sigma)
        )
        logger.info(
            "R3 trained the steps of %d matrices for %d steps: r=%.5f (from %.5f) bytes=%.0f S=%.0f (%.1f s)",
            len(served),
            steps,
            r,
            best.r,
            estimated,
            size,
            time.time() - started,
        )
        logger.info("R3 best: %s", self.best())

    def _train_steps(self, trainer: steptrain.StepTrainer, deadline: float) -> int:
        """Distil the trainer's steps towards the teacher (AdamW on its float32 masters) until the deadline; every
        parameter of the model is frozen meanwhile. A batch that fails (out of memory, a non-finite loss or reduction)
        is skipped."""
        flags = {p: p.requires_grad for p in self.model.parameters()}
        optimiser = torch.optim.AdamW(trainer.parameters(), lr=STEP_LEARNING_RATE, weight_decay=0.0)
        steps, slowest = 0, 0.0
        max_tokens = self.batch_tokens
        try:
            for p in flags:
                p.requires_grad_(False)
            trainer.attach()
            for epoch in range(R3_MAX_EPOCHS):
                for indices in batch_indices(self.train, max_tokens, shuffle=True, seed=SEED + epoch):
                    if time.time() + slowest > deadline:
                        return steps
                    started = time.time()
                    input_ids, labels, mask = collate(self.train, indices, self.device)
                    failure = None
                    try:
                        self._distil_backward(input_ids, labels, mask)
                    except (torch.cuda.OutOfMemoryError, FloatingPointError) as error:
                        failure = str(error)
                    del input_ids, labels, mask
                    if failure is not None or not trainer.collect():
                        logger.warning("R3 step-training batch skipped: %s", failure or "reduction not finite")
                        trainer.discard()
                        optimiser.zero_grad(set_to_none=True)
                        self._free_memory()
                        continue
                    optimiser.step()
                    optimiser.zero_grad(set_to_none=True)
                    trainer.refresh()
                    steps += 1
                    slowest = max(slowest, time.time() - started)
        finally:
            trainer.detach()
            for p, flag in flags.items():
                p.requires_grad_(flag)
                p.grad = None
        return steps

    def _serve_steps(self, point: Point, quantised: dict[str, quantize.Quantised]) -> None:
        """Put the point's trained steps (step_states) into the records and the model: same codes, served scales."""
        for name, st in self.step_states[point.steps_state].items():
            record = quantised.get(name)
            if record is None:
                continue
            device = record.q.device
            record.row_scale = torch.from_numpy(st.row.astype(np.float32)).to(device)
            record.column_scale = torch.from_numpy(st.column.astype(np.float32)).to(device)
            record.served = container.ServedScales(
                st.row_exponent, st.row_mantissas, st.column_exponent, st.column_mantissas
            )
            value = quantize.reconstruct(record.q, record.row_scale, record.column_scale, record.halves)
            quantize.apply(self.model, {name: value.to(device)})

    # R5 -----------------------------------------------------------------------------------------------------------

    def r5(self) -> None:
        """Use the time left after R4: while the clock allows one more evaluation and an encode (_can_evaluate), go on
        searching around the best point on its raw tensors, then encode once (_encode_best) when the search found a
        better point or the rounding epoch changed. R4 publishes only a score that beats the published one. Cliff
        tasks keep their earlier behaviour and skip R5."""
        best = self.best()
        if best is None:
            logger.info("R5 skipped: no admissible point")
            return
        if not self._can_evaluate(self.clock.exit_time):
            logger.info("R5 skipped: %.0f s left, no time for an evaluation and an encode", self.clock.remaining())
            return
        if not self.task.target.curvature:
            logger.info("R5 skipped: the task has no curvature")
            return
        epoch = self.epoch
        try:
            self._restore_raw(best.raw_state)
            self.search(best.alpha, R3_STEP, R5_MAX_EVALS, "R5", self.clock.exit_time, raw_state=best.raw_state)
        finally:
            if self.epoch != epoch or self.best() is not best:
                logger.info("R5 best: %s", self.best())
                self._encode_best()

    def _raw_parameters(self) -> list[tuple[str, torch.nn.Parameter]]:
        return [
            (name, p)
            for name, p in self.model.named_parameters()
            if id(p) not in self.matrix_ids and p.is_floating_point()
        ]

    def _snapshot_raw(self) -> dict[str, torch.Tensor]:
        return {name: p.detach().to("cpu", copy=True) for name, p in self._raw_parameters()}

    def _restore_raw(self, index: int) -> None:
        quantize.apply(self.model, self.raw_states[index])

    def _train_raw(self, deadline: float) -> int:
        """Distil the raw parameters towards the teacher (float32 master copies, AdamW) until the deadline. A batch of
        several rows that runs out of memory makes the batches smaller (sensitivity.smaller_batch) and the rest of the
        epoch, that batch included, is grouped again."""
        params = [p for _, p in self._raw_parameters()]
        if not params:
            return 0
        flags = {p: p.requires_grad for p in self.model.parameters()}
        masters = [p.detach().float().clone().requires_grad_(True) for p in params]
        optimiser = torch.optim.AdamW(masters, lr=R3_LEARNING_RATE, weight_decay=0.0)
        steps, slowest = 0, 0.0
        try:
            for p in flags:
                p.requires_grad_(False)
            for p in params:
                p.requires_grad_(True)
            max_tokens = self._probe_batch(params, deadline)
            for epoch in range(R3_MAX_EPOCHS):
                todo = batch_indices(self.train, max_tokens, shuffle=True, seed=SEED + epoch)
                while todo:
                    if time.time() + slowest > deadline:
                        return steps
                    indices = todo.pop(0)
                    started = time.time()
                    input_ids, labels, mask = collate(self.train, indices, self.device)
                    padded = input_ids.numel()
                    outcome = self._train_step(params, masters, optimiser, input_ids, labels, mask)
                    del input_ids, labels, mask
                    smaller = sensitivity.smaller_batch(len(indices), padded, max_tokens)
                    if outcome == STEPPED:
                        steps += 1
                    elif outcome == OUT_OF_MEMORY and smaller is not None:
                        max_tokens = smaller
                        todo = regroup(self.train, [indices, *todo], max_tokens, SEED + epoch)
                        logger.warning("R3 batches now %d tokens", max_tokens)
                    slowest = max(slowest, time.time() - started)
        finally:
            for p, flag in flags.items():
                p.requires_grad_(flag)
                p.grad = None
        return steps

    def _probe_batch(self, params: list[torch.nn.Parameter], deadline: float) -> int:
        """R3's batch tokens: self.batch_tokens, or, on CUDA and not on a relaunch with throughput.BATCH_PROBE on,
        the size of most padded tokens per second among it and 2x, 4x, 8x of it (throughput.climb) whose peak stays
        under the headroom less the optimiser state still to come (R3_STATE_BYTES per trained parameter), whose step
        takes at most 1 / R3_PROBE_MIN_STEPS of the window, within throughput.TIME_SHARE of the window (the start's
        own trial included)."""
        start_tokens = self.batch_tokens
        devices = throughput.cuda_devices([self.device])
        if not devices or self.attempt > 0 or not throughput.BATCH_PROBE or not self.train:
            return start_tokens
        began = time.time()
        window = max(0.0, deadline - began)
        start = self._probe_trial(start_tokens, params, devices)
        if start.seconds is None:
            return start_tokens
        reserve = R3_STATE_BYTES * sum(p.numel() for p in params)
        choice = throughput.climb(
            lambda size, mode: self._probe_trial(size, params, devices),
            start,
            limits={str(device): throughput.limit(device, reserve) for device in devices},
            cap=throughput.cap_for(start_tokens, self.train),
            budget=throughput.TIME_SHARE * window - (time.time() - began),
            max_step_seconds=window / R3_PROBE_MIN_STEPS,
            upward=True,
            without_checkpointing=False,
        )
        self._free_memory()
        logger.info(
            "R3 batch probe: %d batch tokens, step %.3f s (%s)",
            choice.tokens,
            choice.seconds,
            ", ".join(
                f"{t.tokens}: {t.seconds:.3f} s" if t.seconds is not None else f"{t.tokens}: failed"
                for t in choice.trials
            ),
        )
        return choice.tokens

    def _probe_trial(self, tokens: int, params: list[torch.nn.Parameter], devices: list) -> throughput.Trial:
        """Two timed distillation steps (forward and backward, no optimiser step) on a typical batch of `tokens`;
        never raises (throughput.climb's contract): any failure, out of memory (throughput.is_out_of_memory, which
        also counts cuBLAS failing to allocate its workspace), a non-finite loss or another error, makes a failed
        trial, whose memory is released after the handler. A failure that is not a larger size's own also fails the
        starting trial, so training then meets it as it did without the probe. The parameters' gradients are None on
        return."""
        batch = collate(self.train, throughput.typical_batch(self.train, tokens), self.device)
        padded = batch[0].numel()
        throughput.reset_peaks(devices)
        seconds, failed, out_of_memory = None, False, False
        try:
            for _ in range(2):
                self._sync()
                started = time.time()
                self._distil_backward(*batch)
                self._sync()
                seconds = time.time() - started
                for p in params:
                    p.grad = None
        except Exception as error:
            failed, out_of_memory = True, throughput.is_out_of_memory(error)
            if not out_of_memory and not isinstance(error, FloatingPointError):
                logger.warning("R3 batch probe: the step of %d tokens failed: %s", tokens, error)
        finally:
            for p in params:
                p.grad = None
        del batch
        if failed:
            # after the handler, so that the exception's traceback no longer holds the step's tensors
            self._free_memory()
            return throughput.Trial(tokens, False, None, padded, {}, out_of_memory)
        return throughput.Trial(tokens, False, seconds, padded, throughput.peaks(devices))

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _train_step(self, params, masters, optimiser, input_ids, labels, mask) -> str:
        """One distillation step; STEPPED, or OUT_OF_MEMORY / NOT_FINITE when the batch was skipped."""
        failure = None
        try:
            self._distil_backward(input_ids, labels, mask)
        except (torch.cuda.OutOfMemoryError, FloatingPointError) as error:
            failure = OUT_OF_MEMORY if isinstance(error, torch.cuda.OutOfMemoryError) else NOT_FINITE
            logger.warning("R3 batch of %d rows skipped: %s", input_ids.shape[0], error)
        if failure is not None:
            # after the handler, so that the exception's traceback no longer holds the batch's tensors
            for p in params:
                p.grad = None
            self._free_memory()
            return failure
        for p, master in zip(params, masters):
            master.grad = p.grad.float() if p.grad is not None else torch.zeros_like(master)
            p.grad = None
        optimiser.step()
        optimiser.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, master in zip(params, masters):
                p.copy_(master)
        return STEPPED

    def _distil_backward(self, input_ids, labels, mask) -> None:
        """Forward passes of teacher and student and the backward pass of the distillation loss; the logits and the
        graph live in this frame only. With scoring.SUPERVISED_HEAD on and a proven model class
        (scoring.output_head), logits at the supervised positions only; otherwise the full logits."""
        s_head, t_head = output_head(self.model), output_head(self.teacher)
        if s_head is not None and t_head is not None:
            plain = contextlib.nullcontext
            loss = supervised_distillation_loss(s_head, t_head, input_ids, labels, mask, R3_CE_WEIGHT, plain, plain)
        else:
            with torch.no_grad():
                teacher_logits = self.teacher(input_ids=input_ids, attention_mask=mask, use_cache=False).logits
            student_logits = self.model(input_ids=input_ids, attention_mask=mask, use_cache=False).logits
            loss = distillation_loss(student_logits, teacher_logits, labels, mask, R3_CE_WEIGHT)
            del teacher_logits, student_logits
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("distillation loss is not finite")
        loss.backward()

    # R4 -----------------------------------------------------------------------------------------------------------

    def r4(self, point: Point) -> None:
        """Encode the point, decode it with the real decoder, verify, measure r and publish when the score R4 uses
        (_publication_score) improves on the published one. A point of an earlier rounding epoch, or one whose
        rounding changes epoch here, is not encoded."""
        if self.clock.remaining() < self._r4_need():
            logger.warning("R4 skipped: %.0f s left, about %.0f s needed", self.clock.remaining(), self._r4_need())
            return
        if point.epoch != self.epoch:
            logger.warning("R4 skipped: the point was measured under an earlier rounding")
            return
        started = time.time()
        self._restore_raw(point.raw_state)
        _, quantised = self._apply_alpha(point.alpha, keep=True)
        if self.epoch != point.epoch:
            logger.warning("R4 stopped before encoding: a stack fell back to plain rounding, the point is stale")
            return
        if point.steps_state is not None:
            self._serve_steps(point, quantised)
        tensors = quantize.build_tensors(self.base, self.model, quantised)
        name, stage = self._next_generation()
        payload = stage / name
        report = container.write_payload(
            tensors, payload, chunk_symbols=self.chunk_symbols, timeout=max(1.0, self.clock.remaining())
        )
        encoded = time.time()
        decoded_dir = self.task.scratch_dir / f"decoded-{self.generation:04d}"
        try:
            decode_seconds = decode_payload(stage, decoded_dir, min(self.clock.remaining(), DECODE_TIMEOUT_SECONDS))
            self._check_decode_time(decode_seconds)
            problem = selfcheck.check_decoded_output(decoded_dir, self.shapes)
            if problem is not None:
                raise RuntimeError(f"decoded output fails the validator check: {problem}")
            self._verify_and_load(decoded_dir, tensors)
        finally:
            shutil.rmtree(decoded_dir, ignore_errors=True)
        measured, measured_sigma = measure(self.model, self.search_rows, self.device)
        r, sigma = self._scored(point, measured, measured_sigma)
        size_bytes = payload.stat().st_size + MANIFEST_BYTES
        size = effective_size(size_bytes, r, self.task.target)
        score = self._publication_score(size_bytes, r, sigma)
        logger.info(
            "R4 %s: %d bytes (estimated %.0f), r=%.5f (search %.5f%s), S=%.0f; encode %.1f s, decode+verify %.1f s",
            name,
            report.total_bytes,
            point.estimated_bytes,
            measured,
            point.r,
            f", scored at the trend {r:.5f}" if r != measured else "",
            size,
            encoded - started,
            time.time() - encoded,
        )
        published = self._published_score_now()
        if not score < published:
            logger.info(
                "R4 %s not published: expected size %.0f does not beat the published %.0f",
                name,
                expected_size(score),
                expected_size(published),
            )
            return
        self._save_state(pending=self._entry(name, "R4", size_bytes, measured, measured_sigma, point, r, sigma))
        total = self._publish(name, payload)
        self.published_size = effective_size(total, r, self.task.target)
        self.published_score = self._publication_score(total, r, sigma)
        self.published_point = point
        self.published_entry = self._entry(name, "R4", total, measured, measured_sigma, point, r, sigma)
        self._save_state()
        self._record(name, total, measured, point, "R4")
        logger.info(
            "R4 published %s: %d bytes, final r=%.6f%s",
            name,
            total,
            measured,
            f" (scored at the trend {r:.6f}, sigma {sigma:.4f})" if r != measured else "",
        )

    def _publication_score(self, total_bytes: float, r: float, sigma: float) -> float:
        """What R4 compares with the published artifact, smaller is better. With a curvature it is the selection's
        score (point_score) of the decoded artifact, so that R4 publishes the point the selection prefers; on a task
        without curvature it is ln(S), S being the bytes at or under the cap and infinite above it, as before."""
        target = self.task.target
        if target.curvature:
            return point_score(total_bytes, r, sigma, target)
        size = effective_size(total_bytes, r, target)
        return math.log(size) if size > 0 else -math.inf

    def _check_decode_time(self, seconds: float) -> None:
        """Refuse an artifact whose decode took more than DECODE_TIME_LIMIT (half the validator's sandbox limit);
        later encodings use chunks half as large, which the decoder spreads over more processes."""
        if seconds <= DECODE_TIME_LIMIT:
            return
        self.chunk_symbols = max(MIN_CHUNK_SYMBOLS, self.chunk_symbols // 2)
        self._update_r4_estimate()
        raise RuntimeError(
            f"decoding took {seconds:.0f} s, over the {DECODE_TIME_LIMIT:.0f} s limit kept for the validator's "
            f"{DECODE_TIMEOUT_SECONDS:.0f} s; next chunk size {self.chunk_symbols}"
        )

    def _verify_and_load(self, decoded_dir: Path, tensors: list) -> None:
        """Compare every decoded tensor bit for bit with the intended one, then load it into the student."""
        from safetensors import safe_open

        records = {t.name: t for t in tensors}
        checked = 0
        for shard in sorted(decoded_dir.glob("*.safetensors")):
            with safe_open(str(shard), framework="pt", device="cpu") as handle:
                for name in handle.keys():
                    decoded = handle.get_tensor(name)
                    intended = self._intended(records, name)
                    if decoded.dtype != torch.bfloat16 or not torch.equal(decoded.view(torch.int16), intended):
                        raise RuntimeError(f"decoded tensor {name} differs from the intended bits")
                    param = quantize.parameter(self.model, name)
                    if param is not None and tuple(param.shape) == tuple(decoded.shape):
                        with torch.no_grad():
                            param.copy_(decoded.to(param.device, param.dtype))
                    checked += 1
        if checked != len(records):
            raise RuntimeError(f"decoded {checked} tensors, expected {len(records)}")

    def _intended(self, records: dict, name: str) -> torch.Tensor:
        """The bf16 bits (as int16, CPU) the decoder must produce for one tensor."""
        record = records[name]
        while isinstance(record, container.AliasTensor):
            record = records[record.of]
        if isinstance(record, container.RawTensor):
            return _bits_tensor(record.bits).reshape(self.shapes[name])
        q = torch.from_numpy(np.ascontiguousarray(record.q)).to(self.device)
        row = torch.from_numpy(record.row_scale).to(self.device)
        column = torch.from_numpy(record.column_scale).to(self.device)
        halves = (
            None if record.halves is None else torch.from_numpy(np.ascontiguousarray(record.halves)).to(self.device)
        )
        return quantize.reconstruct(q, row, column, halves).cpu().view(torch.int16)

    # bookkeeping --------------------------------------------------------------------------------------------------

    def _record(self, name: str, total: int, r: float, point: Point | None, stage: str) -> None:
        entry = {"name": name, "stage": stage, "bytes": total, "r": r, "size": self.published_size}
        if point is not None:
            entry["point"] = asdict(point)
        self.history.append(entry)
        report = {"published": self.history, "points": [asdict(p) for p in self.points]}
        try:
            (self.task.scratch_dir / REPORT_NAME).write_text(json.dumps(report, indent=1), encoding="utf-8")
        except OSError as error:
            logger.warning("could not write the freeform report: %s", error)


def _generation_of(name: str) -> int:
    """The generation number of a payload file name, 0 for any other name."""
    match = GENERATION_PATTERN.fullmatch(name)
    return int(match.group(1)) if match else 0


def _factor_guess(measured: dict[int, float], width: int) -> float:
    """Expected seconds to factorise a second moment of `width`: the time measured at that width, else the cubic
    extrapolation from the widest measured one, else 0."""
    if width in measured:
        return measured[width]
    if not measured:
        return 0.0
    known = max(measured)
    return measured[known] * (width / known) ** 3


def run(task: Task, clock: Clock) -> None:
    """Compress task's model for the freeform track, publishing into task.output_dir."""
    logger.info("freeform pipeline: %.0f s until the exit time", clock.remaining())
    FreeformRun(task, clock).execute()


def publish_fallback(task: Task, clock: Clock) -> None:
    """The supervisor's last resort, run in a child process of its own when a worker ended abnormally, no relaunch
    follows and no valid output exists: R0, the lossless copy written from the input files without a model, under a
    generation number after every name the state file or the output holds. A valid output in place is never
    replaced."""
    run = FreeformRun(task, clock)
    run.attempt = task.attempt
    run._inherit()
    if run.inherited:
        logger.info("file fallback: a valid output is in place, nothing to do")
        return
    run.r0()
