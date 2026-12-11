"""What the validator priced for this task, read from the baseline statistics it hands to the trainer.

The validator's model-prep step times forward plus backward on the task's model and writes the reading into the
baseline statistics (the file BASELINE_STATS_PATH names): `device.train_tokens_per_sec` for a compression task (the
median over timed windows), else `throughput.tokens_per_sec`. The hours of a compression task are the sum of three
priced terms (validator/tasks/synthetics/scheduler.py quant_hours_breakdown and validator/tasks/datasets/constants.py,
read at validator commit 3f68861 on 20 Nov 2026):

  token seconds = token work / (probe tokens per second x GPUs), with the token work in probe tokens
                  = eval_passes x 768 rows x mean sequence length x 0.25 + forward_tokens x 0.25 + train_tokens x 3
  model seconds = model_seconds_per_b_params x params / 1e9 / GPUs
  host seconds  = host_seconds_per_b_params x params / 1e9 + host_fixed_seconds

times a slack, rounded up to a quarter of an hour and kept between 0.5 and 5 hours.

This module reads the speed, recomputes that price list and puts three things into the log: what was priced, how
many probe tokens one of our training tokens costs (the validator prices 3), and what share of the priced training
tokens a run used. It changes nothing in the pipelines' plans.

The recomputed hours are an indication only: the validator also clamps the measured speed to an analytic band and
takes the GPU count from its own table, and neither is copied here. When they differ from the hours on the command
line by more than a quarter of an hour, the price list above has probably changed in the validator.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

logger = logging.getLogger("peras")

EVAL_ROWS_PER_PASS = 768  # constants.py QUANT_EVAL_ROWS_PER_PASS
FORWARD_TOKEN_FACTOR = 0.25  # constants.py QUANT_FORWARD_TOKEN_FACTOR: a forward-only token in probe tokens
TRAIN_TOKEN_FACTOR = 3.0  # constants.py QUANT_TRAIN_TOKEN_FACTOR: a budgeted training token in probe tokens
MIN_TOKENS_PER_ROW = 64  # constants.py EFFECTIVE_MIN_TOKENS_PER_ROW
HOURS_MIN, HOURS_MAX = 0.5, 5.0  # constants.py QUANT_TRAINING_HOURS_MIN, MAX_TRAINING_HOURS
HOURS_TOLERANCE = 0.25  # one rounding step of the validator's hours


@dataclass(frozen=True)
class Workload:
    """core/models/quant_models.py QuantWorkload: the work a compression job is priced for."""

    eval_passes: int
    forward_tokens: int
    train_tokens: int
    train_max_epochs: float | None
    model_seconds_per_b_params: float
    host_seconds_per_b_params: float
    host_fixed_seconds: float
    hours_slack: float


# constants.py QUANT_FIXED_WORKLOAD and QUANT_FREEFORM_WORKLOAD
WORKLOADS = {
    "fixed": Workload(20, 1_048_576, 7_000_000, None, 80.0, 60.0, 600.0, 1.0),
    "freeform": Workload(32, 1_048_576, 8_000_000, 1.0, 500.0, 40.0, 760.0, 1.1),
}


@dataclass(frozen=True)
class Probe:
    """The prep device's reading and the facts of the price list that come with it; None where the file has none."""

    tokens_per_sec: float  # forward plus backward, per GPU
    source: str  # "device" (the median over timed windows) or "throughput" (three timed steps)
    mean_tokens: float | None  # dataset.seq_length_distribution.mean
    total_tokens: int | None
    num_records: int | None
    gpu_name: str | None
    gpu_vram_gb: float | None
    cpu_count: int | None
    cpu_quota: float | None
    ram_gb: float | None


@dataclass(frozen=True)
class Priced:
    track: str
    gpus: int
    train_tokens: int
    token_seconds: float
    model_seconds: float
    host_seconds: float
    hours: float


def _number(value) -> float | None:
    """A finite number, else None; a bool is not a number here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _block(stats: dict, key: str) -> dict:
    value = stats.get(key)
    return value if isinstance(value, dict) else {}


def _whole(value) -> int | None:
    number = _number(value)
    return int(number) if number is not None and number >= 0 else None


def probe_of(stats: dict | None) -> Probe | None:
    """The speed reading of the baseline statistics, or None when there is none above zero. The device block's
    reading wins over the throughput block's, as in scheduler.quant_measured_tokens_per_sec; unknown keys and
    fields of the wrong type are ignored."""
    if not isinstance(stats, dict):
        return None
    device, throughput, dataset = _block(stats, "device"), _block(stats, "throughput"), _block(stats, "dataset")
    hardened, plain = _number(device.get("train_tokens_per_sec")), _number(throughput.get("tokens_per_sec"))
    if hardened is not None and hardened > 0:
        speed, source = hardened, "device"
    elif plain is not None and plain > 0:
        speed, source = plain, "throughput"
    else:
        return None
    name = device.get("gpu_name") or throughput.get("gpu_name")
    return Probe(
        tokens_per_sec=speed,
        source=source,
        mean_tokens=_number(_block(dataset, "seq_length_distribution").get("mean")),
        total_tokens=_whole(dataset.get("total_tokens")),
        num_records=_whole(dataset.get("num_records")),
        gpu_name=str(name) if isinstance(name, str) and name else None,
        gpu_vram_gb=_number(device.get("gpu_vram_gb")),
        cpu_count=_whole(device.get("cpu_count")),
        cpu_quota=_number(device.get("cpu_quota")),
        ram_gb=_number(device.get("ram_gb")),
    )


def priced_train_tokens(workload: Workload, probe: Probe) -> int:
    """scheduler._quant_train_tokens: the workload's training tokens, lowered to the epoch cap of the train split."""
    if workload.train_max_epochs is None or not probe.total_tokens or not probe.num_records:
        return workload.train_tokens
    split = max(probe.total_tokens, probe.num_records * MIN_TOKENS_PER_ROW)
    return min(workload.train_tokens, int(workload.train_max_epochs * split))


def priced(track: str, params: float, probe: Probe | None, gpus: int) -> Priced | None:
    """The validator's price list for this task from its own reading, or None when the statistics do not carry what
    scheduler._has_usable_quant_stats asks for (a speed and a mean sequence length above zero)."""
    workload = WORKLOADS.get(track)
    if workload is None or probe is None or not probe.mean_tokens or probe.mean_tokens <= 0 or params <= 0:
        return None
    gpus = max(1, int(gpus))
    params_b = params / 1e9
    train_tokens = priced_train_tokens(workload, probe)
    evaluation = workload.eval_passes * EVAL_ROWS_PER_PASS * probe.mean_tokens * FORWARD_TOKEN_FACTOR
    forward = workload.forward_tokens * FORWARD_TOKEN_FACTOR
    token_work = evaluation + forward + train_tokens * TRAIN_TOKEN_FACTOR
    token_seconds = token_work / (probe.tokens_per_sec * gpus)
    model_seconds = workload.model_seconds_per_b_params * params_b / gpus
    host_seconds = workload.host_seconds_per_b_params * params_b + workload.host_fixed_seconds
    raw_hours = (token_seconds + model_seconds + host_seconds) * workload.hours_slack / 3600.0
    hours = min(HOURS_MAX, max(HOURS_MIN, math.ceil(raw_hours * 4) / 4))
    return Priced(track, gpus, train_tokens, token_seconds, model_seconds, host_seconds, hours)


def train_token_cost(probe: Probe | None, gpus: int, tokens: int, seconds: float) -> float | None:
    """Probe tokens that one of our training tokens costs: what the prep device would have pushed through forward
    plus backward in the time we needed for `tokens`. The validator prices TRAIN_TOKEN_FACTOR (3)."""
    if probe is None or tokens <= 0 or not math.isfinite(seconds) or seconds <= 0:
        return None
    return probe.tokens_per_sec * max(1, int(gpus)) * seconds / tokens


def safely(call):
    """Run one of the log calls below and return its value, or None when it failed. The lines are information: no
    error in them, or in gathering their arguments (hence a callable), may stop a run."""
    try:
        return call()
    except Exception:
        logger.warning("peras-budget: a line was skipped", exc_info=True)
        return None


def _text(value, form: str = "{}") -> str:
    return "none" if value is None else form.format(value)


def log_start(track: str, given_hours: float, params: float, stats: dict | None, gpus: int) -> Probe | None:
    """Log the prep device's reading and what the validator priced; returns the reading for the later lines."""
    probe = probe_of(stats)
    if probe is None:
        logger.info("peras-budget probe none (no baseline statistics with a speed above zero)")
        return None
    logger.info(
        "peras-budget probe tokens_per_sec=%.1f source=%s gpu=%s vram_gb=%s cpus=%s cpu_quota=%s ram_gb=%s "
        "mean_tokens=%s",
        probe.tokens_per_sec,
        probe.source,
        _text(probe.gpu_name),
        _text(probe.gpu_vram_gb, "{:.1f}"),
        _text(probe.cpu_count),
        _text(probe.cpu_quota, "{:.1f}"),
        _text(probe.ram_gb, "{:.1f}"),
        _text(probe.mean_tokens, "{:.1f}"),
    )
    price = priced(track, params, probe, gpus)
    if price is None:
        logger.info("peras-budget priced none (the statistics carry no mean sequence length)")
        return probe
    workload = WORKLOADS[track]
    logger.info(
        "peras-budget priced track=%s gpus=%d train_tokens=%d at %.1f probe tokens each, eval_passes=%d of %d rows, "
        "forward_tokens=%d: token_seconds=%.0f model_seconds=%.0f host_seconds=%.0f slack=%.2f -> hours=%.2f "
        "(given %.2f)",
        track,
        price.gpus,
        price.train_tokens,
        TRAIN_TOKEN_FACTOR,
        workload.eval_passes,
        EVAL_ROWS_PER_PASS,
        workload.forward_tokens,
        price.token_seconds,
        price.model_seconds,
        price.host_seconds,
        workload.hours_slack,
        price.hours,
        given_hours,
    )
    if abs(price.hours - given_hours) > HOURS_TOLERANCE:
        logger.warning(
            "peras-budget the recomputed hours %.2f are not the given %.2f: the validator's price list, its speed "
            "clamp or its GPU count differ from the copy in peras/budget.py",
            price.hours,
            given_hours,
        )
    return probe


def log_step(probe: Probe | None, gpus: int, tokens: int, seconds: float) -> float | None:
    """Log what one of our training tokens costs in probe tokens; returns that cost."""
    cost = train_token_cost(probe, gpus, tokens, seconds)
    if cost is None:
        return None
    logger.info(
        "peras-budget step tokens=%d seconds=%.2f tokens_per_sec=%.1f cost=%.2f probe tokens per training token "
        "(priced %.1f)",
        tokens,
        seconds,
        tokens / seconds,
        cost,
        TRAIN_TOKEN_FACTOR,
    )
    return cost


def log_used(track: str, params: float, probe: Probe | None, gpus: int, train_tokens: int) -> None:
    """Log the training tokens a run put through the whole model against the training tokens that were priced."""
    price = priced(track, params, probe, gpus)
    if price is None or price.train_tokens <= 0:
        return
    logger.info(
        "peras-budget used train_tokens=%d of priced=%d share=%.3f",
        train_tokens,
        price.train_tokens,
        train_tokens / price.train_tokens,
    )
