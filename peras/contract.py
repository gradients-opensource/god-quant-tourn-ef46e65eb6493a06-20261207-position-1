"""Task contract: command-line arguments, environment variables and file locations the validator's trainer provides.

The trainer starts the container with only flags (docs/miner_compression.md, trainer/runtime.py:390-414) and passes
the quantisation spec, the scoring target and the calibration file through environment variables. Everything is
parsed leniently: unknown flags are ignored and only values without which no output can be written are fatal.
"""

import argparse
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("peras")

CACHE_ROOT_ENV = "PERAS_CACHE_ROOT"
CHECKPOINTS_ROOT_ENV = "PERAS_CHECKPOINTS_ROOT"
SCRATCH_ENV = "PERAS_SCRATCH"
SPEC_ENV = "QUANT_SPEC"
TARGET_ENV = "QUANT_TARGET"
CALIBRATION_ENV = "QUANT_CALIBRATION_PATH"
BASELINE_STATS_ENV = "BASELINE_STATS_PATH"

DEFAULT_CACHE_ROOT = "/cache"
DEFAULT_CHECKPOINTS_ROOT = "/app/checkpoints"
DEFAULT_SCRATCH_ROOT = "/tmp/peras"

FIXED_TASK_TYPE = "QuantFixedTask"
FREEFORM_TASK_TYPE = "QuantFreeformTask"
TRACK_FIXED = "fixed"
TRACK_FREEFORM = "freeform"

DEFAULT_KNEE = 1.04
DEFAULT_CAP = 1.08
DEFAULT_CURVATURE = 2500.0
MIN_BITS = 2
MAX_BITS = 8


@dataclass(frozen=True)
class FixedSpec:
    """Format of a fixed-track checkpoint: unsigned codes of weight_bits per weight, one scale per group."""

    weight_bits: int
    group_size: int
    symmetric: bool


@dataclass(frozen=True)
class Target:
    """Scoring target. knee, cap and curvature are None on fixed tasks; a freeform cliff has knee == cap and 0."""

    reference_loss: float | None
    knee: float | None
    cap: float | None
    curvature: float | None


@dataclass(frozen=True)
class Task:
    """Everything the pipelines need to know about the task, resolved to absolute paths."""

    task_id: str
    task_type: str
    track: str
    model_dir: Path
    train_path: Path
    calibration_path: Path | None
    output_dir: Path
    scratch_dir: Path
    hours: float
    dataset_type: dict
    spec: FixedSpec | None
    target: Target
    baseline_stats: dict | None
    attempt: int = 0  # 0 for the first worker; n for the n-th relaunch by the supervisor (peras/__main__.py)


class ContractError(ValueError):
    """The task description is unusable; the message is a single line for stderr."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="peras", add_help=False, allow_abbrev=False)
    for flag in (
        "--task-id",
        "--model",
        "--dataset",
        "--dataset-type",
        "--task-type",
        "--file-format",
        "--expected-repo-name",
        "--hours-to-complete",
        "--quant-spec",
    ):
        parser.add_argument(flag, default=None)
    return parser


def _json_object(text: str | None, what: str) -> dict | None:
    """Parse a JSON object from text; None when text is empty, ContractError when it is not an object."""
    if text is None or not text.strip():
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ContractError(f"{what} is not valid JSON: {exc}") from None
    if not isinstance(value, dict):
        raise ContractError(f"{what} is not a JSON object")
    return value


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def parse_spec(raw: dict) -> FixedSpec:
    """Validate a quantisation spec and keep what this repository writes; reject anything it cannot write."""
    bits, group = raw.get("weight_bits"), raw.get("group_size")
    if isinstance(bits, bool) or not isinstance(bits, int) or not MIN_BITS <= bits <= MAX_BITS:
        raise ContractError(f"quant spec weight_bits {bits!r} is not an integer in {MIN_BITS}..{MAX_BITS}")
    if isinstance(group, bool) or not isinstance(group, int) or group <= 0:
        raise ContractError(f"quant spec group_size {group!r} is not a positive integer")
    symmetric = raw.get("symmetric", False)
    if not isinstance(symmetric, bool):
        raise ContractError(f"quant spec symmetric {symmetric!r} is not a boolean")
    activation = raw.get("activation", "bf16")
    if activation != "bf16":
        raise ContractError(f"quant spec activation {activation!r} is not supported, only bf16")
    if raw.get("act_order"):
        raise ContractError("quant spec act_order is not supported")
    return FixedSpec(weight_bits=bits, group_size=group, symmetric=symmetric)


def _resolve_track(task_type: str | None, has_spec: bool) -> str:
    if task_type == FIXED_TASK_TYPE:
        return TRACK_FIXED
    if task_type == FREEFORM_TASK_TYPE:
        return TRACK_FREEFORM
    track = TRACK_FIXED if has_spec else TRACK_FREEFORM
    logger.warning(
        "unknown task type %r: using the %s track because a spec is %s",
        task_type,
        track,
        "present" if has_spec else "absent",
    )
    return track


def _default_target(reference_loss: float | None) -> Target:
    return Target(reference_loss, DEFAULT_KNEE, DEFAULT_CAP, DEFAULT_CURVATURE)


def parse_target(raw: dict | None, track: str) -> Target:
    """Build the scoring target from the QUANT_TARGET object (trainer/runtime.py:412-414)."""
    raw = raw or {}
    reference_loss = _number(raw.get("reference_loss"))
    if track == TRACK_FIXED:
        return Target(reference_loss, None, None, None)
    if not raw:
        logger.warning(
            "%s is absent on a freeform task: using knee %s, cap %s, curvature %s",
            TARGET_ENV,
            DEFAULT_KNEE,
            DEFAULT_CAP,
            DEFAULT_CURVATURE,
        )
        return _default_target(None)
    cap = _number(raw.get("cap"))
    if cap is None or cap <= 0:
        logger.warning("%s has no usable cap: using %s", TARGET_ENV, DEFAULT_CAP)
        cap = DEFAULT_CAP
    curvature = _number(raw.get("penalty_curvature"))
    if curvature is None or curvature <= 0:
        return Target(reference_loss, cap, cap, 0.0)
    knee = _number(raw.get("knee"))
    bar_cap = _number(raw.get("bar_cap"))
    if knee is None and bar_cap is not None:
        knee = 1.0 + bar_cap
    if knee is None or knee <= 0:
        logger.warning("%s has no usable knee: using %s", TARGET_ENV, DEFAULT_KNEE)
        knee = DEFAULT_KNEE
    return Target(reference_loss, min(knee, cap), cap, curvature)


def _read_baseline_stats(path_text: str | None) -> dict | None:
    if not path_text:
        return None
    path = Path(path_text)
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        logger.warning("baseline stats %s unreadable: %s", path, exc)
        return None
    return value if isinstance(value, dict) else None


def _make_scratch(task_id: str) -> Path:
    base = os.environ.get(SCRATCH_ENV) or str(Path(DEFAULT_SCRATCH_ROOT) / task_id)
    try:
        path = Path(base)
        path.mkdir(parents=True, exist_ok=True)
        return path
    except OSError as exc:
        fallback = Path(tempfile.mkdtemp(prefix="peras-"))
        logger.warning("scratch %s unusable (%s): using %s", base, exc, fallback)
        return fallback


def _safe_component(value: str, what: str) -> str:
    if not value or value in (".", "..") or "/" in value or "\\" in value or "\0" in value:
        raise ContractError(f"{what} {value!r} is not a plain name")
    return value


def _require(value: str | None, flag: str) -> str:
    if value is None or not value.strip():
        raise ContractError(f"missing required argument {flag}")
    return value.strip()


def _build_task(args: argparse.Namespace) -> Task:
    task_id = _safe_component(_require(args.task_id, "--task-id"), "--task-id")
    model = _require(args.model, "--model")
    repo_name = _safe_component(_require(args.expected_repo_name, "--expected-repo-name"), "--expected-repo-name")
    hours_text = _require(args.hours_to_complete, "--hours-to-complete")
    try:
        hours = float(hours_text)
    except ValueError:
        raise ContractError(f"--hours-to-complete {hours_text!r} is not a number") from None
    if not hours > 0:
        raise ContractError(f"--hours-to-complete {hours_text!r} is not positive")

    spec_raw = _json_object(args.quant_spec, "--quant-spec") or _json_object(os.environ.get(SPEC_ENV), SPEC_ENV)
    spec = parse_spec(spec_raw) if spec_raw else None
    track = _resolve_track(args.task_type, spec is not None)
    if track == TRACK_FIXED and spec is None:
        raise ContractError(f"fixed task without --quant-spec or {SPEC_ENV}")
    if track == TRACK_FREEFORM:
        spec = None
    try:
        target_raw = _json_object(os.environ.get(TARGET_ENV), TARGET_ENV)
    except ContractError as exc:
        logger.warning("%s", exc)
        target_raw = None

    try:
        dataset_type = _json_object(args.dataset_type, "--dataset-type") or {}
    except ContractError as exc:
        logger.warning("%s: rows cannot be formatted", exc)
        dataset_type = {}

    cache = Path(os.environ.get(CACHE_ROOT_ENV) or DEFAULT_CACHE_ROOT)
    checkpoints = Path(os.environ.get(CHECKPOINTS_ROOT_ENV) or DEFAULT_CHECKPOINTS_ROOT)
    calibration = os.environ.get(CALIBRATION_ENV)
    return Task(
        task_id=task_id,
        task_type=args.task_type or "",
        track=track,
        model_dir=cache / "models" / model.replace("/", "--"),
        train_path=cache / "datasets" / f"{task_id}_train_data.json",
        calibration_path=Path(calibration) if calibration else None,
        output_dir=checkpoints / task_id / repo_name,
        scratch_dir=_make_scratch(task_id),
        hours=hours,
        dataset_type=dataset_type,
        spec=spec,
        target=parse_target(target_raw, track),
        baseline_stats=_read_baseline_stats(os.environ.get(BASELINE_STATS_ENV)),
    )


def load_task(argv: list[str] | None = None) -> Task:
    """Parse the trainer's flags and environment into a Task. Exits with a one-line message on stderr if unusable."""
    args, unknown = _parser().parse_known_args(argv)
    if unknown:
        logger.info("ignoring unknown arguments: %s", unknown)
    try:
        return _build_task(args)
    except ContractError as exc:
        raise SystemExit(f"peras: error: {exc}") from None
