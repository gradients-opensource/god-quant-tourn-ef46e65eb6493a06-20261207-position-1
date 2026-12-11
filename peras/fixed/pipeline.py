"""Fixed-track pipeline, stages F0-F4.

F0 loads the bf16 teacher, the calibration rows and a train sample; F1a gathers the second moments of the quantised
layers' inputs, grid-searches every layer and publishes v0 as early as possible; F1b re-rounds the codes with error
feedback, searching every group's grid again on its error-compensated columns, within all the time left after the
reserve, and keeps the stacks it finished when that time ends first; F2 (block-wise reconstruction), F3 (end-to-end
distillation) and F4 (frozen-code polish) each get a share of the remaining time sized from a throughput measurement; a
stage also takes the share of every later stage that would not run at its turn, unless that would keep a later stage
from running, and when no later stage runs and that is still too short, all the time left. A stage replaces the
published checkpoint only when its selection r is lower; a failing stage is logged and the published checkpoint stays in
place (after a failure that broke the CUDA device, a supervised worker ends for a relaunch).

A relaunched worker (task.attempt > 0, after the worker before it died) halves its batch tokens per attempt and reads
the state file (peras.relaunch): when a checkpoint beyond v0 is published, or the state is unusable while a valid
output exists, it starts from the published checkpoint, measures its r once and goes on with F2-F4; otherwise it runs
the normal pipeline. Either way it publishes only an r lower than the one recorded or measured.
"""

from __future__ import annotations

import gc
import logging
import math
import os
import shutil
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
from torch import nn

from peras import budget, cuda_health, manifest, memory, relaunch, throughput
from peras.clock import Clock
from peras.contract import FixedSpec, Task
from peras.data import Example, collate, in_vocabulary, load_calibration, load_train_examples, max_length_for
from peras.fixed import qat
from peras.fixed.grid import QuantisedWeight, minmax_groups, search_groups
from peras.fixed.pack import read_checkpoint, write_checkpoint
from peras.fixed.qat import (
    SEED_DTYPE,
    LayerMoments,
    State,
    TrainConfig,
    autocast_for,
    block_reconstruction,
    checkpointing,
    device_of,
    distil,
    evaluate_ratio,
    export_state,
    feedback_round,
    is_out_of_memory,
    latent_memory_ok,
    layer_moments,
    load_state,
    polish,
    quant_linears,
    quantise_model,
    set_mode,
    training_state_bytes,
)
from peras.modelio import BaseModel, decoder_layers, free_cuda_bytes, linear_modules, load_model
from peras.moments import affordable
from peras.scoring import example_losses
from peras.throughput import typical_batch

logger = logging.getLogger("peras")

# "tail" is no stage: its share stays free after the last training stage that runs (_stage_seconds)
STAGE_WEIGHTS_WITH_F2 = {"block": 0.3, "distil": 0.5, "polish": 0.1, "tail": 0.1}
STAGE_WEIGHTS = dict(STAGE_WEIGHTS_WITH_F2)
# The block stage F2 has no share by default (PERAS_SKIP_F2, on; PERAS_SKIP_F2=0 gives it its share again), so F3 and
# F4 divide its time. On the first GPU gate (21 Nov 2026, 1.54e9 model, one H100 SXM, 0.5 h) F2 took about 9.5 of 30
# minutes and its result was discarded in all five fixed runs (r after F2 1.643 / 1.402 / 1.606 / 1.646 against 1.367
# after F1b), at block rates 0.05 and 0.015; on the second and third (22 Nov, task a15b846a, W2) it was discarded in
# every run too (r 2.59 to 3.06 against 1.828), and three runs without F2 scored eval r 1.3155 / 1.3085 / 1.3142
# (mean 1.3127) against 1.3242 / 1.3372 / 1.3415 (mean 1.3343) with it: every run without F2 below every run with it,
# F3 3,547 to 3,624 steps instead of about 2,500 (gpu_results_20261122/HASIL.md).
if os.environ.get("PERAS_SKIP_F2", "1") == "1":
    STAGE_WEIGHTS = {**STAGE_WEIGHTS, "block": 0.0}
STAGE_LABELS = {"block": "F2 block", "distil": "F3 distil", "polish": "F4 polish"}
TRAINING_STAGES = tuple(STAGE_LABELS)
MAX_BYTES_MULTIPLIER = 1.25
LATENT_MAX_PARAMS = 4.2e9
# Train tokens F2-F4 draw their batches from (F1 data): as many as the run can train on, up to the whole train split
# (DODI, 21 Nov 2026). Twice the validator's priced fixed workload (QUANT_FIXED_WORKLOAD.train_tokens, 7e6): the
# 1.54e9 task's 0.5 h on one H100 SXM trained on 11.3e6 tokens, so a sample of this size is not repeated there, and
# a slower task simply sees part of it once. Measured on that task (gpu_results_20261121/HASIL.md): the former rule
# (1.5e6 tokens per hour: 7.5e5 tokens, 4,639 rows seen about 15 times) gave r 1.1335 on the eval rows, 48,339 rows
# gave 1.0950. Tokenising the extra rows took about 17 s there.
TRAIN_TOKENS = 14_000_000
MOMENT_MAX_TOKENS = 262_144
MOMENT_TOKENS_PER_COLUMN = 8
MOMENT_TIME_SHARE = 0.05
MOMENT_HARD_TIME_SHARE = 0.1
GRAM_MEMORY_SHARE = 0.45
CPU_GRAM_BYTES = 4 << 30
CPU_GRAM_RAM_SHARE = 0.2
FEEDBACK_MEMORY_SHARE = 0.5
HOLDOUT_FRACTION = 0.05
HOLDOUT_MIN = 8
HOLDOUT_MAX = 256
MIN_BLOCK_STEPS = 10
BLOCK_PASS_COST = 3.4
BLOCK_OVERHEAD_SHARE = 0.3
BLOCK_MEMORY_SHARE = 0.15
MIN_DISTIL_STEPS = 20
MIN_POLISH_STEPS = 10
RESERVE_FACTOR = 1.5
FALLBACK_STEP_SECONDS = 10.0
V0_LABELS = ("v0", "v0-fallback")
# the file fallback with a deadline: its grid search goes on while its projected time for the layers left fits in this
# share of the time left before the deadline (the rest stays for packing, writing and the check); before a layer has
# been timed, the first layer is projected at FALLBACK_SEARCH_SECONDS_PER_PARAM (the slowest rate measured on a CPU, at
# 3 bits group 128); a relaunch's fallback gets RELAUNCH_FALLBACK_SHARE of the time left as its deadline
FALLBACK_SEARCH_SHARE = 0.5
FALLBACK_SEARCH_SECONDS_PER_PARAM = 1e-6
RELAUNCH_FALLBACK_SHARE = 0.2
TRACK = "fixed"


@dataclass
class FixedResult:
    """What the pipeline did: the student (holding the published state), and one (stage, r, published) per stage.

    On a relaunch, published_r starts as the bar a publication must beat (the r an earlier attempt published), the
    count counts this attempt's publications only, and state is the state the stages start from and fall back to,
    which is the published one unless this attempt's v0 did not beat the bar."""

    student: nn.Module | None
    base: BaseModel
    history: list[tuple[str, float, bool]] = field(default_factory=list)
    published_r: float = math.inf
    published: int = 0
    state: State | None = None


@dataclass
class _Run:
    """Per-run context: task, clock, models, data and the measured costs."""

    task: Task
    clock: Clock
    spec: FixedSpec
    base: BaseModel
    config: TrainConfig
    result: FixedResult
    teacher: nn.Module | None = None
    student: nn.Module | None = None
    tokenizer: object = None
    max_len: int = 0
    exclude: set = field(default_factory=set)
    moment_sample: list[Example] = field(default_factory=list)
    moments: LayerMoments | None = None
    train: list[Example] = field(default_factory=list)
    selection: list[Example] = field(default_factory=list)
    step_seconds: float = math.inf  # one step at the starting batch size (sizes F2)
    train_step_seconds: float | None = None  # one step of F3/F4 as the probe chose it (None: step_seconds)
    eval_seconds: float = 0.0
    write_seconds: float = 0.0
    current_r: float = math.inf
    inherited: bool = False  # a valid output of an earlier attempt is in place
    resume: bool = False  # start from the published checkpoint (F1 and F1b skipped)
    recorded: bool = False  # the earlier attempt's r is known from the state file
    published_entry: dict | None = None  # what the state file records as published
    device_failure: bool = False  # F0/F1 failed in a way that calls for a probe of the CUDA device
    probe: budget.Probe | None = None  # the prep device's speed reading from the baseline statistics
    train_tokens: int = 0  # tokens F3 and F4 put through the whole model (steps x batch tokens)


def run(task: Task, clock: Clock) -> None:
    """Run the fixed track for the task within the clock's budget."""
    execute(task, clock)


def _gpus() -> int:
    """GPUs this run sees: the count the validator's price list divides its GPU terms by (peras/budget.py)."""
    return max(1, torch.cuda.device_count())


def _parameters(ctx: _Run) -> float:
    """Parameters of the input model, from the bytes of its bf16 tensors."""
    return ctx.base.bf16_bytes / 2


def relaunch_config(config: TrainConfig, attempt: int) -> TrainConfig:
    """The settings of attempt `attempt`: training, block and statistics batch tokens halved once per relaunch, never
    under min_batch_tokens. Attempt 0 keeps them."""
    if attempt <= 0:
        return config
    floor = config.min_batch_tokens
    return replace(
        config,
        batch_tokens=relaunch.halved(config.batch_tokens, attempt, floor),
        block_batch_tokens=relaunch.halved(config.block_batch_tokens, attempt, floor),
        moment_batch_tokens=relaunch.halved(config.moment_batch_tokens, attempt, floor),
    )


def execute(task: Task, clock: Clock, config: TrainConfig | None = None) -> FixedResult:
    """Run stages F0-F4 and return what was done; raises only when not even v0 could be published. A relaunched
    worker (task.attempt > 0) inherits what an earlier attempt published (_inherit)."""
    if task.spec is None:
        raise ValueError("fixed task without a quantisation spec")
    config = relaunch_config(config or TrainConfig(), task.attempt)
    torch.manual_seed(config.seed)
    base = BaseModel(task.model_dir, served_only=True)  # the files the validator's structure check reads
    ctx = _Run(task, clock, task.spec, base, config, FixedResult(None, base))
    ctx.probe = budget.safely(
        lambda: budget.log_start("fixed", task.hours, _parameters(ctx), task.baseline_stats, _gpus())
    )
    student_device, teacher_device = _devices()
    if task.attempt:
        _inherit(ctx)
        if not ctx.inherited:
            _fallback_first(ctx, student_device)
    if not _stage_f0_f1(ctx, student_device, teacher_device):
        if not ctx.result.published and not ctx.inherited:
            _fallback_v0(ctx, student_device)
        if ctx.device_failure:
            # after the fallback, which works without a GPU, so that an output exists when no relaunch is allowed
            cuda_health.exit_if_broken(task.output_dir, "F0/F1")
        return ctx.result
    if not ctx.resume:
        _guarded(ctx, "F1b feedback", _stage_f1b)
    _guarded(ctx, "F1 data", _stage_data)
    _guarded(ctx, STAGE_LABELS["block"], _stage_f2)
    _guarded(ctx, STAGE_LABELS["distil"], _stage_f3)
    _guarded(ctx, STAGE_LABELS["polish"], _stage_f4)
    budget.safely(lambda: budget.log_used("fixed", _parameters(ctx), ctx.probe, _gpus(), ctx.train_tokens))
    logger.info(
        "fixed track done: %.0f s elapsed, published r %.5f in %d publications, %.0f s unused before the exit time",
        clock.elapsed(),
        ctx.result.published_r,
        ctx.result.published,
        max(0.0, clock.remaining()),
    )
    return ctx.result


def _stage_f0_f1(ctx: _Run, student_device: torch.device, teacher_device: torch.device) -> bool:
    """F0 and F1 (on a relaunch that starts from the published checkpoint, _stage_resume in place of F1); False
    (logged) when either fails, with ctx.device_failure set when the failure calls for a probe of the CUDA device. The
    fallback and the probe run after this returns, so the failed frames no longer hold their tensors."""
    stage = "F0 load"
    try:
        calibration = _stage_f0(ctx, teacher_device)
        memory.log_stage(TRACK, stage)
        stage = "F1 resume" if ctx.resume else "F1 grid"
        (_stage_resume if ctx.resume else _stage_f1)(ctx, student_device, calibration)
        memory.log_stage(TRACK, stage)
    except Exception as exc:
        ctx.device_failure = cuda_health.needs_probe(exc)
        if ctx.result.published:
            logger.exception("F1 failed after v0 was published: no training")
        elif ctx.inherited:
            logger.exception("F0/F1 failed on a relaunch: the earlier attempt's output stays")
        else:
            logger.exception("F0/F1 failed before v0: publishing a checkpoint quantised straight from the input files")
    else:
        return True
    memory.log_stage(TRACK, stage, "failed")
    return False


# --------------------------------------------------------------------------------------------------------------
# relaunch


def _inherit(ctx: _Run) -> None:
    """What a relaunched worker takes over from the attempts before it, from the output directory and the state file.

    No valid output: the normal pipeline, as on a first run, after the file fallback (execute calls _fallback_first).
    A valid output and a usable state whose publication is beyond v0: start from the published checkpoint
    (_stage_resume). A valid output and a state recording only v0: the normal pipeline, and v0 is published only when
    it beats the recorded r. A valid output and no usable state: start from the published checkpoint, whose r is
    measured before anything can replace it. The bar (published_r) is the lower of the recorded publication's r and,
    when a publication was under way, of its r."""
    task = ctx.task
    if not manifest.has_valid_output(task.output_dir, task.task_id, task.track):
        logger.info(
            "relaunch %d: no valid output in place: publishing the checkpoint quantised from the input files first, "
            "then the normal pipeline runs",
            task.attempt,
        )
        return
    ctx.inherited = True
    state = relaunch.read_state(task.scratch_dir, task.track)
    published, pending = relaunch.entry(state, "published"), relaunch.entry(state, "pending")
    recorded_r = relaunch.number(published, "r")
    if recorded_r is None or not isinstance(published.get("label"), str):
        ctx.resume = True
        logger.warning(
            "relaunch %d: a valid output but no usable state: starting from the published checkpoint, which only a "
            "lower r than its own measured one replaces",
            task.attempt,
        )
        return
    pending_r = relaunch.number(pending, "r")
    # this attempt may publish nothing before F1b and the training stages size their windows: the reserve and their
    # own write must use the earlier attempt's write time, not 0
    written = relaunch.number(published, "write_seconds")
    ctx.write_seconds = max(ctx.write_seconds, written if written is not None and math.isfinite(written) else 0.0)
    ctx.recorded = True
    ctx.published_entry = published
    ctx.result.published_r = min(recorded_r, pending_r if pending_r is not None else math.inf)
    ctx.resume = published["label"] not in V0_LABELS
    logger.info(
        "relaunch %d: %s published at r %.5f%s; %s; batch tokens %d",
        task.attempt,
        published["label"],
        recorded_r,
        f", a publication at r {pending_r:.5f} was under way" if pending_r is not None else "",
        "starting from the published checkpoint" if ctx.resume else "the normal pipeline runs",
        ctx.config.batch_tokens,
    )


def _fallback_first(ctx: _Run, device: torch.device) -> None:
    """On a relaunch that finds no valid output: publish the checkpoint quantised straight from the input files before
    any model is loaded. The worker before died before its first publication (a kill by the kernel while the models
    loaded, for instance, which the exception path's fallback never sees), and this attempt may die the same way; the
    file fallback reads one matrix at a time. Its grid search may take RELAUNCH_FALLBACK_SHARE of the time left; a
    failure is logged and the normal pipeline runs as before."""
    deadline = ctx.clock.deadline_in(RELAUNCH_FALLBACK_SHARE * max(0.0, ctx.clock.remaining()))
    try:
        _fallback_v0(ctx, device, deadline)
    except Exception:
        logger.exception("relaunch %d: the file fallback failed, the normal pipeline runs", ctx.task.attempt)


def publish_fallback(task: Task, clock: Clock) -> None:
    """The supervisor's last resort, run in a child process of its own when a worker ended abnormally, no relaunch
    follows and no valid output exists: publish the checkpoint quantised straight from the input files (_fallback_v0)
    before the clock's exit time. A valid output in place is never replaced."""
    if task.spec is None:
        raise ValueError("fixed task without a quantisation spec")
    if manifest.has_valid_output(task.output_dir, task.task_id, task.track):
        logger.info("file fallback: a valid output is in place, nothing to do")
        return
    base = BaseModel(task.model_dir, served_only=True)
    ctx = _Run(task, clock, task.spec, base, TrainConfig(), FixedResult(None, base))
    _fallback_v0(ctx, _devices()[0], clock.exit_time)


def _stage_resume(ctx: _Run, student_device: torch.device, calibration: list[Example]) -> None:
    """In place of F1 on a relaunch: the student holds the published checkpoint's codes, scales and free tensors (read
    back with pack.read_checkpoint), its r is measured once, and the bar becomes the lower of the recorded r and that
    measurement. Without a recorded r and without a finite measurement nothing can be shown better, so the bar is
    -inf and the published output stays."""
    ctx.student, _ = load_model(
        ctx.task.model_dir, student_device, _model_dtype(student_device), tie_head=ctx.base.tied
    )
    ctx.student.requires_grad_(False)
    ctx.selection = calibration
    if not ctx.selection:
        ctx.moment_sample = _holdout(ctx, ctx.moment_sample)
    ctx.moment_sample = []
    started = time.time()
    layers, free = read_checkpoint(ctx.task.output_dir, ctx.spec.weight_bits)
    # without a recorded write time, reading the checkpoint back stands in for writing it (the reserve needs one)
    ctx.write_seconds = max(ctx.write_seconds, time.time() - started)
    quantise_model(ctx.student, ctx.base, ctx.spec, init=layers)
    load_state(ctx.student, (layers, free), ctx.base)
    del layers, free
    ctx.result.student = ctx.student
    ctx.result.state = export_state(ctx.student, ctx.base)
    r = _evaluate(ctx)
    if ctx.recorded:
        ctx.result.published_r = min(ctx.result.published_r, r)
    else:
        ctx.result.published_r = r if math.isfinite(r) else -math.inf
    ctx.current_r = r
    ctx.result.history.append(("F1 resume", r, False))
    logger.info(
        "F1 resume: %.0f s elapsed, published checkpoint loaded, r %.5f, a publication must beat r %.5f",
        ctx.clock.elapsed(),
        r,
        ctx.result.published_r,
    )


# --------------------------------------------------------------------------------------------------------------
# setup


def _devices() -> tuple[torch.device, torch.device]:
    """(student device, teacher device): the teacher gets the second GPU when there is one."""
    if not torch.cuda.is_available():
        cpu = torch.device("cpu")
        return cpu, cpu
    student = torch.device("cuda:0")
    teacher = torch.device("cuda:1") if torch.cuda.device_count() > 1 else student
    return student, teacher


def _model_dtype(device: torch.device) -> torch.dtype:
    return torch.bfloat16 if device.type == "cuda" else torch.float32


def _vocab_rows(base: BaseModel) -> int:
    if base.embedding_name is not None:
        return base.tensors[base.embedding_name].shape[0]
    return int(base.config.get("vocab_size") or 0)


def _usable(example: Example, vocab: int, max_len: int) -> bool:
    ids = example.input_ids
    return 2 <= len(ids) <= max_len and all(0 <= t < vocab for t in ids)


def _calibration(task: Task, vocab: int, max_len: int) -> list[Example]:
    """Calibration rows with a positive reference loss and usable ids; [] when the file cannot be parsed."""
    try:
        examples, _ = load_calibration(task.calibration_path)
    except Exception:
        logger.exception("calibration file unusable: selecting on held-out train rows")
        return []
    kept = [
        e
        for e in examples
        if e.reference_loss is not None and e.reference_loss > 0 and _usable(e, vocab, max(max_len, 1))
    ]
    if len(kept) < len(examples):
        logger.warning("using %d of %d calibration rows", len(kept), len(examples))
    return kept


def _train_examples(
    task: Task, tokenizer, max_len: int, tokens: int, seed: int, exclude: set, vocab: int
) -> list[Example]:
    """Train rows that are not excluded and whose ids index one of `vocab` embedding rows (the tokenizer can know
    more ids than the embedding has rows)."""
    try:
        examples = load_train_examples(task, tokenizer, max_len, tokens, seed)
    except Exception:
        logger.exception("train split could not be read")
        return []
    usable = in_vocabulary(examples, vocab)
    if len(usable) < len(examples):
        logger.warning("%d train rows hold token ids beyond the %d embedding rows", len(examples) - len(usable), vocab)
    return [e for e in usable if tuple(e.input_ids) not in exclude]


def _embedding_rows(ctx: _Run) -> int:
    """Rows of the input embedding (from the files, else the config), else the tokenizer's size."""
    return _vocab_rows(ctx.base) or len(ctx.tokenizer)


def _holdout(ctx: _Run, examples: list[Example]) -> list[Example]:
    """Without calibration rows: move a small part of `examples` to the selection set, with the teacher's losses as
    references, and keep those rows out of every later train sample. Returns the rows that stay."""
    if len(examples) < 2 * HOLDOUT_MIN:
        return examples
    count = min(HOLDOUT_MAX, max(HOLDOUT_MIN, round(HOLDOUT_FRACTION * len(examples))), len(examples) // 2)
    held, kept = examples[-count:], examples[:-count]
    ctx.exclude |= {tuple(e.input_ids) for e in held}
    with autocast_for(device_of(ctx.teacher)):
        losses = example_losses(ctx.teacher, held, device_of(ctx.teacher))
    ctx.selection = [
        Example(e.input_ids, e.labels, loss)
        for e, loss in zip(held, losses)
        if loss is not None and math.isfinite(loss) and loss > 0
    ]
    logger.info("no calibration rows: %d train rows held out for selection", len(ctx.selection))
    return kept


def _widest_input(base: BaseModel) -> int:
    return max((base.tensors[name].shape[1] for name in base.quantised_names()), default=0)


def _stage_f0(ctx: _Run, teacher_device: torch.device) -> list[Example]:
    """Teacher, calibration rows and the train sample of the input statistics."""
    task = ctx.task
    ctx.teacher, ctx.tokenizer = load_model(
        task.model_dir, teacher_device, _model_dtype(teacher_device), tie_head=ctx.base.tied
    )
    ctx.teacher.requires_grad_(False)
    ctx.max_len = max_length_for(ctx.base.config)
    calibration = _calibration(task, _vocab_rows(ctx.base), ctx.max_len)
    ctx.exclude = {tuple(e.input_ids) for e in calibration}
    tokens = max(MOMENT_MAX_TOKENS, MOMENT_TOKENS_PER_COLUMN * _widest_input(ctx.base))
    ctx.moment_sample = _train_examples(
        task, ctx.tokenizer, ctx.max_len, tokens, ctx.config.seed, ctx.exclude, _embedding_rows(ctx)
    )
    logger.info(
        "F0 load: %.0f s elapsed, %d calibration rows, %d sample rows",
        ctx.clock.elapsed(),
        len(calibration),
        len(ctx.moment_sample),
    )
    return calibration


# --------------------------------------------------------------------------------------------------------------
# publication


def _evaluate(ctx: _Run) -> float:
    if not ctx.selection:
        return math.inf
    started = time.time()
    try:
        r = evaluate_ratio(ctx.student, ctx.selection)
    except Exception:
        logger.exception("evaluation failed")
        return math.inf
    ctx.eval_seconds = max(ctx.eval_seconds, time.time() - started)
    return r


def _save_state(ctx: _Run, pending: dict | None = None) -> bool:
    """Record in the state file what is published (and what is about to be) for a relaunched worker; True when
    written."""
    task = ctx.task
    return relaunch.write_state(task.scratch_dir, task.track, task.attempt, ctx.published_entry, pending)


def _publish(ctx: _Run, state: State, r: float, label: str) -> None:
    """Write the state as a checkpoint in scratch and publish it; raises on failure (the old output stays). The state
    file records the publication as pending before the output changes and as published once it is in place."""
    started = time.time()
    directory = Path(ctx.task.scratch_dir) / f"fixed-{label}"
    if directory.exists():
        shutil.rmtree(directory)
    layers, free = state
    staged = write_checkpoint(ctx.base, ctx.spec, layers, free, directory)
    max_bytes = int(MAX_BYTES_MULTIPLIER * ctx.base.bf16_bytes)
    entry = {"label": label, "r": r}
    if not _save_state(ctx, pending=entry):
        # the file would still name the earlier publication, whose label may be v0 while the output holds a trained
        # checkpoint; without a file a relaunch starts from the published checkpoint and measures its r
        relaunch.clear_state(ctx.task.scratch_dir)
    total = manifest.publish(ctx.task.output_dir, ctx.task.task_id, ctx.task.track, staged, max_bytes)
    ctx.write_seconds = max(ctx.write_seconds, time.time() - started)
    ctx.published_entry = {**entry, "write_seconds": ctx.write_seconds}
    _save_state(ctx)
    shutil.rmtree(directory, ignore_errors=True)
    ctx.result.published += 1
    ctx.result.published_r = r
    ctx.result.state = state
    logger.info("published %s: %d bytes, r %.5f, write %.1f s", label, total, r, time.time() - started)


def _keep_if_better(ctx: _Run, stage: str, r: float) -> None:
    """Publish the student's state when r beats the published r; otherwise restore the published state."""
    better = r < ctx.result.published_r
    if better:
        try:
            _publish(ctx, export_state(ctx.student, ctx.base), r, stage.split()[0].lower())
        except Exception:
            logger.exception("%s: publication failed, keeping the earlier output", stage)
            better = False
    if not better and ctx.result.state is not None:
        set_mode(ctx.student, latent=False)
        load_state(ctx.student, ctx.result.state, ctx.base)
    ctx.current_r = ctx.result.published_r
    ctx.result.history.append((stage, r, better))
    logger.info(
        "%s: %.0f s elapsed, r %.5f, %s (published r %.5f)",
        stage,
        ctx.clock.elapsed(),
        r,
        "published" if better else "not published",
        ctx.result.published_r,
    )


def _guarded(ctx: _Run, stage: str, body) -> None:
    """Run a stage; on any failure log it and put the published state back into the student. A failure other than
    out-of-memory while the process uses CUDA first has the device probed (cuda_health.exit_if_broken): a worker under
    the supervisor whose device no longer works ends there for a relaunch. The probe and the restore run after the
    handler has ended, so that the exception's traceback no longer holds the failed frames and their tensors."""
    try:
        body(ctx, stage)
        memory.log_stage(TRACK, stage)
        return
    except Exception as exc:
        logger.exception("%s failed: keeping the published checkpoint", stage)
        probe = cuda_health.needs_probe(exc)
    memory.log_stage(TRACK, stage, "failed")
    if probe:
        cuda_health.exit_if_broken(ctx.task.output_dir, stage)
    try:
        if ctx.student is not None and ctx.result.state is not None:
            set_mode(ctx.student, latent=False)
            load_state(ctx.student, ctx.result.state, ctx.base)
            ctx.student.requires_grad_(False)
    except Exception:
        logger.exception("restoring the published state failed")
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            logger.warning("emptying the CUDA cache failed")


# --------------------------------------------------------------------------------------------------------------
# F1: grid search, v0, data and throughput


def _memory_budget(device: torch.device, share: float) -> float:
    """Bytes the input statistics may take on `device`: a share of its free memory on CUDA, read after emptying the
    cache (cached blocks count as used); on the CPU min(CPU_GRAM_BYTES, CPU_GRAM_RAM_SHARE x the memory this
    process may fill: the host's physical memory capped by the container's limit, memory.total_bytes), whatever the
    share."""
    if device.type == "cuda":
        _empty_cache(device)
        free, _ = torch.cuda.mem_get_info(device)
        return share * free
    return min(float(CPU_GRAM_BYTES), CPU_GRAM_RAM_SHARE * memory.total_bytes())


def _gram_budget(device: torch.device) -> float:
    """Bytes of second moments to gather on `device`, measured once both models are loaded."""
    return _memory_budget(device, GRAM_MEMORY_SHARE)


def _release(device: torch.device) -> None:
    gc.collect()
    _empty_cache(device)


def _moments(ctx: _Run) -> LayerMoments | None:
    """Input statistics on the teacher's device: second moments for the layers the memory budget grants, the
    diagonal for every layer. Falls back to the diagonal alone, then to none (unweighted grid search)."""
    if not ctx.moment_sample:
        return None
    device = device_of(ctx.teacher)
    widths = {name: m.in_features for name, m in linear_modules(ctx.teacher, ctx.base).items()}
    budget = _gram_budget(device)
    granted = affordable(widths, budget)
    widest = max(widths.values(), default=0)
    remaining = ctx.clock.remaining()
    min_tokens = MOMENT_TOKENS_PER_COLUMN * widest
    limits = {
        "min_tokens": min_tokens,
        "max_tokens": max(MOMENT_MAX_TOKENS, min_tokens),
        "seconds": MOMENT_TIME_SHARE * remaining,
        "hard_seconds": MOMENT_HARD_TIME_SHARE * remaining,
        "batch_tokens": ctx.config.moment_batch_tokens,
    }
    for attempt in (granted, []) if granted else ([],):
        try:
            moments = layer_moments(ctx.teacher, ctx.base, ctx.moment_sample, attempt, **limits)
        except Exception as exc:
            logger.warning("input statistics with %d second moments failed (%s)", len(attempt), exc)
            _release(device)
            continue
        logger.info(
            "input statistics: %d tokens in %.1f s, second moments for %d of %d layers (budget %.2f GB)",
            moments.tokens,
            moments.seconds,
            len(moments.grams),
            len(widths),
            budget / 1e9,
        )
        if moments.tokens < min_tokens and moments.grams:
            logger.warning("input statistics: %d tokens, fewer than the %d wanted", moments.tokens, min_tokens)
        return moments
    logger.warning("input statistics failed: unweighted grid search, no error feedback")
    return None


def _stage_f1(ctx: _Run, student_device: torch.device, calibration: list[Example]) -> None:
    """F1a: student, selection rows, input statistics, grid search, v0."""
    ctx.student, _ = load_model(
        ctx.task.model_dir, student_device, _model_dtype(student_device), tie_head=ctx.base.tied
    )
    ctx.student.requires_grad_(False)
    ctx.selection = calibration
    if not ctx.selection:
        ctx.moment_sample = _holdout(ctx, ctx.moment_sample)
    ctx.moments = _moments(ctx)
    importance = ctx.moments.diagonal if ctx.moments is not None else None
    quantise_model(ctx.student, ctx.base, ctx.spec, importance=importance)
    ctx.result.student = ctx.student
    r0 = _evaluate(ctx)
    ctx.current_r = r0
    if ctx.inherited and not r0 < ctx.result.published_r:
        # a relaunch: the earlier attempt's output stays; the stages start from this v0 and fall back to it
        ctx.result.state = export_state(ctx.student, ctx.base)
        ctx.result.history.append(("F1 grid", r0, False))
        logger.info(
            "F1 grid: %.0f s elapsed, r %.5f, v0 not published (published r %.5f)",
            ctx.clock.elapsed(),
            r0,
            ctx.result.published_r,
        )
        return
    _publish(ctx, export_state(ctx.student, ctx.base), r0, "v0")
    ctx.result.history.append(("F1 grid", r0, True))
    logger.info("F1 grid: %.0f s elapsed, r %.5f, published v0", ctx.clock.elapsed(), r0)


def _search_fits(deadline: float | None, left: int, first: int, searched: int, seconds: float) -> bool:
    """Whether the file fallback's grid search goes on with `left` parameters to quantise before `deadline` (None: no
    deadline): the projected time at the rate measured on `searched` parameters in `seconds` (before any, the first
    layer's `first` parameters at FALLBACK_SEARCH_SECONDS_PER_PARAM) fits in FALLBACK_SEARCH_SHARE of the time left."""
    if deadline is None:
        return True
    window = FALLBACK_SEARCH_SHARE * (deadline - time.time())
    if searched:
        return seconds / searched * left <= window
    return FALLBACK_SEARCH_SECONDS_PER_PARAM * first <= window


def _fallback_v0(ctx: _Run, device: torch.device, deadline: float | None = None) -> None:
    """Quantise every layer straight from the input's safetensors (no model, no data) and publish it.

    The grid search runs on `device`; once the device fails, every remaining layer gets min-max rounding on the CPU
    (the grid search is too slow there for a large model). With a deadline (an absolute time), the grid search goes on
    only while it fits (_search_fits), the remaining layers get min-max rounding; without one (the failure path of a
    first attempt) every layer is searched as before."""
    ctx.teacher = ctx.student = ctx.result.student = None
    ctx.moments = None
    gc.collect()
    _empty_cache(device)
    spec, layers = ctx.spec, {}
    search_device: torch.device | None = device
    names = ctx.base.quantised_names()
    left = sum(ctx.base.tensors[name].numel for name in names)
    searched, search_seconds = 0, 0.0
    started = time.time()
    for name in names:
        size = ctx.base.tensors[name].numel
        if search_device is not None and not _search_fits(deadline, left, size, searched, search_seconds):
            logger.warning(
                "file fallback: the grid search of the %d parameters left does not fit before its deadline: "
                "min-max rounding from here on",
                left,
            )
            search_device = None
        quantised = None
        if search_device is not None:
            began = time.time()
            try:
                weight = ctx.base.read(name).to(device=search_device, dtype=torch.float32)
                found = search_groups(weight, spec.weight_bits, spec.group_size, symmetric=spec.symmetric)
                quantised = QuantisedWeight(*(t.cpu() for t in found))
                searched, search_seconds = searched + size, search_seconds + time.time() - began
            except Exception as exc:
                logger.warning("grid search failed on %s (%s): min-max rounding on the CPU from here on", name, exc)
                search_device = None
            weight = found = None
        if quantised is None:
            _empty_cache(device)
            weight = ctx.base.read(name).float()
            quantised = minmax_groups(weight, spec.weight_bits, spec.group_size, symmetric=spec.symmetric)
        layers[name] = QuantisedWeight(*(t.cpu() for t in quantised))
        left -= size
    logger.info(
        "file fallback: %d layers quantised in %.1f s, %d of %d parameters by grid search",
        len(layers),
        time.time() - started,
        searched,
        sum(ctx.base.tensors[name].numel for name in names),
    )
    _publish(ctx, (layers, {}), math.inf, "v0-fallback")
    ctx.result.history.append(("F1 fallback", math.inf, True))
    memory.log_stage(TRACK, "F1 fallback")


def _empty_cache(device: torch.device) -> None:
    if device.type == "cuda":
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            logger.warning("emptying the CUDA cache failed")


def _feedback_seconds(ctx: _Run) -> float:
    """Seconds F1b may spend rounding: all the time left after the reserve, minus its own evaluation and write. F1b
    is the most valuable step of the track per second, so it comes first; a pass that does not fit keeps the stacks it
    finished (qat.feedback_round)."""
    return _available(ctx) - ctx.eval_seconds - ctx.write_seconds


def _stage_f1b(ctx: _Run, stage: str) -> None:
    """F1b: re-round the codes with error feedback, each group's grid searched again on its error-compensated columns
    (qat.REFIT_GRIDS), and keep them when r is lower, also after a partial pass; layers without a second moment or a
    usable factor, and layers the window did not reach, keep their F1a codes and grids, and only re-rounded layers get
    latent seeds. The statistics are released whatever happens."""
    moments, ctx.moments = ctx.moments, None
    grams = moments.grams if moments is not None else {}
    del moments
    device = next(iter(grams.values())).sum.device if grams else torch.device("cpu")
    try:
        seconds = _feedback_seconds(ctx)
        if not grams or not ctx.selection or seconds <= 0:
            logger.info(
                "%s: skipped (%d second moments, %d selection rows, %.0f s available)",
                stage,
                len(grams),
                len(ctx.selection),
                seconds,
            )
            ctx.result.history.append((stage, ctx.current_r, False))
            return
        source = {name: m.weight for name, m in linear_modules(ctx.teacher, ctx.base).items()}
        budget = _memory_budget(device, FEEDBACK_MEMORY_SHARE)
        keep_seeds = ctx.base.bf16_bytes / 2 <= LATENT_MAX_PARAMS
        outcome = feedback_round(ctx.student, source, grams, budget, seconds, keep_seeds, symmetric=ctx.spec.symmetric)
    finally:
        grams.clear()
        _release(device)
    logger.info(
        "%s: %d of %d layers re-rounded in %.1f s, %s (projected %.1f s of %.1f s)",
        stage,
        len(outcome.layers),
        outcome.planned,
        outcome.seconds,
        "complete" if outcome.complete else "partial",
        outcome.projected,
        seconds,
    )
    if not outcome.layers:
        load_state(ctx.student, ctx.result.state, ctx.base)
        ctx.result.history.append((stage, ctx.current_r, False))
        logger.info("%s: not applied (no layer re-rounded)", stage)
        return
    _keep_if_better(ctx, stage, _evaluate(ctx))
    if ctx.result.history[-1][2]:
        _install_seeds(ctx, outcome.seeds)


def _install_seeds(ctx: _Run, seeds: dict[str, torch.Tensor]) -> None:
    """Give each re-rounded layer its corrected values as the start of a later latent weight, when latent training
    would still fit with them in memory; otherwise latent weights start from the grid points."""
    if not seeds:
        return
    if not _latent_allowed(ctx, SEED_DTYPE.itemsize):
        logger.info("latent seeds dropped: latent training would not fit with them")
        return
    modules = quant_linears(ctx.student)
    try:
        for name, values in seeds.items():
            modules[name].quant.set_seed(values)
    except Exception as exc:
        logger.warning("latent seeds dropped (%s)", exc)
        for module in modules.values():
            module.quant.set_seed(None)
        _release(device_of(ctx.student))


def _stage_data(ctx: _Run, stage: str) -> None:
    """The train sample for F2-F4, the selection rows when there is no calibration file, and the step time."""
    ctx.train = _train_examples(
        ctx.task, ctx.tokenizer, ctx.max_len, TRAIN_TOKENS, ctx.config.seed, ctx.exclude, _embedding_rows(ctx)
    )
    if not ctx.selection:
        ctx.train = _holdout(ctx, ctx.train)
        ctx.current_r = _evaluate(ctx)
        if not ctx.inherited or ctx.resume or ctx.result.published:
            # the student holds the published state: its held-out r is the bar, and the state file records it (v0
            # was recorded with r inf, which would let a relaunch publish any finite r over it)
            ctx.result.published_r = ctx.current_r
            if ctx.published_entry is not None:
                ctx.published_entry = {**ctx.published_entry, "r": ctx.current_r}
                _save_state(ctx)
        else:
            # a relaunch whose v0 was not published: the earlier attempt's v0, made the same way, is published and
            # its held-out r may be unknown (inf), so this attempt's v0 r bounds the bar
            ctx.result.published_r = min(ctx.result.published_r, ctx.current_r)
    ctx.step_seconds = _measure_step(ctx)
    if ctx.step_seconds != FALLBACK_STEP_SECONDS:  # a measured step, not the assumed one
        # the step F3 and F4 will run: the step probe may have chosen another batch size than the starting one
        budget.safely(
            lambda: budget.log_step(
                ctx.probe, _gpus(), ctx.config.batch_tokens, ctx.train_step_seconds or ctx.step_seconds
            )
        )
    logger.info(
        "%s: %.0f s elapsed, %d train rows, %d selection rows, step %.3f s, eval %.1f s, write %.1f s",
        stage,
        ctx.clock.elapsed(),
        len(ctx.train),
        len(ctx.selection),
        ctx.step_seconds,
        ctx.eval_seconds,
        ctx.write_seconds,
    )


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_step(ctx: _Run) -> float:
    """Seconds of one distillation step as the training loop runs it (gradient checkpointing on CUDA), halving the
    batch tokens on out-of-memory down to min_batch_tokens; the batch size that fits becomes the training batch size.
    When no size can be measured, FALLBACK_STEP_SECONDS: the stages are deadline-driven, so a pessimistic estimate
    only shortens them, while inf would skip every training stage.

    The returned seconds (the starting size's) size F2; then _probe may give F3 and F4 a larger batch or no gradient
    checkpointing, with the seconds of that step in ctx.train_step_seconds."""
    if not ctx.train or not ctx.selection:
        return math.inf
    tokens = ctx.config.batch_tokens
    while True:
        seconds, out_of_memory = _try_measure(ctx, tokens)
        if seconds is not None:
            halved = tokens != ctx.config.batch_tokens
            if halved:
                ctx.config = replace(ctx.config, batch_tokens=tokens)
                logger.info("training batch tokens set to %d", tokens)
            ctx.train_step_seconds = seconds
            _probe(ctx, tokens, seconds, halved)
            return seconds
        _empty_cache(device_of(ctx.student))
        if not out_of_memory or tokens // 2 < ctx.config.min_batch_tokens:
            logger.warning("throughput measurement failed: assuming %.0f s per step", FALLBACK_STEP_SECONDS)
            return FALLBACK_STEP_SECONDS
        tokens //= 2
        logger.warning("throughput measurement out of memory: trying %d batch tokens", tokens)


def _try_measure(ctx: _Run, tokens: int, use_checkpointing: bool | None = None) -> tuple[float | None, bool]:
    """(seconds of the second of two timed steps or None on failure, whether the failure was out of memory)."""
    try:
        return _time_step(ctx, tokens, use_checkpointing), False
    except Exception as exc:
        out_of_memory = is_out_of_memory(exc)
        if not out_of_memory:
            logger.exception("throughput measurement failed")
    return None, out_of_memory


def _time_step(ctx: _Run, tokens: int, use_checkpointing: bool | None = None) -> float:
    """Seconds of the second of two distillation steps (qat._distil_step and its backward pass, the scales training)
    on a typical batch of `tokens` padded tokens; gradient checkpointing as given, None: on CUDA only. The model's
    mode, its gradients and every requires_grad flag are as before on return, also after an error."""
    student = ctx.student
    s_dev = device_of(student)
    enabled = s_dev.type == "cuda" if use_checkpointing is None else use_checkpointing
    batch = collate(ctx.train, _batch_of(ctx.train, tokens), s_dev)
    scales = [m.quant.scale for m in quant_linears(student).values()]
    seconds = math.inf
    student.train()
    try:
        for param in scales:
            param.requires_grad_(True)
        with checkpointing(student, enabled):
            for _ in range(2):
                _sync(s_dev)
                started = time.time()
                # the teacher's logits cross devices after the student's forward pass is queued, as in training
                loss = qat._distil_step(student, ctx.teacher, batch, ctx.config)
                loss.backward()
                del loss
                _sync(s_dev)
                seconds = time.time() - started
    finally:
        student.eval()
        for param in scales:
            param.grad = None
            param.requires_grad_(False)
    return seconds


_batch_of = typical_batch


def _padded(examples: list[Example], tokens: int) -> int:
    """Padded tokens of the typical batch of `tokens` (_batch_of)."""
    indices = _batch_of(examples, tokens)
    return len(indices) * max((len(examples[i].input_ids) for i in indices), default=0)


def _probe(ctx: _Run, tokens: int, seconds: float, halved: bool) -> None:
    """After the starting size worked: on CUDA and not on a relaunch, throughput.climb chooses F3/F4's batch tokens
    and gradient checkpointing (throughput.BATCH_PROBE: sizes up to 8x, not after the start was halved;
    throughput.CHECKPOINT_PROBE: a step without checkpointing). The limit on the student's device leaves room for
    what training adds (qat.training_state_bytes, latent weights included when they will be trained); a step may take
    at most the seconds with which F4's share of the time left after the reserve (the tail is a share too) still
    covers its minimum of steps; the probe spends at most throughput.TIME_SHARE of that time."""
    s_dev, t_dev = device_of(ctx.student), device_of(ctx.teacher)
    devices = throughput.cuda_devices([s_dev, t_dev])
    upward = throughput.BATCH_PROBE and not halved
    without = throughput.CHECKPOINT_PROBE
    if not devices or ctx.task.attempt > 0 or not (upward or without):
        return
    # on CUDA the starting size was measured with gradient checkpointing; latent weights only count when F3 will
    # train them (TrainConfig.distil_cells), F2's are per block
    reserve = training_state_bytes(ctx.student, ctx.config.distil_cells and _latent_allowed(ctx))
    limits = {str(d): throughput.limit(d, reserve if d == s_dev else 0.0) for d in devices}
    available = _available(ctx)
    polish = available * STAGE_WEIGHTS["polish"] / sum(STAGE_WEIGHTS.values())
    max_step = (polish - 2 * ctx.eval_seconds) / MIN_POLISH_STEPS
    start = throughput.Trial(tokens, True, seconds, _padded(ctx.train, tokens))
    choice = throughput.climb(
        lambda size, mode: _trial(ctx, size, mode, devices),
        start,
        limits=limits,
        cap=throughput.cap_for(tokens, ctx.train),
        budget=throughput.TIME_SHARE * available,
        max_step_seconds=max_step,
        upward=upward,
        without_checkpointing=without,
    )
    for device in devices:
        _empty_cache(device)
    for trial in choice.trials[1:]:
        logger.info(
            "step probe: %d tokens (%d padded), checkpointing %s: %s, peak %s",
            trial.tokens,
            trial.padded,
            "on" if trial.checkpointing else "off",
            f"{trial.seconds:.3f} s" if trial.seconds is not None else "failed",
            {name: f"{value / 2**30:.1f} GiB" for name, value in trial.peaks.items()},
        )
    ctx.train_step_seconds = choice.seconds
    if choice.tokens != tokens or not choice.checkpointing:
        ctx.config = replace(ctx.config, batch_tokens=choice.tokens, checkpointing=choice.checkpointing)
    logger.info(
        "step probe: F3/F4 train on %d batch tokens, checkpointing %s, step %.3f s (limits %s)",
        choice.tokens,
        "on" if choice.checkpointing else "off",
        choice.seconds,
        {name: f"{value / 2**30:.1f} GiB" for name, value in limits.items()},
    )


def _trial(ctx: _Run, tokens: int, use_checkpointing: bool, devices: list[torch.device]) -> throughput.Trial:
    """One probed size; never raises. After a failure the memory the step held is released, outside the handler
    that caught it (in _try_measure), so that its traceback no longer holds the step's tensors."""
    padded = _padded(ctx.train, tokens)
    throughput.reset_peaks(devices)
    seconds, out_of_memory = _try_measure(ctx, tokens, use_checkpointing)
    if seconds is None:
        gc.collect()
        for device in devices:
            _empty_cache(device)
        return throughput.Trial(tokens, use_checkpointing, None, padded, {}, out_of_memory)
    return throughput.Trial(tokens, use_checkpointing, seconds, padded, throughput.peaks(devices))


# --------------------------------------------------------------------------------------------------------------
# F2-F4


def _available(ctx: _Run) -> float:
    """Seconds left after the reserve for a final evaluation and write (never negative)."""
    reserve = RESERVE_FACTOR * (ctx.write_seconds + ctx.eval_seconds)
    return max(0.0, ctx.clock.remaining() - reserve)


def _slowest_step(ctx: _Run) -> float:
    """Seconds of the slowest measured step: the starting batch size's (F2 is sized from it) or the one the step
    probe chose for F3 and F4, when it chose one (a stub context of the tests may not carry the field)."""
    return max(ctx.step_seconds, getattr(ctx, "train_step_seconds", None) or 0.0)


def _shares(ctx: _Run, stage: str, available: float | None = None) -> dict[str, float]:
    """The share of `stage` and of every weight after it (the tail included) in `available` seconds (default the time
    available now, _available): what each stage would get if every stage from `stage` on ran on its share."""
    order = list(STAGE_WEIGHTS)
    remaining = order[order.index(stage) :]
    available = _available(ctx) if available is None else available
    total = sum(STAGE_WEIGHTS[s] for s in remaining)
    return {s: available * STAGE_WEIGHTS[s] / total for s in remaining}


def _slice(ctx: _Run, stage: str) -> float:
    """Seconds for the stage: its weight's share of the time left after the reserve for a final write."""
    return _shares(ctx, stage)[stage]


def _needed(ctx: _Run, stage: str, seconds: float) -> float:
    """Seconds the training stage needs at least when it is given `seconds` (F2's cached sample grows with them)."""
    step = ctx.step_seconds
    if stage != "block":
        # a stub context of the tests may not carry the field
        step = getattr(ctx, "train_step_seconds", None) or step
    if stage == "block":
        tokens = _block_tokens(ctx, seconds) if math.isfinite(step) else 0
        batches = max(1, tokens // ctx.config.block_batch_tokens)
        return (MIN_BLOCK_STEPS + BLOCK_PASS_COST * batches) * step
    steps = MIN_DISTIL_STEPS if stage == "distil" else MIN_POLISH_STEPS
    return steps * step + 2 * ctx.eval_seconds


def _later_runs(ctx: _Run, stage: str, available: float, overrun: float = 0.0) -> set[str]:
    """The training stages after `stage` that run when `available` seconds (after the reserve) are left at the next
    one's start: each measured again at its turn by the rule of _stage_seconds, and each that runs followed by
    `overrun` seconds past its deadline and its final evaluation and write."""
    runs = set()
    for later in TRAINING_STAGES[TRAINING_STAGES.index(stage) + 1 :]:
        seconds, needed, _, _ = _plan(ctx, later, max(0.0, available))
        if seconds >= needed:
            runs.add(later)
            available -= seconds + overrun + ctx.eval_seconds + ctx.write_seconds
    return runs


def _plan(ctx: _Run, stage: str, available: float) -> tuple[float, float, list[str], bool]:
    """(seconds, seconds needed, later stages whose shares it takes, whether it takes all the time) of a training
    stage that starts with `available` seconds after the reserve (the rule of _stage_seconds)."""
    shares = _shares(ctx, stage, available)
    seconds = shares[stage]
    needed = _needed(ctx, stage, seconds)
    if not math.isfinite(needed) or not ctx.train or not ctx.selection:
        return seconds, needed, [], False
    post = ctx.eval_seconds + ctx.write_seconds
    runs = _later_runs(ctx, stage, available - seconds - post)
    taken = [s for s in TRAINING_STAGES[TRAINING_STAGES.index(stage) + 1 :] if s not in runs]
    if taken:
        more = seconds + sum(shares[s] for s in taken)
        more_needed = _needed(ctx, stage, more)
        # checked with every stage ending one step past its deadline (a step begun just before it), so that taking
        # the shares never leaves a later stage that runs so little room that such a step skips it
        step = _slowest_step(ctx)
        still = _later_runs(ctx, stage, available - more - step - post, step)
        if (more >= more_needed or seconds < needed) and runs <= still:
            seconds, needed = more, more_needed
        else:
            taken = []
    if seconds < needed and not runs:
        needed_all = _needed(ctx, stage, available)
        if available >= needed_all:
            return available, needed_all, taken, True
    return seconds, needed, taken, False


def _stage_seconds(ctx: _Run, stage: str) -> tuple[float, float]:
    """(seconds, seconds needed) of a training stage: its own share plus the share of every later training stage that
    does not run, both from the time available now and the weights from this stage on (_shares). Whether a later stage
    runs is decided as it will be at its turn: after this stage ran on its share and evaluated and wrote its result,
    each later stage measured again with this same rule (_later_runs). The shares are taken only when every later stage
    that runs still runs after this stage used them, even when this stage and each later one end a step past their
    deadlines. When every later stage runs, the stage gets its share, as before.

    The tail's share stays free: it absorbs what the last stage that runs does after its deadline beyond the reserve
    (a step begun just before the deadline ends after it, and the reserve counts only the final evaluation and write).
    The one exception: when no later stage runs and the stage's seconds still fall short of its need, it takes all the
    time left, the tail included, because the only alternative is to skip it and leave that time unused. A stage whose
    seconds stay below its need is skipped (_skip)."""
    shares = _shares(ctx, stage)
    seconds, needed, taken, everything = _plan(ctx, stage, _available(ctx))
    if everything:
        logger.info(
            "%s: its share of %.0f s and the shares of the later stages that do not run are below the %.0f s it "
            "needs: it takes all %.0f s left",
            STAGE_LABELS[stage],
            shares[stage],
            needed,
            seconds,
        )
    elif taken:
        logger.info(
            "%s: its share of %.0f s plus the shares of %s, which do not run: %.0f s (%.0f s needed)",
            STAGE_LABELS[stage],
            shares[stage],
            " and ".join(STAGE_LABELS[s] for s in taken),
            seconds,
            needed,
        )
    return seconds, needed


def _skip(ctx: _Run, stage: str, seconds: float, needed: float) -> bool:
    if not ctx.train or not ctx.selection or not math.isfinite(needed) or seconds < needed:
        logger.info(
            "%s: skipped (%.0f s available, %.0f s needed, %d train rows, %d selection rows)",
            stage,
            seconds,
            needed,
            len(ctx.train),
            len(ctx.selection),
        )
        ctx.result.history.append((stage, ctx.current_r, False))
        return True
    return False


def _block_tokens(ctx: _Run, seconds: float) -> int:
    """Cached sample size: bounded by the configured size, a share of the time slice and a share of free memory."""
    batch = ctx.config.block_batch_tokens
    affordable = BLOCK_OVERHEAD_SHARE * seconds / (BLOCK_PASS_COST * ctx.step_seconds)
    tokens = min(ctx.config.block_tokens, int(max(1.0, affordable)) * batch)
    device = device_of(ctx.student)
    if device.type == "cuda":
        hidden = int(ctx.base.config.get("hidden_size") or 4096)
        free = free_cuda_bytes(device)
        tokens = min(tokens, int(BLOCK_MEMORY_SHARE * free / (hidden * 2 * 4)))
    return max(batch, tokens)


def _stage_f2(ctx: _Run, stage: str) -> None:
    if not STAGE_WEIGHTS["block"] > 0:
        # off by the rule (PERAS_SKIP_F2), not for want of time: logged as such, so that a stage the clock skips stays
        # recognisable by its "skipped (" line
        logger.info("%s: off (no share of the time; PERAS_SKIP_F2=0 gives it one)", stage)
        ctx.result.history.append((stage, ctx.current_r, False))
        return
    seconds, needed = _stage_seconds(ctx, "block")
    if _skip(ctx, stage, seconds, needed):
        return
    config = replace(ctx.config, block_tokens=_block_tokens(ctx, seconds))
    results = block_reconstruction(
        ctx.student, ctx.teacher, ctx.train, ctx.clock, ctx.clock.deadline_in(seconds), config
    )
    trained = sum(1 for before, after in results if after < before)
    logger.info("%s: %d of %d blocks improved", stage, trained, len(decoder_layers(ctx.student)))
    _keep_if_better(ctx, stage, _evaluate(ctx))


def _latent_allowed(ctx: _Run, extra_bytes_per_weight: float = 0.0) -> bool:
    params = ctx.base.bf16_bytes / 2
    return params <= LATENT_MAX_PARAMS and latent_memory_ok(ctx.student, device_of(ctx.student), extra_bytes_per_weight)


def _stage_config(ctx: _Run) -> TrainConfig:
    """The training settings with the measured evaluation time, which spaces the selection evaluations."""
    return replace(ctx.config, eval_seconds=ctx.eval_seconds)


def _distil(ctx: _Run, deadline: float, cells: bool = False):
    """F3's distillation: scales, norm weights, biases and embeddings train; the codes stay, or with `cells` they
    train as latent weights in cell units (TrainConfig.distil_cells, off unless a config sets it).

    Measured on a CPU from the state after F1b, 2-bit codes in groups of 64, 100 equal steps on the same batches, r on
    120 selection rows. A 360M model (r 1.677 at the start): frozen codes 1.218, and 1.218 again with another batch
    order; latent weights at the rate this stage used before (0.02 of a cell per step) 1.437, with the training loss
    more than doubled within the first 25 steps; latent weights at rates 3, 10 and 30 times lower 1.226, 1.208 (1.207
    with the other batch order) and 1.253. A 0.5B model fine-tuned by a text tournament (2.711 at the start): frozen
    codes 1.914; the former rate 2.719; the rate 10 times lower 1.926. So the former rate lost to frozen codes on
    both models, and the best lower rate was 0.010 ahead on one and 0.012 behind on the other, for 16 bytes per
    weight that a large model does not have."""
    return distil(
        ctx.student,
        ctx.teacher,
        ctx.train,
        ctx.selection,
        ctx.clock,
        deadline,
        _stage_config(ctx),
        latent=cells,
        cells=cells,
        start_r=ctx.current_r,
    )


def _stage_f3(ctx: _Run, stage: str) -> None:
    seconds, needed = _stage_seconds(ctx, "distil")
    if _skip(ctx, stage, seconds, needed):
        return
    cells = ctx.config.distil_cells and _latent_allowed(ctx)
    deadline = ctx.clock.deadline_in(seconds)
    failure = None
    try:
        result = _distil(ctx, deadline, cells)
    except RuntimeError as exc:
        if not cells or not is_out_of_memory(exc):
            raise
        failure = str(exc)
    if failure is not None:
        # the retry runs after the handler, so that the exception's traceback no longer holds the failed attempt's
        # latent weights, gradients and optimiser state
        logger.warning("%s: latent weights do not fit (%s), training with frozen codes", stage, failure)
        gc.collect()
        set_mode(ctx.student, latent=False)
        for param in ctx.student.parameters():
            param.grad = None
        load_state(ctx.student, ctx.result.state, ctx.base)
        _empty_cache(device_of(ctx.student))
        cells = False
        result = _distil(ctx, deadline, cells)
    mode = "cell-unit latent weights" if cells else "frozen codes"
    logger.info("%s: %s, %d steps, %d skipped", stage, mode, result.steps, result.skipped)
    ctx.train_tokens += result.steps * ctx.config.batch_tokens
    _keep_if_better(ctx, stage, result.r)


def _stage_f4(ctx: _Run, stage: str) -> None:
    seconds, needed = _stage_seconds(ctx, "polish")
    if _skip(ctx, stage, seconds, needed):
        return
    result = polish(
        ctx.student,
        ctx.teacher,
        ctx.train,
        ctx.selection,
        ctx.clock,
        ctx.clock.deadline_in(seconds),
        _stage_config(ctx),
        start_r=ctx.current_r,
    )
    logger.info("%s: %d steps, %d skipped", stage, result.steps, result.skipped)
    ctx.train_tokens += result.steps * ctx.config.batch_tokens
    _keep_if_better(ctx, stage, result.r)
