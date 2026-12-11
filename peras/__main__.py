"""Entry point of the container: python -m peras --task-id ... (flags and environment as the trainer sets them).

Exit code 0 whenever a valid output is in place, whatever happened in the pipeline; 1 only when there is none.

The pipeline runs in a forked worker process. The parent (PID 1 in the container) imports nothing heavy, only waits,
and decides the exit code from the output directory, so a hard crash of the worker (SIGSEGV, SIGABRT, or an
out-of-memory kill, which picks the largest process) still exits 0 once a valid output has been published.

The final check and the kill of the worker happen under the publication lock (peras.manifest.acquire_lock), so the
kill never lands while a publication has removed the old manifest and not yet written the new one.

When the worker ends abnormally (killed by a signal, or a non-zero exit status) with more than RELAUNCH_MIN_SECONDS
left before the exit time, the parent forks a new worker on the same clock (the same absolute exit time), at most
MAX_RELAUNCHES times. The new worker's task carries the attempt number; what it learns about the published output
comes from the state file of peras.relaunch. A worker whose CUDA device stopped working after a failed stage ends
itself with relaunch.BROKEN_DEVICE_STATUS for this (peras.cuda_health). When the last worker ended abnormally, no
relaunch follows and no valid output exists, the parent runs the track's publish_fallback (the output written from
the input files alone) in a forked process of its own, which it stops at the exit time.

Before anything loads torch, main sets the thread variables of the numerical libraries from the CPU affinity and the
cgroup quota where the environment does not set them (peras.threads); every worker and process started later inherits
them. It also logs the host's memory, the container's memory limit and the thread variables as the environment gave
them (peras.memory, the "peras-memory start" line).

Unless PERAS_VERBOSE=1 the container's output is quiet (peras.quiet): everything goes to a private log and the parent
alone writes the public lines "trainer start", "training" (when the first worker starts), "training (N min)" every
five minutes, and "done"."""
# ruff: noqa: E402

import os

for _name, _value in (
    ("HF_HUB_OFFLINE", "1"),
    ("TRANSFORMERS_OFFLINE", "1"),
    ("HF_DATASETS_OFFLINE", "1"),
    ("TOKENIZERS_PARALLELISM", "false"),
):
    os.environ[_name] = _value

import logging
import signal
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import replace
from importlib import import_module

from peras import manifest, memory, quiet, relaunch, threads
from peras.clock import (
    Clock,
    arm_watchdog,
)
from peras.contract import (
    Task,
    load_task,
)

logger = logging.getLogger("peras")

PIPELINES = {"fixed": "peras.fixed.pipeline", "freeform": "peras.freeform.pipeline"}
SUPERVISE_ENV = "PERAS_SUPERVISE"
SUPERVISOR_POLL_SECONDS = 1.0
LOCK_DEADLINE_SAFETY_SECONDS = 5.0
SIGTERM_LOCK_SECONDS = 5.0
WATCHDOG_LOCK_SECONDS = 1.0
# A relaunched worker loads the model again (about a minute for a model of a few billion parameters read from the
# local disk), measures r once and needs time for a training stage (fixed track) or a search and an encode (freeform
# track) before it can publish anything better; ten minutes is a third of the shortest task budget (0.5 h).
RELAUNCH_MIN_SECONDS = 600.0
MAX_RELAUNCHES = 2

_exit_locks: list[manifest.PublicationLock] = []
_public: list[quiet.Public] = []  # the public writer of the parent in quiet mode (peras.quiet); empty otherwise


def _beat() -> None:
    """A public heartbeat line when one is due (quiet mode)."""
    for public in _public:
        public.beat()


def _public_line(text: str) -> None:
    for public in _public:
        public.line(text)


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True
    )


def _has_output(task: Task) -> bool:
    try:
        return manifest.has_valid_output(task.output_dir, task.task_id, task.track)
    except Exception:
        logger.exception("the output could not be checked")
        return False


def _exit_code(task: Task) -> int:
    return 0 if _has_output(task) else 1


def _install_sigterm(task: Task, before_exit: Callable[[], None] = lambda: None) -> None:
    """SIGTERM takes the normal exit path: exit 0 when the output is valid, else 1."""

    def handler(signum: int, frame: object) -> None:
        logger.warning("SIGTERM received")
        before_exit()
        logging.shutdown()
        os._exit(_exit_code(task))

    try:
        signal.signal(signal.SIGTERM, handler)
    except ValueError:
        logger.warning("SIGTERM handler could not be installed")


def _run_pipeline(task: Task, clock: Clock, load: Callable[[str], object] = import_module) -> None:
    """Import and run the pipeline of the task's track; the import happens here so one broken track cannot break the
    other. Any failure, including SystemExit and KeyboardInterrupt, is logged and swallowed."""
    try:
        module = load(PIPELINES[task.track])
        threads.set_torch_threads()
        module.run(task, clock)  # type: ignore[attr-defined]
    except BaseException:
        logger.error("pipeline failed:\n%s", traceback.format_exc())


def _valid_and_locked(task: Task) -> bool:
    """For the exit watchdog: True when the output is valid, then keeping the publication lock until the process
    exits so that no publication can begin; False, with the lock released, otherwise or when it is taken."""
    lock = manifest.acquire_lock(task.output_dir, WATCHDOG_LOCK_SECONDS)
    if lock is None:
        return False
    if _has_output(task):
        _exit_locks.append(lock)
        return True
    lock.release()
    return False


def _run_in_process(task: Task, clock: Clock) -> int:
    """Run the pipeline in this process with the SIGTERM handler and the exit-time watchdog; returns the exit code."""
    _install_sigterm(task)
    arm_watchdog(lambda: _valid_and_locked(task), clock)
    _run_pipeline(task, clock)
    code = _exit_code(task)
    logger.info("exiting with %d", code)
    return code


def _worker(task: Task, clock: Clock) -> None:
    """Body of the forked worker; never returns."""
    code = 1
    try:
        code = _run_in_process(task, clock)
    finally:
        logging.shutdown()
        os._exit(code)


def _kill_group(pid: int, alone: bool = True) -> None:
    """SIGKILL the worker's process group: the worker and every process it started that stayed in its group (the
    forked encoder processes of the freeform track, for instance). When there is no such group, the worker alone,
    unless `alone` is False (the worker has been reaped, so its pid may belong to another process). Never raises."""
    try:
        os.killpg(pid, signal.SIGKILL)
        return
    except (ProcessLookupError, PermissionError):
        if not alone:
            return
    try:
        os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _stop(pid: int) -> None:
    """SIGKILL the worker and its process group and reap the worker."""
    _kill_group(pid)
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass


def _lock_timeout(clock: Clock) -> float:
    """Seconds the parent may wait for the publication lock: until a few seconds before the hard deadline."""
    hard_deadline = clock.started + clock.budget
    safety = min(LOCK_DEADLINE_SAFETY_SECONDS, clock.exit_margin / 2)
    return max(0.0, hard_deadline - time.time() - safety)


def _stop_when_published(task: Task, pid: int, timeout: float) -> bool:
    """Under the publication lock, stop the worker if the output is valid; True when it was stopped. When the lock
    is not free within timeout, the check and the kill go ahead without it."""
    with manifest.publication_lock(task.output_dir, timeout) as lock:
        if lock is None:
            logger.warning("publication lock still taken after %.1f s: checking the output without it", timeout)
        if not _has_output(task):
            return False
        logger.warning("exit time reached with a valid output: stopping the worker")
        _stop(pid)
        return True


def _stop_under_lock(task: Task, pid: int | None) -> None:
    """Stop the worker, waiting up to SIGTERM_LOCK_SECONDS for a publication in progress to finish; nothing to do
    when no worker is running (pid None)."""
    if pid is None:
        return
    with manifest.publication_lock(task.output_dir, SIGTERM_LOCK_SECONDS):
        _stop(pid)


def _describe(status: int) -> str:
    if os.WIFSIGNALED(status):
        return f"killed by signal {os.WTERMSIG(status)}"
    if os.WIFEXITED(status) and os.WEXITSTATUS(status) == relaunch.BROKEN_DEVICE_STATUS:
        return f"exit status {relaunch.BROKEN_DEVICE_STATUS} (its CUDA device stopped working)"
    return f"exit status {os.WEXITSTATUS(status) if os.WIFEXITED(status) else status}"


def _own_group(pid: int) -> None:
    """Make the worker `pid` (0: this process) the leader of a process group of its own; called in the child and in
    the parent, so the group exists whichever runs first. A failure leaves the worker in the parent's group."""
    try:
        os.setpgid(pid, 0)
    except OSError:
        pass


def _fork_worker(
    task: Task, clock: Clock, record: Callable[[int], None], body: Callable[[Task, Clock], None] | None = None
) -> int:
    """Fork a worker for the task and pass its pid to `record` while SIGTERM is blocked, so that the parent's SIGTERM
    handler always stops the worker that is running. The worker leads a process group of its own, so that the
    processes it starts end with it (_kill_group). The child restores the default SIGTERM action and the signal mask
    before it runs `body` (default _worker, whose _run_in_process installs its own handler); `body` never returns.
    Raises OSError when fork fails."""
    masked = hasattr(signal, "pthread_sigmask")
    if masked:
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
    try:
        pid = os.fork()
        if pid == 0:
            # a worker never writes a public line: its output is the private log's (peras.quiet)
            for public in _public:
                try:
                    os.close(public.fd)
                except OSError:
                    pass
            _public.clear()
            _own_group(0)
            relaunch.mark_supervised()
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            if masked:
                signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
            (body or _worker)(task, clock)
        _own_group(pid)
        record(pid)
    finally:
        if masked:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
    return pid


def _may_relaunch(clock: Clock, relaunches: int) -> bool:
    """Whether a worker that ended abnormally is started again: fewer than MAX_RELAUNCHES relaunches so far and more
    than RELAUNCH_MIN_SECONDS before the exit time. A refusal is logged."""
    left = clock.remaining()
    if relaunches >= MAX_RELAUNCHES:
        logger.warning("worker not relaunched: %d relaunches already, the limit", relaunches)
        return False
    if left <= RELAUNCH_MIN_SECONDS:
        logger.warning(
            "worker not relaunched: %.0f s left before the exit time, a relaunch needs more than %.0f s",
            left,
            RELAUNCH_MIN_SECONDS,
        )
        return False
    return True


def _fallback_worker(task: Task, clock: Clock, load: Callable[[str], object] = import_module) -> None:
    """Body of the forked fallback process: the track's publish_fallback (the output written from the input files
    alone, without a model), then exit 0 when the output is valid, else 1; never returns."""
    code = 1
    try:
        module = load(PIPELINES[task.track])
        threads.set_torch_threads()
        module.publish_fallback(task, clock)  # type: ignore[attr-defined]
        code = _exit_code(task)
    except BaseException:
        logger.error("file fallback failed:\n%s", traceback.format_exc())
    finally:
        logging.shutdown()
        os._exit(code)


def _publish_fallback(task: Task, clock: Clock, worker: list[int | None]) -> None:
    """After an abnormal end of the last worker without a relaunch and without a valid output: run the track's file
    fallback in a forked process of its own (forked like a worker, recorded in `worker` so that SIGTERM stops it) and
    wait for it until the exit time; then stop it under the publication lock, so that it never runs past the exit time
    and the kill never lands inside a manifest replacement."""
    left = clock.remaining()
    if left <= 0:
        logger.warning("no valid output and no relaunch, and the exit time has passed: no file fallback")
        return
    logger.warning(
        "no valid output and no relaunch: publishing the file fallback in a child process, %.0f s left until the exit "
        "time",
        left,
    )
    try:
        pid = _fork_worker(task, clock, lambda new: worker.__setitem__(0, new), body=_fallback_worker)
    except OSError:
        logger.exception("file fallback failed: fork")
        return
    while True:
        try:
            done, status = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            logger.warning("the file fallback process is gone")
            break
        if done == pid:
            _kill_group(pid, alone=False)
            logger.warning("file fallback ended: %s", "exit status 0" if not status else _describe(status))
            break
        _beat()
        if clock.expired():
            logger.warning("exit time reached during the file fallback: stopping it")
            with manifest.publication_lock(task.output_dir, _lock_timeout(clock)):
                _stop(pid)
            break
        time.sleep(SUPERVISOR_POLL_SECONDS)
    worker[0] = None


def _supervise(task: Task, clock: Clock, pid: int) -> int:
    """Wait for the worker; start it again after an abnormal end while time and the relaunch limit allow (same clock,
    attempt number in the task, halved batches); stop it at the exit time once a valid output exists; return the exit
    code. When the last worker ended abnormally, no relaunch follows and no valid output exists, the track's file
    fallback runs in a child process until the exit time (_publish_fallback). SIGTERM stops whichever worker (or
    fallback process) is running."""
    worker: list[int | None] = [pid]  # the running worker's pid; None between its end and a relaunch
    _install_sigterm(task, before_exit=lambda: _stop_under_lock(task, worker[0]))
    relaunches = 0
    abnormal = False  # the loop ended after an abnormal end of the last worker
    while True:
        try:
            done, status = os.waitpid(worker[0], os.WNOHANG)
        except ChildProcessError:
            logger.warning("the worker process is gone")
            abnormal = True
            break
        if done == worker[0]:
            worker[0] = None
            # processes the worker started in its group (an encoder pool, for instance) must not outlive it: they
            # would hold its memory while a relaunched worker loads the model again
            _kill_group(done, alone=False)
            if not status:
                break
            reason = _describe(status)
            logger.error("worker process ended abnormally: %s", reason)
            abnormal = True
            if not _may_relaunch(clock, relaunches):
                break
            relaunches += 1
            logger.warning(
                "relaunching the worker, attempt %d of %d: the last one ended with %s, %.0f s left until the exit time",
                relaunches,
                MAX_RELAUNCHES,
                reason,
                clock.remaining(),
            )
            try:
                _fork_worker(replace(task, attempt=relaunches), clock, lambda new: worker.__setitem__(0, new))
            except OSError:
                logger.exception("relaunch failed: fork")
                break
            abnormal = False
            continue
        _beat()
        if clock.expired() and _stop_when_published(task, worker[0], _lock_timeout(clock)):
            break
        time.sleep(SUPERVISOR_POLL_SECONDS)
    if abnormal and not _has_output(task):
        _publish_fallback(replace(task, attempt=relaunches), clock, worker)
    code = _exit_code(task)
    logger.info("exiting with %d", code)
    return code


def _should_supervise(supervise: bool | None) -> bool:
    if supervise is not None:
        return supervise
    return hasattr(os, "fork") and os.environ.get(SUPERVISE_ENV, "1") != "0"


def main(argv: list[str] | None = None, supervise: bool | None = None) -> int:
    """Run the task and return the process exit code.

    supervise: run the pipeline in a forked worker (default: where fork exists, unless PERAS_SUPERVISE=0)."""
    if not quiet.verbose():
        _public[:] = [quiet.go_private()]
        _public_line("trainer start")
    try:
        return _main(argv, supervise)
    finally:
        _public_line("done")


def _heartbeat_thread() -> None:
    """Quiet mode without a supervisor: the heartbeats from a daemon thread of this process."""
    import threading

    def beat() -> None:
        while True:
            time.sleep(SUPERVISOR_POLL_SECONDS)
            _beat()

    threading.Thread(target=beat, name="peras-heartbeat", daemon=True).start()


def _main(argv: list[str] | None, supervise: bool | None) -> int:
    _configure_logging()
    given_variables = {name: os.environ.get(name) for name in memory.REPORTED_VARIABLES}
    count, given = threads.configure()
    logger.info(
        "%d threads per numerical library (%s)",
        count,
        "OMP_NUM_THREADS of the environment" if given else "CPU affinity and cgroup quota",
    )
    memory.log_start(given_variables, threads.cpu_count())
    task = load_task(argv)
    clock = Clock(task.hours)
    logger.info(
        "task %s track %s output %s exit margin %.0f s", task.task_id, task.track, task.output_dir, clock.exit_margin
    )
    manifest.prepare_output_dir(task.output_dir)
    relaunch.clear_state(task.scratch_dir)
    if _should_supervise(supervise):
        try:
            pid = _fork_worker(task, clock, lambda pid: None)
        except OSError:
            logger.exception("fork failed: running the pipeline in this process")
        else:
            for public in _public:
                public.training()
            return _supervise(task, clock, pid)
    for public in _public:
        public.training()
    if _public:
        _heartbeat_thread()
    return _run_in_process(task, clock)


if __name__ == "__main__":
    sys.exit(main())
