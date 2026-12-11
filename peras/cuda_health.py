"""Whether the CUDA device still works after a stage failed on it.

Some CUDA errors leave the process unable to use the GPU at all: a device-side assertion, an unspecified launch
failure, an illegal memory access, a failed cuBLAS or cuDNN execution, a lost device. Every later stage would then fail
at its first GPU call and the worker would end normally with the rest of the budget lost, although a fresh process
would work. So after a stage has failed with anything but out-of-memory while the process uses CUDA, the stage
wrappers of both tracks call exit_if_broken once their failure handler has ended (so that the exception's traceback no
longer holds the failed frames and their tensors): it runs a small computation that must synchronise with every
visible device, and when that raises anything but out-of-memory (the probe's own allocation failing on a full
device that still answers), a worker under the supervisor waits until no publication is in progress (the
publication lock), flushes the logs and ends with relaunch.BROKEN_DEVICE_STATUS; the supervisor then relaunches it under
its usual rules. On a CPU, after out-of-memory, and in the in-process path (no supervisor) nothing changes."""

from __future__ import annotations

import gc
import logging
import os
import sys
import time
from pathlib import Path

import torch

from peras import manifest, relaunch

logger = logging.getLogger("peras")

PROBE_SIZE = 64
LOCK_SECONDS = 120.0
LOCK_POLL_SECONDS = 0.05

_exit = os._exit  # replaced in tests


def is_out_of_memory(exc: BaseException) -> bool:
    """Whether an exception is an out-of-memory error of any device (also cuBLAS failing to allocate its workspace)."""
    text = str(exc).lower()
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in text or "alloc_failed" in text


def cuda_in_use() -> bool:
    """True when this process has initialised CUDA (only then can a failure have broken its context)."""
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_initialized())
    except Exception:
        return False


def needs_probe(exc: BaseException) -> bool:
    """Whether a stage's failure calls for a probe of the device: the process uses CUDA and the error is not
    out-of-memory (that keeps its own handling)."""
    return not is_out_of_memory(exc) and cuda_in_use()


def probe() -> None:
    """A cuBLAS matrix product on every visible CUDA device, its sum copied to the host and the device synchronised;
    raises when a device cannot run it or returns a wrong value."""
    expected = float(PROBE_SIZE**3)
    for index in range(torch.cuda.device_count()):
        device = torch.device("cuda", index)
        ones = torch.ones((PROBE_SIZE, PROBE_SIZE), device=device)
        value = float((ones @ ones).sum().item())
        torch.cuda.synchronize(device)
        del ones
        if value != expected:
            raise RuntimeError(f"the probe on {device} returned {value}, expected {expected}")


def exit_if_broken(output_dir: Path, stage: str) -> None:
    """In a worker under the supervisor, probe the device after `stage` failed; when the probe raises, log why and end
    the process with relaunch.BROKEN_DEVICE_STATUS outside any publication. Call it after the failure handler has
    ended. Does nothing in the in-process path; returns when the device still works."""
    if not relaunch.supervised():
        return
    gc.collect()  # what the failed frames still referenced, before the probe allocates
    reason = None
    try:
        probe()
    except Exception as exc:
        if is_out_of_memory(exc):
            # the probe's own allocation failed: the device answered, it is only full
            logger.warning("%s: the CUDA probe ran out of memory (%s): the device answers, going on", stage, exc)
            return
        reason = f"{type(exc).__name__}: {exc}"
    if reason is None:
        logger.info("%s: the CUDA device still works after the failure, going on", stage)
        return
    logger.error(
        "%s: the CUDA device no longer works (%s): ending the worker with exit status %d so that a fresh process "
        "takes over",
        stage,
        reason,
        relaunch.BROKEN_DEVICE_STATUS,
    )
    _end(Path(output_dir))


def _wait_for_publications(output_dir: Path, timeout: float) -> manifest.PublicationLock | None:
    """The publication lock, so that no publication is in progress; None when it stays taken for `timeout` seconds.
    acquire_lock returns None at once while another thread of this process holds the lock, so that case is polled."""
    deadline = time.monotonic() + timeout
    while True:
        lock = manifest.acquire_lock(output_dir, max(0.0, deadline - time.monotonic()))
        if lock is not None or time.monotonic() >= deadline:
            return lock
        time.sleep(LOCK_POLL_SECONDS)


def _end(output_dir: Path) -> None:
    """Hold the publication lock (released by the kernel when the process ends), flush the logs, exit."""
    lock = _wait_for_publications(output_dir, LOCK_SECONDS)
    if lock is None:
        logger.warning("the publication lock stayed taken for %.0f s: ending without it", LOCK_SECONDS)
    logging.shutdown()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError, AttributeError):
            pass
    _exit(relaunch.BROKEN_DEVICE_STATUS)
