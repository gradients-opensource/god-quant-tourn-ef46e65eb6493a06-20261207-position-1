"""Quiet public output: the container's stdout and stderr reach the validator's Loki, which anyone can read in its
public Grafana (docs/miner.md: "Grafana ... Filter by the task_id and your hotkey"), so every detail logged there
(stages, alphas, r, byte counts, timings) is readable by every other miner. The image boss repository of 16 Nov 2026
(5GLM, comfytrain/g56_newfam.py) writes only heartbeats there ("trainer start", "training", "training (5 min)", ...,
"done", one every 300 s) and everything else to a private file; DODI asked for the same on 22 Nov 2026.

Unless PERAS_VERBOSE=1, the entry point (peras.__main__) calls go_private before anything else is written: file
descriptors 1 and 2 of the process are pointed at the private log (PERAS_LOG_FILE, else peras.log under the default
scratch root), so the forked workers, the decoder and encoder processes, Python's logging and warnings, progress bars
and any C library's output all land there and nothing else reaches the container's output. The public lines are
written to a duplicate of the original stdout, by the parent process only. The validator reads nothing of a training
container's output but its last error line on a non-zero exit (G.O.D trainer/runtime.py, extract_container_error),
for its own record. When the private file cannot be opened the details go to /dev/null: quiet either way.
PERAS_VERBOSE=1 (the tests, the GPU kit) leaves the output as it was."""

from __future__ import annotations

import os
import time
from pathlib import Path

VERBOSE_ENV = "PERAS_VERBOSE"
LOG_FILE_ENV = "PERAS_LOG_FILE"
LOG_NAME = "peras.log"
# contract.DEFAULT_SCRATCH_ROOT, not imported so that this module imports nothing of peras
DEFAULT_LOG_DIR = "/tmp/peras"
BEAT_SECONDS = 300.0
LINES = ("trainer start", "training", "done")  # with "training (N min)" the only public lines


def verbose() -> bool:
    """Whether the process keeps its whole output on stdout and stderr (PERAS_VERBOSE=1)."""
    return os.environ.get(VERBOSE_ENV, "0") == "1"


def log_path() -> Path:
    """The private log: PERAS_LOG_FILE, else peras.log under the default scratch root."""
    return Path(os.environ.get(LOG_FILE_ENV) or Path(DEFAULT_LOG_DIR) / LOG_NAME)


class Public:
    """The public lines, written to `fd` (a duplicate of the original stdout); never raises."""

    def __init__(self, fd: int, clock=time.time) -> None:
        self.fd, self.clock = fd, clock
        self.training_since: float | None = None
        self.last_beat = 0.0

    def line(self, text: str) -> None:
        try:
            os.write(self.fd, (text + "\n").encode())
        except OSError:
            pass

    def training(self) -> None:
        """The 'training' line, once; the heartbeats count from here."""
        if self.training_since is None:
            self.training_since = self.last_beat = self.clock()
            self.line("training")

    def beat(self) -> None:
        """'training (N min)' once BEAT_SECONDS have passed since the last line, N whole minutes since 'training'."""
        if self.training_since is None:
            return
        now = self.clock()
        if now - self.last_beat >= BEAT_SECONDS:
            self.last_beat = now
            self.line(f"training ({(now - self.training_since) / 60:.0f} min)")


def go_private(path: Path | None = None) -> Public:
    """Point file descriptors 1 and 2 at the private log (appended; /dev/null when it cannot be opened) and return the
    Public writer on a duplicate of the original stdout. Python's sys.stdout and sys.stderr are flushed first and keep
    writing to descriptors 1 and 2, so they follow."""
    import sys

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError, AttributeError):
            pass
    public_fd = os.dup(1)
    path = path or log_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        private = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    except OSError:
        private = os.open(os.devnull, os.O_WRONLY)
    os.dup2(private, 1)
    os.dup2(private, 2)
    os.close(private)
    return Public(public_fd)
