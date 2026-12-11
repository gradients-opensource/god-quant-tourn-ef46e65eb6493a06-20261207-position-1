"""Wall-clock budget. The trainer kills the container hours x 3600 s after its start and then checks and uploads the
output outside that budget (trainer/runtime.py), and every publication is atomic, so the exit time keeps only a short
flat margin: enough that no stage is still writing when the kill comes."""

import logging
import os
import threading
import time
from collections.abc import Callable

logger = logging.getLogger("peras")

_IMPORTED_AT = time.time()

EXIT_MARGIN_SECONDS = 60.0
MAX_EXIT_MARGIN_FRACTION = 0.20
WATCHDOG_POLL_SECONDS = 2.0


class Clock:
    """Budget of hours x 3600 s from container start, minus exit_margin."""

    def __init__(self, hours: float, started: float | None = None):
        self.started = _IMPORTED_AT if started is None else float(started)
        self.budget = max(1.0, float(hours) * 3600.0)
        self.exit_margin = min(EXIT_MARGIN_SECONDS, MAX_EXIT_MARGIN_FRACTION * self.budget)

    @property
    def exit_time(self) -> float:
        """Absolute time by which the process should have published its final output and exited."""
        return self.started + self.budget - self.exit_margin

    def elapsed(self) -> float:
        """Seconds since the container started."""
        return time.time() - self.started

    def remaining(self) -> float:
        """Seconds until the exit time; negative once it has passed."""
        return self.exit_time - time.time()

    def deadline_in(self, seconds: float) -> float:
        """Absolute time `seconds` from now, capped by the exit time."""
        return min(time.time() + seconds, self.exit_time)

    def expired(self, deadline: float | None = None) -> bool:
        """True when `deadline` (default the exit time) has passed."""
        limit = self.exit_time if deadline is None else min(deadline, self.exit_time)
        return time.time() >= limit


def arm_watchdog(has_valid_output: Callable[[], bool], clock: Clock) -> threading.Thread:
    """Start a daemon thread that ends the process with status 0 once the exit time has passed and a valid output
    exists. It never exits non-zero and never exits while the output is not valid."""

    def watch() -> None:
        while True:
            time.sleep(WATCHDOG_POLL_SECONDS)
            if not clock.expired():
                continue
            try:
                valid = has_valid_output()
            except Exception:
                logger.exception("watchdog could not check the output")
                continue
            if valid:
                logger.warning("exit time reached with a valid output: exiting")
                logging.shutdown()
                os._exit(0)

    thread = threading.Thread(target=watch, name="peras-watchdog", daemon=True)
    thread.start()
    return thread
