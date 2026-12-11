"""What a relaunched worker needs to know about the worker before it.

The supervisor (peras/__main__.py) starts the worker again after an abnormal end. The dead worker's memory is gone, so
at every publication the worker records in a small JSON file in the task's scratch directory (never in the output
directory, whose contents the validator checks) the track, the attempt number, what is published and with which score,
and, while a publication is under way, what it is about to publish ("pending"). The file is replaced atomically
(written under a temporary name, then renamed), and a missing or unreadable file reads as None.

Only the standard library is imported here: the supervisor imports this module and must stay light."""

import json
import logging
import math
import os
from pathlib import Path

logger = logging.getLogger("peras")

STATE_NAME = "peras_state.json"
STATE_VERSION = 1


def state_path(scratch_dir: Path) -> Path:
    return Path(scratch_dir) / STATE_NAME


def write_state(
    scratch_dir: Path, track: str, attempt: int, published: dict | None, pending: dict | None = None
) -> bool:
    """Replace the state file atomically; True when written. A failure is logged and never raised, so it cannot turn
    a successful publication into a failed one."""
    path = state_path(scratch_dir)
    body = {"version": STATE_VERSION, "track": track, "attempt": int(attempt), "published": published}
    if pending is not None:
        body["pending"] = pending
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        text = json.dumps(body, indent=1)
        with open(temp, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
        return True
    except (OSError, TypeError, ValueError) as error:
        logger.warning("could not write the state file %s: %s", path, error)
        try:
            temp.unlink()
        except OSError:
            pass
        return False


def read_state(scratch_dir: Path, track: str) -> dict | None:
    """The state file's content when it exists, parses as a JSON object of this version and names this track; None
    otherwise (logged)."""
    path = state_path(scratch_dir)
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.info("no state file at %s", path)
        return None
    except (OSError, ValueError) as error:
        logger.warning("state file %s unreadable: %s", path, error)
        return None
    if not isinstance(body, dict) or body.get("version") != STATE_VERSION or body.get("track") != track:
        logger.warning("state file %s is not a %s state of version %d: ignored", path, track, STATE_VERSION)
        return None
    return body


def clear_state(scratch_dir: Path) -> None:
    """Remove the state file (a fresh run must not read one left by an earlier run in the same scratch directory)."""
    try:
        state_path(scratch_dir).unlink()
    except FileNotFoundError:
        pass
    except OSError as error:
        logger.warning("could not remove the state file: %s", error)


def entry(body: dict | None, key: str) -> dict | None:
    """body[key] when it is a JSON object, else None."""
    value = body.get(key) if isinstance(body, dict) else None
    return value if isinstance(value, dict) else None


def number(record: dict | None, key: str) -> float | None:
    """record[key] as a float when it is a number other than NaN (infinities allowed), else None."""
    value = record.get(key) if isinstance(record, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(value):
        return None
    return float(value)


def halved(tokens: int, attempt: int, minimum: int) -> int:
    """Batch tokens of a relaunched worker: halved once per attempt, never under `minimum` (nor raised to it)."""
    if attempt <= 0:
        return int(tokens)
    return int(max(min(tokens, minimum), tokens >> attempt))


# A worker that finds its CUDA device unusable after a failed stage ends itself with this status (peras.cuda_health), so
# that the supervisor starts a fresh process under its usual rules; 75 is EX_TEMPFAIL of sysexits.h.
BROKEN_DEVICE_STATUS = 75

_supervised_pid: int | None = None


def mark_supervised() -> None:
    """Called in a worker forked by the supervisor: this process (not a process it forks) may end itself for a
    relaunch."""
    global _supervised_pid
    _supervised_pid = os.getpid()


def supervised() -> bool:
    """True in a worker forked by the supervisor, False in the in-process path and in processes the worker forks."""
    return _supervised_pid is not None and _supervised_pid == os.getpid()
