"""Atomic publication of the output directory.

The trainer uploads the output directory only when it holds a valid quant_manifest.json whose listed files exist with
exactly the listed sizes (trainer/quant_upload_check.py). The container can be killed at any moment, so an output is
only ever replaced in a way that leaves either the old or the new publication valid: files are staged under dot
names, renamed into place, and the manifest is replaced last.

When a replaced file changes size the old manifest has to go before the new one exists. That stretch is guarded by an
advisory lock (fcntl.flock) on a file next to the output directory, which the supervising parent also takes around
its final check and the kill of the worker, so the kill can never land inside it. A second file, the gate, is held
while waiting for the lock, so a waiter is served before a publisher that comes straight back. Without fcntl there is
no lock.
"""

import json
import logging
import os
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from peras import selfcheck

try:
    import fcntl
except ImportError:
    fcntl = None

logger = logging.getLogger("peras")

MANIFEST_NAME = selfcheck.MANIFEST_NAME
PUBLISHED_MODE = 0o644
TEMP_SUFFIX = ".peras-tmp"
COPY_CHUNK_BYTES = 16 * 1024 * 1024
LOCK_SUFFIX = ".peras-lock"
GATE_SUFFIX = ".peras-gate"
LOCK_POLL_SECONDS = 0.02
PUBLISH_LOCK_SECONDS = 600.0

_holder_pid: int | None = None


class PublishError(RuntimeError):
    """The output directory does not hold a valid publication after publish()."""


class PublicationLock:
    """A held publication lock; fd None means locking is not available here and nothing is held."""

    def __init__(self, fd: int | None):
        self.fd = fd

    def release(self) -> None:
        """Release the lock; calling it again does nothing."""
        global _holder_pid
        fd, self.fd = self.fd, None
        if fd is None:
            return
        _holder_pid = None
        _free(fd)


def lock_path(output_dir: Path) -> Path:
    """The lock file: a dot file beside the output directory, never inside it (it is not part of the output)."""
    output_dir = Path(output_dir)
    return output_dir.parent / f".{output_dir.name}{LOCK_SUFFIX}"


def gate_path(output_dir: Path) -> Path:
    """The gate: a dot file beside the lock file, held by whoever waits for the lock."""
    output_dir = Path(output_dir)
    return output_dir.parent / f".{output_dir.name}{GATE_SUFFIX}"


def _take(path: Path, deadline: float) -> int | None:
    """An open descriptor of path holding an exclusive flock, or None when the flock stays taken until deadline
    (time.monotonic()). Raises OSError when the file cannot be opened or locked."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            left = deadline - time.monotonic()
            if left <= 0:
                os.close(fd)
                return None
            time.sleep(min(LOCK_POLL_SECONDS, left))
        except OSError:
            os.close(fd)
            raise


def _free(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def acquire_lock(output_dir: Path, timeout: float) -> PublicationLock | None:
    """Take the publication lock of output_dir, waiting at most timeout seconds; None when it stays taken.

    The gate is taken first and released once the lock is held, so a process waiting for the lock holds off the
    next publication rather than racing a publisher that releases and retakes the lock at once. Returns a lock
    that holds nothing when the platform has no fcntl or the lock files cannot be used, and None at once when this
    process already holds the lock (waiting for itself would never end)."""
    global _holder_pid
    if fcntl is None:
        return PublicationLock(None)
    if _holder_pid == os.getpid():
        return None
    deadline = time.monotonic() + max(0.0, timeout)
    try:
        gate = _take(gate_path(output_dir), deadline)
        if gate is None:
            return None
        try:
            fd = _take(lock_path(output_dir), deadline)
        finally:
            _free(gate)
    except OSError as exc:
        logger.warning("publication lock unavailable (%s): going on without it", exc)
        return PublicationLock(None)
    if fd is None:
        return None
    _holder_pid = os.getpid()
    return PublicationLock(fd)


@contextmanager
def publication_lock(output_dir: Path, timeout: float) -> Iterator[PublicationLock | None]:
    """acquire_lock as a context: yields the lock (None when it could not be taken in time) and releases it."""
    lock = acquire_lock(output_dir, timeout)
    try:
        yield lock
    finally:
        if lock is not None:
            lock.release()


def _refuse_symlinks(output_dir: Path) -> None:
    for path in (output_dir, output_dir.parent):
        if path.is_symlink():
            raise PublishError(f"{path} is a symlink")


def _clear_directory(directory: Path) -> None:
    """Remove every entry of directory, the manifest first so a half-cleared directory never looks published."""
    manifest = directory / MANIFEST_NAME
    if manifest.is_symlink() or manifest.exists():
        manifest.unlink()
    for entry in directory.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()


def _rename_aside(output_dir: Path) -> None:
    aside = output_dir.parent / f".{output_dir.name}.stale-{os.getpid()}-{int(time.time())}"
    output_dir.rename(aside)
    logger.warning("output dir was not writable: moved it to %s", aside)
    output_dir.mkdir()


def prepare_output_dir(output_dir: Path) -> None:
    """Make output_dir an empty directory this process can write. A stale manifest goes first; if the directory of a
    failed earlier attempt cannot be emptied it is renamed aside inside its parent and recreated."""
    output_dir = Path(output_dir)
    _refuse_symlinks(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    _refuse_symlinks(output_dir)
    if not output_dir.exists():
        output_dir.mkdir()
        return
    if not output_dir.is_dir():
        raise PublishError(f"{output_dir} exists and is not a directory")
    try:
        output_dir.chmod(0o755)
    except OSError:
        pass
    try:
        _clear_directory(output_dir)
    except OSError as exc:
        logger.warning("could not empty %s (%s)", output_dir, exc)
        _rename_aside(output_dir)
    if not os.access(output_dir, os.W_OK | os.X_OK):
        raise PublishError(f"{output_dir} is not writable")


def _valid_name(name: str) -> bool:
    path = PurePosixPath(name)
    return (
        bool(name)
        and not path.is_absolute()
        and ".." not in path.parts
        and "." not in path.parts
        and "\\" not in name
        and path != PurePosixPath(MANIFEST_NAME)
    )


def _manifest_bytes(task_id: str, track: str, sizes: dict[str, int]) -> bytes:
    body = {
        "version": 1,
        "task_id": task_id,
        "track": track,
        "files": [{"name": name, "bytes": size} for name, size in sizes.items()],
    }
    return json.dumps(body, separators=(",", ":")).encode()


def _sizes_of(staged: dict[str, Path]) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for name, source in staged.items():
        if not _valid_name(name):
            raise ValueError(f"invalid published name {name!r}")
        if not Path(source).is_file():
            raise ValueError(f"staged file {source} for {name} is not a regular file")
        sizes[name] = Path(source).stat().st_size
    if not sizes or len(sizes) > selfcheck.MANIFEST_MAX_FILES:
        raise ValueError(f"staged files must number 1 to {selfcheck.MANIFEST_MAX_FILES}, got {len(sizes)}")
    return sizes


def _fsync_path(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(directory: Path) -> None:
    try:
        _fsync_path(directory)
    except OSError:
        logger.debug("directory fsync not possible for %s", directory)


def _stage_one(source: Path, temp: Path) -> None:
    """Put source at temp inside the output directory: rename on the same file system, else copy, then fsync."""
    temp.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(source, temp)
    except OSError:
        with open(source, "rb") as src, open(temp, "wb") as dst:
            shutil.copyfileobj(src, dst, COPY_CHUNK_BYTES)
            dst.flush()
            os.fsync(dst.fileno())
        os.chmod(temp, PUBLISHED_MODE)
        try:
            source.unlink()
        except OSError as exc:
            logger.warning("could not remove staged file %s: %s", source, exc)
        return
    os.chmod(temp, PUBLISHED_MODE)
    _fsync_path(temp)


def _write_manifest(output_dir: Path, payload: bytes) -> None:
    temp = output_dir / f".{MANIFEST_NAME}{TEMP_SUFFIX}"
    with open(temp, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(temp, PUBLISHED_MODE)
    os.replace(temp, output_dir / MANIFEST_NAME)
    _fsync_dir(output_dir)


def _size_changes(output_dir: Path, sizes: dict[str, int]) -> bool:
    """True when a file that will be replaced has a different size, which would invalidate the old manifest."""
    for name, size in sizes.items():
        path = output_dir / name
        if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_size != size)):
            return True
    return False


def _prune(output_dir: Path, keep: set[str]) -> None:
    """Delete every file that the new manifest does not list. Failures are logged: the validator prunes anyway."""
    for path in sorted(output_dir.rglob("*"), reverse=True):
        rel = path.relative_to(output_dir).as_posix()
        if rel in keep or rel == MANIFEST_NAME:
            continue
        try:
            if path.is_dir() and not path.is_symlink():
                if not any(k.startswith(rel + "/") for k in keep):
                    shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink()
        except OSError as exc:
            logger.warning("could not remove %s: %s", path, exc)


def _remove_temps(temps: list[Path]) -> None:
    for temp in temps:
        try:
            temp.unlink()
        except OSError:
            pass


def _replace(output_dir: Path, temps: dict[str, Path], sizes: dict[str, int], payload: bytes) -> None:
    """Move the staged temporaries over the published names, write the manifest, delete what it does not list."""
    if _size_changes(output_dir, sizes):
        (output_dir / MANIFEST_NAME).unlink(missing_ok=True)
    for name, temp in temps.items():
        os.replace(temp, output_dir / name)
    _fsync_dir(output_dir)
    _write_manifest(output_dir, payload)
    _prune(output_dir, set(sizes))


def publish(output_dir: Path, task_id: str, track: str, staged: dict[str, Path], max_bytes: int | None) -> int:
    """Publish the staged files as the task's output and return the total bytes (files plus manifest).

    staged maps a published name to a finished file elsewhere; the files are moved in under temporary names. Then,
    under the publication lock, they replace the published files, the new manifest replaces the old one, and files
    the manifest does not list are deleted. Raises ValueError before touching the directory when the input or the
    size cap is violated, and PublishError when the lock stays taken for PUBLISH_LOCK_SECONDS or the result fails
    the local copy of the validator's check."""
    output_dir = Path(output_dir)
    if track not in selfcheck.TRACKS:
        raise ValueError(f"unknown track {track!r}")
    staged = {name: Path(path) for name, path in staged.items()}
    sizes = _sizes_of(staged)
    payload = _manifest_bytes(task_id, track, sizes)
    total = sum(sizes.values()) + len(payload)
    if max_bytes is not None and total > max_bytes:
        raise ValueError(f"output would be {total} bytes, cap is {max_bytes}")
    _refuse_symlinks(output_dir)

    temps = {
        name: output_dir / PurePosixPath(name).parent / f".{PurePosixPath(name).name}{TEMP_SUFFIX}" for name in sizes
    }
    try:
        for name, temp in temps.items():
            _stage_one(staged[name], temp)
        with publication_lock(output_dir, PUBLISH_LOCK_SECONDS) as lock:
            if lock is None:
                raise PublishError(f"the publication lock {lock_path(output_dir)} stayed taken")
            _replace(output_dir, temps, sizes, payload)
    finally:
        _remove_temps([t for t in temps.values() if t.exists()])
    reason = selfcheck.check_output(output_dir, task_id, track, max_bytes)
    if reason is not None:
        raise PublishError(f"published output failed the check: {reason}")
    return total


def has_valid_output(output_dir: Path, task_id: str, track: str) -> bool:
    """True when output_dir holds a manifest and files that pass the local copy of the validator's check."""
    try:
        return selfcheck.check_output(Path(output_dir), task_id, track, None) is None
    except Exception:
        logger.exception("output check failed unexpectedly")
        return False
