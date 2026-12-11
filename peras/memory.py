"""Host memory as this process may use it: the container's memory limit, what is in use, what is still available, the
peak (stdlib only: the supervising parent imports it before anything loads torch).

Inside a docker container os.sysconf still reports the host's physical memory, while the trainer gives every job a
memory limit of its share of the host (trainer/host_resources.py: mem_limit). The limit used here is the smallest of
the host's physical memory and every memory limit of this process's cgroup and its parents (cgroup v2 memory.max,
where "max" means none; cgroup v1 memory.limit_in_bytes, where a number of 2^62 or more means none), found the way
peras.threads finds the CPU quota.

In use: cgroup v2 memory.current, cgroup v1 memory.usage_in_bytes. Both count the file cache, which the kernel
reclaims before it kills anything (and reading a 16 GB model fills it), so the reclaimable part (memory.stat
inactive_file on v2, total_inactive_file on v1) is taken off, as docker stats does. Available: the smaller of the
host's available memory and, for every cgroup with a limit, that limit minus its use so counted. Peak: v2 memory.peak
where the kernel has it, v1 memory.max_usage_in_bytes (both with the file cache).

Two log lines report it: one at the start of the container and one at the end of every stage of both tracks. Their
prefixes and keys are kept stable so that a run's log can be read with grep."""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from peras import threads

logger = logging.getLogger("peras")

PROC_MEMINFO = Path("/proc/meminfo")
V1_MOUNTS = ("memory",)
V1_UNLIMITED = 1 << 62
START_PREFIX = "peras-memory start"
STAGE_PREFIX = "peras-memory stage"
# the validator's six thread variables (trainer/host_resources.py THREAD_ENV_VARS) and the ones peras.threads sets
REPORTED_VARIABLES = tuple(dict.fromkeys(threads.THREAD_VARIABLES + ("NUMEXPR_MAX_THREADS", "RAYON_NUM_THREADS")))


@dataclass(frozen=True)
class Reading:
    """One reading of the memory this process may use, in bytes. None: not known (no cgroup file to read)."""

    host_bytes: int  # physical memory of the host, 0 when it cannot be read
    host_available_bytes: int  # the host's available memory (MemAvailable)
    limit_bytes: int | None  # the smallest cgroup memory limit; None when no limit is set
    used_bytes: int | None  # use of this process's cgroup without the reclaimable file cache
    peak_bytes: int | None  # peak use of this process's cgroup (file cache included)
    headroom_bytes: int | None  # the smallest limit minus use over the cgroups that have a limit

    @property
    def total_bytes(self) -> int:
        """Memory this process may fill: the host's physical memory capped by the container's limit (0 unknown)."""
        if self.limit_bytes is None:
            return self.host_bytes
        return min(self.host_bytes, self.limit_bytes) if self.host_bytes > 0 else self.limit_bytes

    @property
    def available_bytes(self) -> int:
        """Memory still free for this process: the host's available memory capped by the cgroups' headroom."""
        if self.headroom_bytes is None:
            return self.host_available_bytes
        return max(0, min(self.host_available_bytes, self.headroom_bytes))


def _read(path: Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None


def _number(text: str | None) -> int | None:
    """A non-negative integer of a cgroup file, None for "max", empty or unreadable text."""
    try:
        value = int(str(text).strip())
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _stat(path: Path, key: str) -> int:
    """The value of `key` in a memory.stat file (0 when it is missing or unreadable)."""
    for line in (_read(path) or "").splitlines():
        name, _, value = line.partition(" ")
        if name == key:
            return _number(value) or 0
    return 0


def _limit(version: int, directory: Path) -> int | None:
    if version == 2:
        return _number(_read(directory / "memory.max"))  # "max" reads as None
    value = _number(_read(directory / "memory.limit_in_bytes"))
    return value if value is not None and value < V1_UNLIMITED else None


def _used(version: int, directory: Path) -> int | None:
    """Use of a cgroup minus its reclaimable file cache; None when its usage file cannot be read."""
    if version == 2:
        current = _number(_read(directory / "memory.current"))
        cache = _stat(directory / "memory.stat", "inactive_file")
    else:
        current = _number(_read(directory / "memory.usage_in_bytes"))
        cache = _stat(directory / "memory.stat", "total_inactive_file")
    return None if current is None else max(0, current - cache)


def _peak(version: int, directory: Path) -> int | None:
    name = "memory.peak" if version == 2 else "memory.max_usage_in_bytes"
    return _number(_read(directory / name))


def _meminfo(path: Path, key: str) -> int | None:
    """A /proc/meminfo value in bytes (the file gives kB), None when missing."""
    for line in (_read(path) or "").splitlines():
        name, _, rest = line.partition(":")
        if name == key:
            fields = rest.split()
            value = _number(fields[0]) if fields else None
            return None if value is None else value * 1024
    return None


def _sysconf_bytes(pages: str) -> int | None:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf(pages))
    except (ValueError, OSError, AttributeError):
        return None


def host_bytes(meminfo: Path | None = None) -> int:
    """Physical memory of the host (MemTotal, else os.sysconf), 0 when neither can be read. Inside a container both
    report the host, not the container's limit."""
    total = _meminfo(PROC_MEMINFO if meminfo is None else meminfo, "MemTotal")
    if total is None:
        total = _sysconf_bytes("SC_PHYS_PAGES")
    return total or 0


def host_available_bytes(meminfo: Path | None = None) -> int:
    """The host's available memory: MemAvailable, else the free pages of os.sysconf, else half the physical memory."""
    available = _meminfo(PROC_MEMINFO if meminfo is None else meminfo, "MemAvailable")
    if available is None:
        available = _sysconf_bytes("SC_AVPHYS_PAGES")
    if available is None:
        available = host_bytes(meminfo) // 2
    return available


def read(root: Path | None = None, proc: Path | None = None, meminfo: Path | None = None) -> Reading:
    """Read the memory of this process's container: cgroup files under `root` (default /sys/fs/cgroup) for the cgroup
    that `proc` (default /proc/self/cgroup) names, host figures from `meminfo` (default /proc/meminfo). Never raises;
    what cannot be read counts as no limit."""
    dirs = threads.cgroup_dirs("memory", V1_MOUNTS, root, proc)
    own_used = own_peak = None
    for version, directory in dirs:  # the deepest readable cgroup is this process's own
        used = _used(version, directory)
        if used is not None:
            own_used, own_peak = used, _peak(version, directory)
            break
    limit = headroom = None
    for version, directory in dirs:
        value = _limit(version, directory)
        if value is None:
            continue
        limit = value if limit is None else min(limit, value)
        used = _used(version, directory)
        used = own_used if used is None else used
        if used is not None:
            room = max(0, value - used)
            headroom = room if headroom is None else min(headroom, room)
    return Reading(
        host_bytes=host_bytes(meminfo),
        host_available_bytes=host_available_bytes(meminfo),
        limit_bytes=limit,
        used_bytes=own_used,
        peak_bytes=own_peak,
        headroom_bytes=headroom,
    )


def total_bytes() -> int:
    """Memory this process may fill (Reading.total_bytes): the host's physical memory capped by the container's
    limit; 0 when nothing can be read."""
    return read().total_bytes


def available_bytes() -> int:
    """Memory still free for this process (Reading.available_bytes)."""
    return read().available_bytes


def _value(number: int | None) -> str:
    return "none" if number is None else str(int(number))


def _process_peaks() -> tuple[int | None, int | None]:
    """Peak resident memory of this process and of its largest waited-for child, in bytes (getrusage; kB on Linux,
    bytes on macOS); None where the platform has no getrusage."""
    try:
        import resource
    except ImportError:
        return None, None
    unit = 1 if sys.platform == "darwin" else 1024
    peaks = []
    for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN):
        try:
            peaks.append(int(resource.getrusage(who).ru_maxrss) * unit)
        except (OSError, ValueError):
            peaks.append(None)
    return peaks[0], peaks[1]


def start_line(reading: Reading, cpus: int, environment: dict[str, str | None]) -> str:
    """The start line: host memory, the container's limit, the memory this process may fill, the CPUs it may use
    and the thread variables as the environment gave them (before peras.threads set the missing ones)."""
    variables = " ".join(f"{name}={environment.get(name) or 'unset'}" for name in REPORTED_VARIABLES)
    return (
        f"{START_PREFIX} host_bytes={reading.host_bytes} limit_bytes={_value(reading.limit_bytes)} "
        f"total_bytes={reading.total_bytes} available_bytes={reading.available_bytes} cpus={cpus} {variables}"
    )


def stage_line(track: str, stage: str, status: str, reading: Reading) -> str:
    """The line at the end of a stage: the cgroup's use and peak, what is still available, the limit, and the peak
    resident memory of this process and of its children."""
    own, children = _process_peaks()
    return (
        f"{STAGE_PREFIX} track={track} stage={stage.replace(' ', '-')} status={status} "
        f"used_bytes={_value(reading.used_bytes)} peak_bytes={_value(reading.peak_bytes)} "
        f"available_bytes={reading.available_bytes} limit_bytes={_value(reading.limit_bytes)} "
        f"process_peak_bytes={_value(own)} children_peak_bytes={_value(children)}"
    )


def log_start(environment: dict[str, str | None], cpus: int) -> None:
    """Log the start line; never raises."""
    try:
        logger.info(start_line(read(), cpus, environment))
    except Exception:  # a log line must never stop the run
        logger.warning("memory start line failed", exc_info=True)


def log_stage(track: str, stage: str, status: str = "done") -> None:
    """Log the line at the end of a stage; never raises."""
    try:
        logger.info(stage_line(track, stage, status, read()))
    except Exception:  # a log line must never stop the run
        logger.warning("memory stage line failed", exc_info=True)
