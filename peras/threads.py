"""Thread counts of the numerical libraries from the CPUs this process may use (stdlib only: the supervising parent
imports it before anything loads torch or numpy).

A container limited by a CPU quota (docker's nano_cpus, a cgroup cpu.max or cfs quota) still sees every core of the
host in its affinity mask, and OpenMP, MKL and OpenBLAS would start one thread per host core. The count used here is
the smaller of the affinity mask's size and the quota (whole CPUs, at least 1). Variables the environment already sets
are never changed; when OMP_NUM_THREADS is set to a positive integer, that number is used for the others as well."""

from __future__ import annotations

import os
import sys
from pathlib import Path

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
CGROUP_ROOT = Path("/sys/fs/cgroup")
PROC_CGROUP = Path("/proc/self/cgroup")
CFS_PERIOD_DEFAULT = 100_000.0


def _read(path: Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None


def _positive_int(text: str | None) -> int | None:
    try:
        value = int(str(text).strip())
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def affinity_cpus() -> int:
    """CPUs in this process's affinity mask (os.cpu_count() where there is no mask), at least 1."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _quota(quota: str | None, period: str | None) -> float | None:
    """CPUs of a quota and period in microseconds; None for no limit ("max", -1) or unreadable values."""
    try:
        q = float(quota) if quota is not None else None
        p = float(period) if period is not None else CFS_PERIOD_DEFAULT
    except ValueError:
        return None
    if q is None or q <= 0 or p <= 0 or q == float("inf") or p == float("inf"):
        return None
    return q / p


def _cpu_max(text: str | None) -> float | None:
    """cgroup v2 cpu.max ("max 100000" or "<quota> <period>")."""
    if not text:
        return None
    parts = text.split()
    if parts[0] == "max":
        return None
    return _quota(parts[0], parts[1] if len(parts) > 1 else None)


def _upwards(root: Path, relative: str) -> list[Path]:
    """The cgroup directory of `relative` under `root` and its parents up to `root`: a parent's limit applies too, and
    without a cgroup namespace the path /proc/self/cgroup names may not exist under the container's mount."""
    parts = [part for part in relative.split("/") if part]
    if ".." in parts:
        return [root]
    return [root.joinpath(*parts[:depth]) for depth in range(len(parts), -1, -1)]


def cgroup_dirs(
    controller: str, v1_mounts: tuple[str, ...], root: Path | None = None, proc: Path | None = None
) -> list[tuple[int, Path]]:
    """(cgroup version, directory) of this process's cgroup and every parent up to the mount, for the limits of a
    controller ("cpu", "memory"): the cgroup v2 directories under `root` (default CGROUP_ROOT) for the unified entry
    of `proc` (default PROC_CGROUP), and the cgroup v1 directories under root/<controllers> and root/<each name of
    v1_mounts> for an entry that lists the controller. The deepest directory of each comes first. Without a readable
    `proc`, the mount itself (inside a container with a cgroup namespace it is the container's own cgroup)."""
    root = Path(CGROUP_ROOT if root is None else root)
    text = _read(PROC_CGROUP if proc is None else proc)
    entries = []
    for line in (text or "").splitlines():
        fields = line.split(":", 2)
        if len(fields) == 3:
            entries.append((fields[1], fields[2]))
    if not entries:  # no readable /proc/self/cgroup: look at the mount itself
        entries = [("", "/"), (controller, "/")]
    dirs: list[tuple[int, Path]] = []
    for controllers, relative in entries:
        if controllers == "":
            dirs += [(2, d) for d in _upwards(root, relative)]
        elif controller in controllers.split(","):
            for mount in dict.fromkeys((root / controllers, *(root / name for name in v1_mounts))):
                dirs += [(1, d) for d in _upwards(mount, relative)]
    return dirs


def cgroup_cpus(root: Path | None = None, proc: Path | None = None) -> float | None:
    """The smallest CPU quota (in CPUs) of this process's cgroup and its parents, from cgroup v2 cpu.max or cgroup v1
    cpu.cfs_quota_us / cpu.cfs_period_us, under `root` (default CGROUP_ROOT) for the cgroup that `proc` (default
    PROC_CGROUP) names; None when no quota is set or nothing can be read."""
    limits = []
    for version, d in cgroup_dirs("cpu", ("cpu", "cpu,cpuacct"), root, proc):
        if version == 2:
            limits.append(_cpu_max(_read(d / "cpu.max")))
        else:
            limits.append(_quota(_read(d / "cpu.cfs_quota_us"), _read(d / "cpu.cfs_period_us")))
    found = [limit for limit in limits if limit is not None]
    return min(found) if found else None


def cpu_count(root: Path | None = None, proc: Path | None = None, affinity: int | None = None) -> int:
    """CPUs this process may keep busy: the affinity mask's size, capped by the cgroup quota (whole CPUs, at least
    1)."""
    cpus = affinity_cpus() if affinity is None else max(1, int(affinity))
    quota = cgroup_cpus(root, proc)
    if quota is not None:
        cpus = min(cpus, max(1, int(quota)))
    return cpus


def configure(
    environ=None, root: Path | None = None, proc: Path | None = None, affinity: int | None = None
) -> tuple[int, bool]:
    """Set every unset variable of THREAD_VARIABLES in `environ` (default os.environ) and return (thread count,
    whether the count came from the environment's OMP_NUM_THREADS). Variables already set are left alone."""
    environ = os.environ if environ is None else environ
    given = _positive_int(environ.get("OMP_NUM_THREADS"))
    count = given if given is not None else cpu_count(root, proc, affinity)
    for name in THREAD_VARIABLES:
        if not environ.get(name):
            environ[name] = str(count)
    return count, given is not None


def set_torch_threads(environ=None) -> int | None:
    """torch's intra-op thread count from OMP_NUM_THREADS, once torch is loaded; returns the count set, or None
    (torch not loaded, no usable value, or torch refused)."""
    environ = os.environ if environ is None else environ
    torch = sys.modules.get("torch")
    count = _positive_int(environ.get("OMP_NUM_THREADS"))
    if torch is None or count is None:
        return None
    try:
        torch.set_num_threads(count)
    except (RuntimeError, AttributeError):
        return None
    return count
