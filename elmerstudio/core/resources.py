"""Runtime memory headroom for compute jobs, in bytes unless stated otherwise."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
import re
import sys

import psutil

MIB = 1024**2
DEFAULT_RESERVE_MIB = 512


@dataclass(frozen=True)
class MemoryBudget:
    mode: str
    limit_mib: int
    reserve_mib: int = 0
    physical_bytes: int | None = None
    available_bytes: int | None = None
    process_rss_bytes: int | None = None
    constraints: tuple[tuple[str, int], ...] = ()
    limiting_source: str = "Manual override"

    def metadata(self):
        return asdict(self)


def _unescape_mount_path(value):
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)


def _cgroup_headroom(proc=Path("/proc/self")):
    # A parent shared with other processes can bind before the leaf does.
    try:
        memberships = dict((controllers, PurePosixPath(path)) for _, controllers, path in
                           (line.split(":", 2) for line in (proc / "cgroup").read_text().splitlines()))
        mounts = (proc / "mountinfo").read_text().splitlines()
    except (OSError, ValueError):
        return ()
    headroom = {}
    for line in mounts:
        prefix, sep, suffix = line.partition(" - ")
        fields, fs = prefix.split(), suffix.split()
        if not sep or len(fields) < 5 or len(fs) < 3:
            continue
        if fs[0] == "cgroup2":
            member = memberships.get("")
            names = "memory.max", "memory.current"
        elif fs[0] == "cgroup" and "memory" in fs[2].split(","):
            member = next((p for names, p in memberships.items() if "memory" in names.split(",")), None)
            names = "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        mount = Path(_unescape_mount_path(fields[4]))
        root = PurePosixPath(_unescape_mount_path(fields[3]))
        if member is None or not member.is_absolute() or ".." in member.parts:
            continue
        if member.is_relative_to(root):
            relative = member.relative_to(root)
        elif member == PurePosixPath("/"):
            relative = Path(".")  # cgroup namespace with the mount exposing its root
        else:
            continue
        group = mount / relative
        for path in (group, *group.parents):
            if not path.is_relative_to(mount):
                break
            try:
                limit = int((path / names[0]).read_text())
                if not 0 <= limit < 2**60:  # v1 unlimited sentinel, near LONG_MAX
                    continue
                used = int((path / names[1]).read_text())
            except (OSError, ValueError):
                continue
            label = f"Linux {'cgroup v2' if fs[0] == 'cgroup2' else 'cgroup v1'} ({path.relative_to(mount).as_posix()})"
            headroom[label] = max(0, limit - used)
    return tuple(headroom.items())


def _address_space_headroom(process):
    try:
        import resource
        soft, _ = resource.getrlimit(resource.RLIMIT_AS)
        if soft != resource.RLIM_INFINITY and process is not None:
            return max(0, soft - process.vms)
    except (ImportError, AttributeError, OSError, ValueError):
        pass
    return None


def memory_budget(*, manual_mib=None, reserve_mib=DEFAULT_RESERVE_MIB):
    """Size additional working allocations using current free headroom and a safety reserve.

    Available RAM already accounts for existing process memory. Only an address-space limit
    uses the process's virtual size directly. Swap is excluded. A manual limit is exact.
    """
    if manual_mib is not None:
        if manual_mib < 1:
            raise ValueError("Manual memory limit must be at least 1 MiB.")
        return MemoryBudget("manual", manual_mib)
    if type(reserve_mib) is not int or reserve_mib < 0:
        raise ValueError("Automatic memory reserve must be a nonnegative integer in MiB.")
    try:
        ram = psutil.virtual_memory()
    except (OSError, NotImplementedError, psutil.Error) as exc:
        raise ValueError("Available system memory could not be measured. Set a manual memory limit.") from exc
    try:
        process = psutil.Process().memory_info()
    except (OSError, NotImplementedError, psutil.Error):
        process = None
    constraints = [("Available system RAM", min(ram.total, ram.available))]
    if sys.platform.startswith("linux"):
        constraints.extend(_cgroup_headroom())
    address_space = _address_space_headroom(process)
    if address_space is not None:
        constraints.append(("Process address-space limit", address_space))
    source, available = min(constraints, key=lambda entry: entry[1])
    # Leave room for the OS, GUI and competing jobs that grow after the sample.
    reserve = max(reserve_mib, (available + 10*MIB - 1) // (10*MIB))
    limit = max(0, available // MIB - reserve)
    return MemoryBudget("automatic", limit, reserve, ram.total, ram.available,
                        process.rss if process is not None else None, tuple(constraints), source)
