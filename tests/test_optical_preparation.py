"""Source and packaged native backend preparation."""
from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import sys

import pytest

from elmerstudio.core import optical_native as native
from elmerstudio.core.optical_smoke import run


def test_source_recovers_invalid_cache_and_coordinates_builders(tmp_path, monkeypatch):
    if not shutil.which(os.environ.get("CXX", "g++")):
        pytest.skip("GCC/OpenMP compiler unavailable")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    target = native.library_path()
    target.parent.mkdir(parents=True)
    target.write_bytes(b"an incomplete previous build")
    events = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        requests = [pool.submit(native.prepare, progress=events.append) for _ in range(2)]
        for request in requests:
            assert request.result().optical_run is not None
    assert sum("Compiling local" in event for event in events) == 1
    first = target.stat().st_mtime_ns
    assert run()["ok"]
    assert target.stat().st_mtime_ns == first


def test_source_missing_compiler_frozen_missing_library_and_cancel(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("CXX", str(tmp_path / "absent"))
    with pytest.raises(RuntimeError, match="No C\\+\\+ compiler found"):
        native.prepare()
    with pytest.raises(InterruptedError):
        native.prepare(cancel=lambda: True)
    assert not native.library_path().exists()
    target = native.library_path()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(native, "library_path", lambda: target)
    with pytest.raises(RuntimeError, match="package integrity"):
        native.prepare()
