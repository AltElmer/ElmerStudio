"""Elmer Studio's own solver packages (core/solvers.py): pins, SHA-256 checks, installs, and Elmer discovery order."""
import hashlib
import io
import json
import os
import sys
import tarfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from elmerstudio.core import elmer as E  # noqa: E402
from elmerstudio.core import solvers as S  # noqa: E402

EXE = ".exe" if os.name == "nt" else ""


def _tar(members: dict) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mode = 0o755
            t.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """A pinned package 'fake' whose archive sits in a bundle folder; data goes to tmp_path/data."""
    blob = _tar({"fake-pkg/bin/ElmerSolver" + EXE: b"x", "fake-pkg/share/elmersolver/lib/StatCurrentSolve.dll": b"y"})
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "fake.tar.gz").write_bytes(blob)
    plat = S.platform_key()
    pkg = {"title": "Fake", "version": "1.0", "build": "b1", "url": "https://example.invalid/",
           "check": ["bin/ElmerSolver" + EXE],
           "platforms": {plat: {"file": "fake.tar.gz", "size": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}}}
    monkeypatch.setitem(S.PACKAGES, "fake", pkg)
    monkeypatch.setenv("ELMERSTUDIO_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("ELMERSTUDIO_BUNDLE", str(bundle))
    return pkg, bundle, blob


def test_every_pin_is_complete():
    for name, pkg in S.PACKAGES.items():
        assert pkg["platforms"], name
        for plat, p in pkg["platforms"].items():
            assert len(p["sha256"]) == 64 and int(p["sha256"], 16) >= 0, (name, plat)
            assert p["size"] > 0 and p["file"]
    # the release platforms of Elmer Studio, each with a pinned Elmer (Intel Macs: once elmer-portable has released)
    for plat in ("windows-x64", "windows-arm64", "linux-x86_64", "linux-aarch64", "macos-arm64"):
        assert plat in S.PACKAGES["elmer"]["platforms"]


def test_install_from_bundle_writes_marker(fake):
    root = S.install("fake", allow_download=False)
    assert os.path.isfile(os.path.join(root, "bin", "ElmerSolver" + EXE))
    mark = json.loads(open(os.path.join(os.path.dirname(root), S.MARKER), encoding="utf-8").read())
    assert mark["source"] == "bundled" and mark["sha256"] == fake[0]["platforms"][S.platform_key()]["sha256"]
    assert S.install("fake", allow_download=False) == root          # second call: already installed
    assert not [f for f in os.listdir(os.path.dirname(os.path.dirname(root))) if f.startswith(".install-")]


def test_tampered_bundle_is_refused(fake):
    _pkg, bundle, blob = fake
    bad = bytearray(blob)
    bad[-5] ^= 0xFF                                                  # same size, different content
    (bundle / "fake.tar.gz").write_bytes(bytes(bad))
    with pytest.raises(S.SolverError, match="SHA-256"):
        S.install("fake", allow_download=False)
    assert S.installed(S.pin("fake")) is None


def test_new_pin_is_not_mistaken_for_the_old_install(fake, monkeypatch):
    S.install("fake", allow_download=False)
    plat = S.platform_key()
    monkeypatch.setitem(fake[0]["platforms"][plat], "sha256", "0" * 64)
    assert S.installed(S.pin("fake")) is None


def test_archive_leaving_the_folder_is_refused(fake):
    pkg, bundle, _ = fake
    blob = _tar({"../evil" + EXE: b"x", "fake-pkg/bin/ElmerSolver" + EXE: b"x"})
    (bundle / "fake.tar.gz").write_bytes(blob)
    plat = S.platform_key()
    pkg["platforms"][plat].update(size=len(blob), sha256=hashlib.sha256(blob).hexdigest())
    with pytest.raises((S.SolverError, tarfile.TarError)):
        S.install("fake", allow_download=False)
    assert not os.path.exists(os.path.join(os.environ["ELMERSTUDIO_DATA"], "solvers", "fake", "evil" + EXE))


def test_no_bundle_and_no_download_is_a_clear_error(fake):
    os.remove(fake[1] / "fake.tar.gz")
    root, why = S.ensure("fake", allow_download=False)
    assert root is None and "not installed" in why


def test_download_is_checked(fake, monkeypatch):
    monkeypatch.delenv("ELMERSTUDIO_OFFLINE", raising=False)
    pkg, bundle, blob = fake
    os.remove(bundle / "fake.tar.gz")

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(S.urllib.request, "urlopen", lambda req, timeout=0: Resp(blob))
    seen = []
    root = S.install("fake", progress=lambda d, t: seen.append((d, t)))
    assert os.path.isfile(os.path.join(root, "bin", "ElmerSolver" + EXE)) and seen[-1] == (len(blob), len(blob))
    mark = json.loads(open(os.path.join(os.path.dirname(root), S.MARKER), encoding="utf-8").read())
    assert mark["source"] == "download"
    # a server sending something else is refused
    plat = S.platform_key()
    monkeypatch.setitem(pkg["platforms"][plat], "sha256", "1" * 64)
    with pytest.raises(S.SolverError, match="does not match"):
        S.install("fake")


def test_old_glibc_is_reported(monkeypatch):
    p = S.pin("elmer", "linux-x86_64")
    monkeypatch.setattr(S.sys, "platform", "linux")
    monkeypatch.setattr(S, "glibc_version", lambda: "2.31")
    assert "glibc 2.35" in S.unsupported(p)
    monkeypatch.setattr(S, "glibc_version", lambda: "2.35")
    assert S.unsupported(p) is None


def test_find_elmer_prefers_setting_then_elmer_home_then_own(fake, monkeypatch, tmp_path):
    monkeypatch.setitem(S.PACKAGES, "elmer", fake[0])
    own_root = S.install("elmer", allow_download=False)
    other = tmp_path / "other" / "bin"
    other.mkdir(parents=True)
    (other / ("ElmerSolver" + EXE)).write_bytes(b"x")
    monkeypatch.delenv("ELMER_HOME", raising=False)
    monkeypatch.setattr(E, "_candidate_homes", lambda: [str(other.parent)])
    inst = E.find_elmer()
    assert inst.source == "own" and os.path.normpath(inst.home) == os.path.normpath(own_root)
    assert E.find_elmer(str(other.parent)).source == "setting"
    monkeypatch.setenv("ELMER_HOME", str(other.parent))
    assert E.find_elmer().source == "ELMER_HOME"
    monkeypatch.delenv("ELMER_HOME")
    assert E.find_elmer(own=False).source == "system"


def test_offline_never_downloads(fake, monkeypatch):
    os.remove(fake[1] / "fake.tar.gz")
    monkeypatch.setenv("ELMERSTUDIO_OFFLINE", "1")
    monkeypatch.setattr(S.urllib.request, "urlopen", lambda *a, **k: pytest.fail("downloaded while offline"))
    root, why = S.ensure("fake", allow_download=True)
    assert root is None and "not installed" in why
    assert "ELMERSTUDIO_OFFLINE" in S.obtainable(S.pin("fake"))


def test_explicit_preference_validation_does_not_accept_fallback(monkeypatch, tmp_path):
    """An invalid edit must not save a different solver as the user's chosen path."""
    other = tmp_path / "other" / "bin"
    other.mkdir(parents=True)
    (other / ("ElmerSolver" + EXE)).write_bytes(b"x")
    monkeypatch.setenv("ELMER_HOME", str(other.parent))
    missing = str(tmp_path / "missing")
    assert E.find_elmer(missing).source == "ELMER_HOME"
    assert E.find_elmer(missing, fallback=False) is None
    assert E.find_elmer(str(other.parent), fallback=False).source == "setting"
