"""The macOS package made on Linux (packaging/macos): its tools, its checks and its place in the release workflow.

The Mach-O files here are written by the test itself, so that every check is seen to refuse the fault it is for.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import plistlib
import re
import struct
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MACOS = os.path.join(ROOT, "packaging", "macos")
WORKFLOWS = os.path.join(ROOT, ".github", "workflows")

pytest.importorskip("tomllib")           # Python 3.11; packaging/macos needs 3.12


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tools():
    """packaging/macos as modules, without leaving its folder on sys.path for the other tests."""
    before = list(sys.path)
    sys.path.insert(0, MACOS)
    try:
        class Tools:
            package = _load("macos_package", os.path.join(MACOS, "package.py"))
        Tools.verify, Tools.macho = Tools.package.verify, Tools.package.macho
        yield Tools
    finally:
        sys.path[:] = before
        for name in [n for n in sys.modules if n == "verify" or n.split(".")[0] == "macpack"]:
            del sys.modules[name]


# --------------------------------------------------------------------------- Mach-O files made here
ARM64, X86_64 = 0x0100000C, 0x01000007
SYSTEM_LIB = "/usr/lib/libSystem.B.dylib"


def _text_command(cmd, text, extra=b""):
    body = text.encode() + b"\0"
    size = -(-(12 + len(extra) + len(body)) // 8) * 8
    return (struct.pack("<3I", cmd, size, 12 + len(extra)) + extra + body).ljust(size, b"\0")


def _signature(code, identifier, special=()):
    """An ad hoc signature of *code*: a SuperBlob with one SHA-256 code directory; special = digests of slots 1, 2, 3."""
    pages = [hashlib.sha256(code[i:i + 4096]).digest() for i in range(0, len(code), 4096)]
    ident = identifier.encode() + b"\0"
    hashes = 44 + len(ident) + 32 * len(special)
    size = hashes + 32 * len(pages)
    cd = struct.pack(">9I4BI", 0xFADE0C02, size, 0x20001, 2, hashes, 44, len(special), len(pages), len(code), 32, 2, 0, 12, 0)
    cd += ident + b"".join(reversed(special)) + b"".join(pages)
    return struct.pack(">5I", 0xFADE0CC0, 20 + len(cd), 1, 0, 20) + cd


def macho_file(dylibs=(SYSTEM_LIB,), rpaths=(), minos=(15, 0), cpu=ARM64, weak=(), signed=True, identifier="x", special=(),
               filetype=6, subtype=0, exports=()):
    commands = [_text_command(0x0C, d, b"\0" * 12) for d in dylibs] + [_text_command(0x80000018, d, b"\0" * 12) for d in weak]
    commands += [_text_command(0x8000001C, r) for r in rpaths]
    if minos:
        commands.append(struct.pack("<6I", 0x32, 24, 1, minos[0] << 16 | minos[1] << 8, 0, 0))
    if exports:                                          # the symbol table goes into the signed part, at byte 2048
        commands.append(struct.pack("<6I", 0x02, 24, 2048, len(exports), 2048 + 16 * len(exports), 1024))
    total = sum(map(len, commands)) + 16
    code_size = 32 + total + 5000                        # more than one page
    probe = len(_signature(b"\0" * code_size, identifier, special))
    if signed:
        commands.append(struct.pack("<4I", 0x1D, 16, code_size, probe))
    header = struct.pack("<8I", 0xFEEDFACF, cpu, subtype, filetype, len(commands), sum(map(len, commands)), 0, 0)
    code = (header + b"".join(commands)).ljust(code_size, b"\x07")
    if exports:
        names, table = b"\0", b""
        for name, kind in exports:
            table += struct.pack("<IBBHQ", len(names), kind, 1, 0, 0)
            names += b"_" + name.encode() + b"\0"
        symbols = table + names
        assert total < 2048 and 2048 + len(symbols) <= code_size
        code = code[:2048] + symbols + code[2048 + len(symbols):]
    return code + (_signature(code, identifier, special) if signed else b"")


def fat_file(*parts):
    out, at = struct.pack(">2I", 0xCAFEBABE, len(parts)), 4096
    for cpu, data in parts:
        out += struct.pack(">5I", cpu, 3 if cpu == X86_64 else 0, at, len(data), 12)
        at += -(-len(data) // 4096) * 4096
    for _cpu, data in parts:
        out = out.ljust(-(-len(out) // 4096) * 4096, b"\0") + data
    return out


def _put(top, name, data):
    path = os.path.join(str(top), *name.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path


def test_only_the_arm64_part_of_a_fat_file_is_kept(tools, tmp_path):
    arm, intel = macho_file(), macho_file(cpu=X86_64)
    assert tools.macho.thin(fat_file((X86_64, intel), (ARM64, arm))) == arm
    assert tools.macho.thin(arm) == arm
    with pytest.raises(tools.macho.MachOError, match="no arm64 code"):
        tools.macho.thin(fat_file((X86_64, intel)))
    assert tools.macho.is_macho(_put(tmp_path, "fat", fat_file((X86_64, intel), (ARM64, arm))))
    assert not tools.macho.is_macho(_put(tmp_path, "lib.a", fat_file((ARM64, b"!<arch>\n" + b"\0" * 100))))
    assert not tools.macho.is_macho(_put(tmp_path, "A.class", b"\xca\xfe\xba\xbe\0\0\0\x34" + b"\0" * 100))
    assert not tools.macho.is_macho(_put(tmp_path, "empty", b""))


def test_search_paths_of_the_build_machine_are_removed(tools):
    data = macho_file(rpaths=("/opt/homebrew/lib", "@loader_path/../lib", "/usr/local/lib"), signed=False)
    new = tools.macho.without_rpaths(data, lambda r: r.startswith("/"))
    im = tools.macho.parse(new)
    assert im.rpaths == ["@loader_path/../lib"] and im.dylibs == [SYSTEM_LIB] and im.minos == (15, 0)
    assert len(new) == len(data) and new[-5000:] == data[-5000:]
    assert tools.macho.without_rpaths(data, lambda r: False) == data


def test_a_signature_must_match_every_page(tools):
    data = macho_file(identifier="org.example")
    (directory,) = tools.macho.check_signature(data)
    assert directory.identifier == "org.example" and directory.flags & tools.macho.ADHOC
    changed = bytearray(data)
    changed[4500] ^= 1
    with pytest.raises(tools.macho.MachOError, match="page 1 does not match"):
        tools.macho.check_signature(bytes(changed))
    with pytest.raises(tools.macho.MachOError, match="not signed"):
        tools.macho.check_signature(macho_file(signed=False))


GOOD = {"bin/app": dict(dylibs=("@rpath/libone.dylib", SYSTEM_LIB), rpaths=("@executable_path/../lib",), filetype=2),
        "lib/libone.dylib": dict(dylibs=("@loader_path/deep/libtwo.dylib",)),
        # no search path of its own: macOS uses the executable's as well
        "lib/deep/libtwo.dylib": dict(dylibs=("@rpath/libone.dylib",), weak=("@rpath/libnotthere.dylib",))}


def _check(tools, top, files, **kw):
    for name, content in files.items():
        _put(top, name, content if isinstance(content, bytes) else macho_file(**content))
    exe = os.path.join(str(top), "bin", "app")
    return tools.verify.check_binaries(str(top), os.path.dirname(exe), exe, **kw)


def test_a_complete_package_passes(tools, tmp_path):
    bad, notes, count, newest = _check(tools, tmp_path, GOOD)
    assert (bad, notes, count, newest) == ([], [], 3, (15, 0))


@pytest.mark.parametrize("fault, says", [
    (dict(dylibs=("@rpath/libmissing.dylib",)), "needs @rpath/libmissing.dylib"),
    (dict(dylibs=("/opt/homebrew/lib/libpq.5.dylib",)), "needs /opt/homebrew/lib/libpq.5.dylib"),
    (dict(dylibs=("libbare.dylib",)), "needs libbare.dylib"),
    (dict(dylibs=("/usr/lib/../local/lib/x.dylib",)), "needs /usr/lib/../local"),
    (dict(rpaths=("/usr/local/lib",)), "outside the package: /usr/local/lib"),
    (dict(rpaths=("@loader_path/../../elsewhere",)), "outside the package: @loader_path/../../elsewhere"),
    (dict(cpu=X86_64), "is for x86_64"),
    (dict(signed=False), "not signed"),
    (dict(minos=None), "does not say which macOS"),
    (fat_file((X86_64, macho_file(cpu=X86_64)), (ARM64, macho_file())), "several processors"),
    (fat_file((X86_64, macho_file(cpu=X86_64))), "no arm64 code"),
    (macho_file()[:60], "past the end|damaged"),
], ids=["missing", "homebrew", "bare-name", "dots", "rpath", "rpath-above", "intel", "unsigned", "no-version", "fat", "fat-intel",
        "cut-off"])
def test_each_fault_of_a_binary_is_reported(tools, tmp_path, fault, says):
    bad, _notes, count, _newest = _check(tools, tmp_path / "package", {**GOOD, "lib/libbad.dylib": fault})
    assert count == 4 and bad and all(b.startswith("lib/libbad.dylib") for b in bad), bad
    assert re.search(says, "\n".join(bad)), bad


def test_a_library_outside_the_package_does_not_count(tools, tmp_path):
    _put(tmp_path, "elsewhere/libfar.dylib", macho_file())
    bad, *_ = _check(tools, tmp_path / "package", {**GOOD, "lib/libbad.dylib": dict(dylibs=("@loader_path/../../elsewhere/libfar.dylib",))})
    assert len(bad) == 1 and "from outside the package" in bad[0]


def test_the_pinned_archive_may_keep_foreign_search_paths_but_not_missing_libraries(tools, tmp_path):
    files = {**GOOD, "lib/libold.dylib": dict(rpaths=("/opt/homebrew/lib",))}
    bad, notes, *_ = _check(tools, tmp_path, files, others_archive=True)
    assert bad == [] and len(notes) == 1
    bad, *_ = _check(tools, tmp_path, {"lib/libold.dylib": dict(dylibs=("@rpath/libmissing.dylib",))}, others_archive=True)
    assert len(bad) == 1


def test_an_intel_package_takes_x86_64_and_nothing_else(tools, tmp_path):
    arm, intel = macho_file(), macho_file(cpu=X86_64, subtype=3)
    assert tools.macho.thin(fat_file((ARM64, arm), (X86_64, intel)), "x86_64", ) == intel
    with pytest.raises(tools.macho.MachOError, match="no x86_64 code"):
        tools.macho.thin(fat_file((ARM64, arm)), "x86_64")
    good = {name: {**spec, "cpu": X86_64, "subtype": 3} for name, spec in GOOD.items()}
    assert _check(tools, tmp_path / "good", good, arch="x86_64")[0] == []
    for n, wrong in enumerate((dict(), dict(cpu=X86_64, subtype=8))):          # arm64, and x86_64h
        bad = _check(tools, tmp_path / str(n), {**good, "lib/libbad.dylib": wrong}, arch="x86_64")[0]
        assert bad and all(b.startswith("lib/libbad.dylib") for b in bad) and "not x86_64" in bad[0] + bad[-1], bad


# --------------------------------------------------------------------------- Ray Optics
def test_the_optical_library_and_its_three_functions_are_checked(tools, tmp_path):
    core = "site-packages/elmerstudio/core/"
    assert "no elmerstudio/core/transport.so" in tools.verify.check_optics(str(tmp_path))[0]
    offered = [(name, 0x0F) for name in tools.verify.OPTICAL_SYMBOLS]
    _put(tmp_path, core + "transport.so", macho_file(exports=offered))
    (only,) = tools.verify.check_optics(str(tmp_path))
    assert "optical_kernel.cpp" in only
    _put(tmp_path, core + "optical_kernel.cpp", b"source")
    assert tools.verify.check_optics(str(tmp_path)) == []
    # one private (N_PEXT) and one only referred to: neither can be called
    _put(tmp_path, core + "transport.so", macho_file(exports=[offered[0], (offered[1][0], 0x1F), (offered[2][0], 0x01)]))
    assert tools.verify.check_optics(str(tmp_path)) == [f"Ray Optics: transport.so does not export {n}"
                                                        for n in ("optical_abg_samples", "optical_phase_samples")]
    _put(tmp_path, core + "transport.so", b"not a library")
    assert "cannot be read" in tools.verify.check_optics(str(tmp_path))[0]


def test_the_optical_library_is_compiled_for_the_mac_and_without_openmp(tools, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(tools.package, "run", lambda *cmd, **kw: calls.append([str(c) for c in cmd]))
    for arch, triple in (("arm64", "aarch64"), ("x86_64", "x86_64")):
        tools.package.compile_optics({"zig": "zig"}, str(tmp_path), str(tmp_path), arch)
        cmd = calls[-1]
        assert cmd[:4] == ["zig", "c++", "-target", f"{triple}-macos.{tools.package.MACOS_MIN}"]
        assert "-shared" in cmd and "-fopenmp" not in cmd
        assert cmd[cmd.index("-o") + 1].endswith(os.path.join("elmerstudio", "core", "transport.so"))


def test_the_packaged_mac_application_takes_its_optical_library_and_never_compiles(monkeypatch, tmp_path):
    from elmerstudio.core import optical_native
    main = _load("macos_main_optics", os.path.join(MACOS, "main.py"))
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setenv("ELMERSTUDIO_BUNDLE", "")
    main.prepare(str(tmp_path))
    monkeypatch.setattr(optical_native, "__file__", str(tmp_path / "optical_native.py"))
    monkeypatch.setattr(optical_native, "_compile", lambda *a: pytest.fail("a packaged application compiled"))
    assert optical_native.library_path().parent == tmp_path
    with pytest.raises(RuntimeError, match="integrity check failed"):
        optical_native.prepare()


# --------------------------------------------------------------------------- the seal
def _sealed_app(top):
    app = os.path.join(str(top), "Elmer Studio.app")
    info = plistlib.dumps({"CFBundleExecutable": "ElmerStudio", "CFBundleIdentifier": "org.example"})
    files = {"Resources/main.py": b"print(1)\n", "Resources/lib/libx.dylib": macho_file()}
    seal = plistlib.dumps({"files2": {n: {"hash2": hashlib.sha256(d).digest()} for n, d in files.items()}})
    for name, data in {**files, "Info.plist": info, "PkgInfo": b"APPL????", "_CodeSignature/CodeResources": seal}.items():
        _put(app, "Contents/" + name, data)
    special = [hashlib.sha256(info).digest(), b"\0" * 32, hashlib.sha256(seal).digest()]
    _put(app, "Contents/MacOS/ElmerStudio", macho_file(identifier="org.example", special=special, filetype=2))
    return app


def test_the_seal_covers_every_file(tools, tmp_path):
    app = _sealed_app(tmp_path)
    assert tools.verify.check_seal(app) == []
    _put(app, "Contents/Resources/main.pyc", b"new")
    assert tools.verify.check_seal(app) == ["Contents/Resources/main.pyc: not in the seal"]
    os.remove(os.path.join(app, "Contents", "Resources", "main.pyc"))
    _put(app, "Contents/Resources/main.py", b"print(2)\n")
    assert tools.verify.check_seal(app) == ["Contents/Resources/main.py: differs from the seal"]
    os.remove(os.path.join(app, "Contents", "Resources", "main.py"))
    assert tools.verify.check_seal(app) == ["Contents/Resources/main.py: sealed, but missing"]


def test_the_signature_covers_info_plist_and_seal(tools, tmp_path):
    app = _sealed_app(tmp_path)
    _put(app, "Contents/Info.plist", plistlib.dumps({"CFBundleExecutable": "ElmerStudio", "CFBundleIdentifier": "org.example", "x": 1}))
    assert tools.verify.check_seal(app) == ["the executable's signature does not cover Info.plist"]
    os.remove(os.path.join(app, "Contents", "_CodeSignature", "CodeResources"))
    assert "not sealed" in tools.verify.check_seal(app)[0]


# --------------------------------------------------------------------------- Python modules
def test_a_module_that_is_left_out_is_reported(tools, tmp_path):
    site = "site-packages/"
    files = {
        site + "elmerstudio/__init__.py": "",
        site + "elmerstudio/app.py": "import os, math\nfrom PySide6 import QtCore\nfrom . import core\n"
                                     "try:\n    import nothere\nexcept ImportError:\n    nothere = None\n",
        site + "elmerstudio/core.py": "def f():\n    from dep.part import thing\n",
        site + "dep/__init__.py": "",
        site + "dep/part.py": "import json\nthing = 1\ndef later():\n    import onlysometimes\n",
        site + "PySide6/__init__.py": "",
        site + "PySide6/QtCore.abi3.so": "",
        "json/__init__.py": "",
    }
    for name, text in files.items():
        _put(tmp_path, name, text.encode())
    assert tools.verify.check_imports(str(tmp_path)) == []
    _put(tmp_path, site + "elmerstudio/more.py", b"from PySide6 import QtSvg\nfrom PySide6.QtPdf import QPdf\n")
    _put(tmp_path, site + "dep/part.py", b"import tkinter\nimport absent\n")
    bad = "\n".join(tools.verify.check_imports(str(tmp_path)))
    for name in ("PySide6.QtSvg", "PySide6.QtPdf", "tkinter", "absent"):
        assert f"the module {name}, imported by" in bad
    assert bad.count("\n") == 3
    assert "pyvistaqt" in "\n".join(tools.verify.check_imports(str(tmp_path), also=tools.verify.REQUIRED))


def test_every_package_of_requirements_txt_is_required(tools):
    names = [r.name.lower() for r in _requirements(os.path.join(ROOT, "requirements.txt"))]
    assert {{"pyyaml": "yaml"}.get(n, n) for n in names} <= {n.lower() for n in tools.verify.REQUIRED}


# --------------------------------------------------------------------------- pins
def test_every_download_is_pinned(tools):
    import tomllib
    with open(os.path.join(MACOS, "toolchain.toml"), "rb") as f:
        pins = tomllib.load(f)
    assert {"python-arm64", "python-x86_64", "uv", "zig", "rcodesign", "resvg", "mkfs", "libdmg"} == set(pins)
    for name, pin in pins.items():
        if "url" in pin:
            assert pin["url"].startswith("https://") and re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]), name
        else:
            assert pin["repo"].startswith("https://") and re.fullmatch(r"[0-9a-f]{40}", pin["commit"]), name


def test_a_download_with_another_digest_is_refused(tools, tmp_path):
    from pathlib import Path
    source = Path(_put(tmp_path, "tool.tar.gz", b"something else"))
    spec = {"url": source.as_uri(), "sha256": "0" * 64, "bin": "tool"}
    with pytest.raises(SystemExit, match="SHA-256"):
        tools.package.fetch(spec, str(_folder(tmp_path / "tools")))
    assert os.listdir(tmp_path / "tools") == []


def _folder(path):
    path.mkdir()
    return path


def _requirements(path):
    from packaging.requirements import Requirement
    with open(path, encoding="utf-8") as f:
        lines = [line.split("#")[0].strip() for line in f]
    return [Requirement(line) for line in lines if line]


def test_the_lock_file_fits_requirements_txt(tools):
    """packaging/macos/requirements.lock was made from requirements.txt: after a change there, make it again."""
    from packaging.version import Version
    with open(os.path.join(MACOS, "requirements.lock"), encoding="utf-8") as f:
        entries = tools.package.lock_entries(f.read())
    wanted = _requirements(os.path.join(ROOT, "requirements.txt")) + _requirements(os.path.join(MACOS, "constraints.txt"))
    versions = {name: Version(re.match(r"\S+==(\S+)", text).group(1)) for name, text in entries.items()}
    for r in wanted:
        assert r.name.lower() in versions, f"{r.name} is not in requirements.lock"
        assert versions[r.name.lower()] in r.specifier, f"requirements.lock has {r.name} {versions[r.name.lower()]}, not {r.specifier}"
    for name, text in entries.items():
        assert re.search(r"--hash=sha256:[0-9a-f]{64}", text), f"{name} has no digest"
    assert set(tools.package.SKIP_WHEELS) < set(entries)
    with open(os.path.join(MACOS, "requirements.lock"), encoding="utf-8") as f:
        assert f"MACOSX_DEPLOYMENT_TARGET={tools.package.MACOS_MIN} " in f.read()


def test_the_icon_is_the_applications():
    pytest.importorskip("PySide6")
    from elmerstudio.ui.icons import SVG
    with open(os.path.join(MACOS, "icon.svg"), encoding="utf-8") as f:
        assert f.read().strip() == SVG["app"].strip()


# --------------------------------------------------------------------------- in the application
def test_the_packaged_application_finds_its_elmer_and_its_commit(tmp_path, monkeypatch):
    from elmerstudio import app
    from elmerstudio.core import solvers
    main = _load("macos_main", os.path.join(MACOS, "main.py"))
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setenv("ELMERSTUDIO_BUNDLE", "")
    monkeypatch.delenv("ELMERSTUDIO_BUNDLE")
    main.prepare(str(tmp_path))
    assert sys.frozen is True
    assert os.path.join(str(tmp_path), "solvers") in solvers.bundle_dirs()
    # package.py writes the commit next to app.py
    assert app._get_commit() == "unknown"
    monkeypatch.setattr(app, "__file__", _put(tmp_path, "elmerstudio/app.py", b""))
    _put(tmp_path, "elmerstudio/.commit", b"abc1234")
    assert app._get_commit() == "abc1234"


# --------------------------------------------------------------------------- workflows
def _workflow(name):
    with open(os.path.join(WORKFLOWS, name), encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_nothing_in_a_release_waits_for_a_mac():
    jobs = _workflow("release.yml")["jobs"]
    for name, job in jobs.items():
        assert "macos-latest" not in str(job) and not re.search(r"macos-\d", str(job)), name
    assert jobs["macos"]["runs-on"].startswith("ubuntu-")
    steps = [s.get("run", "") for s in jobs["macos"]["steps"]]
    build, check = steps.index("python packaging/macos/package.py --arch ${{ matrix.arch }}"), steps.index("python packaging/macos/verify.py dist/release/*.dmg")
    upload = next(i for i, s in enumerate(jobs["macos"]["steps"]) if "upload-artifact" in s.get("uses", ""))
    assert build < check < upload                              # an unchecked package is never uploaded
    # Windows and Linux wait for no macOS job; the release takes the package along, and goes out without it if it failed
    assert "needs" not in jobs["bundle"] and jobs["verify-linux"]["needs"] == ["bundle"]
    assert "macos" in jobs["release"]["needs"]
    assert "!cancelled()" in jobs["release"]["if"] and "macos" not in jobs["release"]["if"]


def test_the_run_on_a_mac_is_started_by_hand_only():
    data = _workflow("macos-package.yml")
    assert set(data.get("on", data.get(True))) == {"workflow_dispatch"}


def test_release_notes_say_that_the_package_was_not_run_on_a_mac():
    notes = _load("release_notes", os.path.join(ROOT, "packaging", "release_notes.py")).notes
    both = ["ElmerStudio-9.9.9-windows-x64.exe", "ElmerStudio-9.9.9-linux-x86_64.AppImage",
            "ElmerStudio-9.9.9-linux-aarch64.AppImage"]
    text = notes(both + ["ElmerStudio-9.9.9-macos-arm64.dmg"])
    assert "not run on a Mac" in text and "Open Anyway" in text
    assert "one thread" in text.split("**macOS")[1] and "All three include the native optical backend" in text.split("**macOS")[0]
    assert "each file solved an example" in text.split("**macOS")[0] and "solved" not in text.split("**macOS")[1]
    assert notes(both).count("no package for it") == 2 and "not run on a Mac" not in notes(both)
    intel = notes(both + ["ElmerStudio-9.9.9-macos-x86_64.dmg"])
    assert "for x86_64 and signed" in intel and intel.count("not run on a Mac") == 1
    assert "macOS on Apple silicon:** this release has no package" in intel
    with pytest.raises(SystemExit, match="windows-x64"):
        notes(both[1:])
    with pytest.raises(SystemExit, match="linux-aarch64"):
        notes(both[:2])
    release = [s.get("run", "") for s in _workflow("release.yml")["jobs"]["release"]["steps"]]
    assert "python3 packaging/release_notes.py artifacts > notes.md" in release[-1] and "--notes-file notes.md" in release[-1]
