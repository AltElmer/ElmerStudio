"""End-to-end tests for the Windows self-unpacking launcher and packer.

Skipped as a whole on non-Windows platforms or when no Windows GCC with static zlib is available.
Every subprocess run sets ELMERSTUDIO_DATA and ELMERSTUDIO_RECOVERY_DIR to isolated temporary
folders so the user's real %LOCALAPPDATA%\\ElmerStudio and recovery folder are never touched.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
import zlib

import pytest

ROOT = Path(__file__).resolve().parents[1]
WIN_PKG = ROOT / "packaging" / "windows"
if str(WIN_PKG) not in sys.path:
    sys.path.insert(0, str(WIN_PKG))

import pack as winpack  # noqa: E402

if sys.platform != "win32":
    _TOOLCHAIN = None

    def _launcher_test(fn):
        # Put skip_budget_exempt directly on each test's own_markers (conftest.py checks item.own_markers).
        fn = pytest.mark.skipif(True, reason="Windows launcher tests run only on Windows")(fn)
        fn = pytest.mark.skip_budget_exempt(fn)
        return fn
else:
    _TOOLCHAIN = winpack.find_toolchain()
    if _TOOLCHAIN is None:
        pytest.skip("Windows GCC with static libz.a not found", allow_module_level=True)

    def _launcher_test(fn):
        return fn


# Small native C stand-in for ElmerStudio.exe: records its path, cwd, argv, and std handle types as JSON,
# optionally writes to stdout/stderr, optionally waits while a hold file exists, and exits with a chosen code.
_STUB_C = r"""
#define WIN32_LEAN_AND_MEAN
#define _WIN32_WINNT 0x0601
#include <windows.h>
#include <shellapi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

static void write_utf8_raw(HANDLE h, const char *s, size_t n) {
    DWORD written = 0;
    while (n > 0) {
        DWORD chunk = (n > 65536) ? 65536 : (DWORD)n;
        if (!WriteFile(h, s, chunk, &written, NULL) || written == 0) break;
        s += written;
        n -= written;
    }
}

static void write_json_str(HANDLE h, const wchar_t *ws) {
    int need = WideCharToMultiByte(CP_UTF8, 0, ws, -1, NULL, 0, NULL, NULL);
    if (need <= 1) { write_utf8_raw(h, "\"\"", 2); return; }
    char *u8 = (char *)malloc((size_t)need);
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, u8, need, NULL, NULL);
    write_utf8_raw(h, "\"", 1);
    for (int i = 0; i < need - 1; i++) {
        unsigned char c = (unsigned char)u8[i];
        if (c == '"' || c == '\\') {
            char esc[2] = { '\\', (char)c };
            write_utf8_raw(h, esc, 2);
        } else if (c == '\n') {
            write_utf8_raw(h, "\\n", 2);
        } else if (c == '\r') {
            write_utf8_raw(h, "\\r", 2);
        } else if (c == '\t') {
            write_utf8_raw(h, "\\t", 2);
        } else if (c < 0x20) {
            char esc[8];
            int k = snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
            write_utf8_raw(h, esc, (size_t)k);
        } else {
            write_utf8_raw(h, (const char *)&c, 1);
        }
    }
    write_utf8_raw(h, "\"", 1);
    free(u8);
}

static const wchar_t *handle_type_name(DWORD std_id) {
    HANDLE h = GetStdHandle(std_id);
    if (!h || h == INVALID_HANDLE_VALUE) return L"none";
    DWORD t = GetFileType(h);
    if (t == FILE_TYPE_PIPE) return L"pipe";
    if (t == FILE_TYPE_DISK) return L"disk";
    if (t == FILE_TYPE_CHAR) return L"char";
    return L"unknown";
}

static wchar_t *get_env_dyn(const wchar_t *name) {
    DWORD n = GetEnvironmentVariableW(name, NULL, 0);
    if (n == 0) return NULL;
    wchar_t *b = (wchar_t *)malloc((size_t)n * sizeof(wchar_t));
    if (!b) return NULL;
    GetEnvironmentVariableW(name, b, n);
    return b;
}

int wmain(int argc, wchar_t **argv) {
    /* Helper mode: --grandchild <hold_file> <pid_file> writes own PID and waits while hold_file exists. */
    if (argc == 4 && wcscmp(argv[1], L"--grandchild") == 0) {
        HANDLE hr = CreateFileW(argv[3], GENERIC_WRITE, FILE_SHARE_READ, NULL, CREATE_ALWAYS, 0, NULL);
        if (hr != INVALID_HANDLE_VALUE) {
            char buf[32];
            int k = snprintf(buf, sizeof(buf), "%lu\n", (unsigned long)GetCurrentProcessId());
            write_utf8_raw(hr, buf, (size_t)k);
            CloseHandle(hr);
        }
        while (GetFileAttributesW(argv[2]) != INVALID_FILE_ATTRIBUTES) {
            Sleep(30);
        }
        return 0;
    }

    wchar_t *out_msg = get_env_dyn(L"STUB_STDOUT");
    if (out_msg) {
        int need = WideCharToMultiByte(CP_UTF8, 0, out_msg, -1, NULL, 0, NULL, NULL);
        char *u8 = (char *)malloc((size_t)need);
        WideCharToMultiByte(CP_UTF8, 0, out_msg, -1, u8, need, NULL, NULL);
        write_utf8_raw(GetStdHandle(STD_OUTPUT_HANDLE), u8, (size_t)(need - 1));
        free(u8);
        free(out_msg);
    }
    wchar_t *err_msg = get_env_dyn(L"STUB_STDERR");
    if (err_msg) {
        int need = WideCharToMultiByte(CP_UTF8, 0, err_msg, -1, NULL, 0, NULL, NULL);
        char *u8 = (char *)malloc((size_t)need);
        WideCharToMultiByte(CP_UTF8, 0, err_msg, -1, u8, need, NULL, NULL);
        write_utf8_raw(GetStdHandle(STD_ERROR_HANDLE), u8, (size_t)(need - 1));
        free(u8);
        free(err_msg);
    }

    wchar_t *ready_path = get_env_dyn(L"STUB_READY_FILE");
    if (ready_path) {
        HANDLE hr = CreateFileW(ready_path, GENERIC_WRITE, FILE_SHARE_READ, NULL, CREATE_ALWAYS, 0, NULL);
        if (hr != INVALID_HANDLE_VALUE) {
            char buf[32];
            int k = snprintf(buf, sizeof(buf), "%lu\n", (unsigned long)GetCurrentProcessId());
            write_utf8_raw(hr, buf, (size_t)k);
            CloseHandle(hr);
        }
        free(ready_path);
    }

    wchar_t *report_path = get_env_dyn(L"STUB_REPORT_FILE");
    if (report_path) {
        HANDLE hf = CreateFileW(report_path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, 0, NULL);
        if (hf != INVALID_HANDLE_VALUE) {
            wchar_t exe_buf[32768];
            DWORD elen = GetModuleFileNameW(NULL, exe_buf, 32768);
            exe_buf[elen < 32768 ? elen : 32767] = L'\0';
            wchar_t cwd_buf[32768];
            DWORD clen = GetCurrentDirectoryW(32768, cwd_buf);
            cwd_buf[clen < 32768 ? clen : 32767] = L'\0';

            char head[64];
            int hk = snprintf(head, sizeof(head), "{\"pid\": %lu, \"exe\": ", (unsigned long)GetCurrentProcessId());
            write_utf8_raw(hf, head, (size_t)hk);
            write_json_str(hf, exe_buf);
            write_utf8_raw(hf, ", \"cwd\": ", 9);
            write_json_str(hf, cwd_buf);
            write_utf8_raw(hf, ", \"stdout_type\": ", 17);
            write_json_str(hf, handle_type_name(STD_OUTPUT_HANDLE));
            write_utf8_raw(hf, ", \"stderr_type\": ", 17);
            write_json_str(hf, handle_type_name(STD_ERROR_HANDLE));
            wchar_t *launcher_env = get_env_dyn(L"ELMERSTUDIO_LAUNCHER");
            write_utf8_raw(hf, ", \"launcher_env\": ", 18);
            write_json_str(hf, launcher_env ? launcher_env : L"");
            free(launcher_env);
            write_utf8_raw(hf, ", \"argv\": [", 11);
            for (int i = 0; i < argc; i++) {
                if (i > 0) write_utf8_raw(hf, ", ", 2);
                write_json_str(hf, argv[i]);
            }
            write_utf8_raw(hf, "]}\n", 3);
            CloseHandle(hf);
        }
        free(report_path);
    }

    wchar_t *spawn_hold = get_env_dyn(L"STUB_SPAWN_HOLD_FILE");
    wchar_t *spawn_pid = get_env_dyn(L"STUB_SPAWN_PID_FILE");
    if (spawn_hold && spawn_pid) {
        wchar_t self_exe[32768];
        DWORD slen = GetModuleFileNameW(NULL, self_exe, 32768);
        self_exe[slen < 32768 ? slen : 32767] = L'\0';
        size_t clen = wcslen(self_exe) + wcslen(spawn_hold) + wcslen(spawn_pid) + 64;
        wchar_t *cmd = (wchar_t *)malloc(clen * sizeof(wchar_t));
        if (cmd) {
            swprintf(cmd, clen, L"\"%ls\" --grandchild \"%ls\" \"%ls\"", self_exe, spawn_hold, spawn_pid);
            STARTUPINFOW si;
            PROCESS_INFORMATION pi;
            memset(&si, 0, sizeof(si));
            memset(&pi, 0, sizeof(pi));
            si.cb = sizeof(si);
            if (CreateProcessW(self_exe, cmd, NULL, NULL, FALSE, DETACHED_PROCESS, NULL, NULL, &si, &pi)) {
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
                /* Wait until grandchild has written its PID file so tests see it alive. */
                for (int w = 0; w < 200 && GetFileAttributesW(spawn_pid) == INVALID_FILE_ATTRIBUTES; w++) {
                    Sleep(25);
                }
            }
            free(cmd);
        }
    }
    free(spawn_hold);
    free(spawn_pid);

    wchar_t *hold_path = get_env_dyn(L"STUB_HOLD_FILE");
    if (hold_path) {
        while (GetFileAttributesW(hold_path) != INVALID_FILE_ATTRIBUTES) {
            Sleep(30);
        }
        free(hold_path);
    }

    int code = 0;
    wchar_t *code_s = get_env_dyn(L"STUB_EXIT_CODE");
    if (code_s) {
        code = (int)_wtoi(code_s);
        free(code_s);
    }
    return code;
}
"""


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


def _run_with_io_bytes(cmd: list[str], env: dict[str, str], cwd: str | Path | None = None,
                       timeout: float = 60.0) -> tuple[int, str, str, float, int]:
    """Run cmd with redirected pipes and measure the launcher process's own WriteTransferCount."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out_b, err_b = proc.communicate(timeout=timeout)
    dt = time.perf_counter() - t0
    io = _IO_COUNTERS()
    ok = ctypes.windll.kernel32.GetProcessIoCounters(wintypes.HANDLE(int(proc._handle)), ctypes.byref(io))
    assert ok, "GetProcessIoCounters failed"
    return (proc.returncode, out_b.decode("utf-8", errors="replace"),
            err_b.decode("utf-8", errors="replace"), dt, int(io.WriteTransferCount))


def _isolated_env(data_dir: Path, recovery_dir: Path, **extra: str) -> dict[str, str]:
    """Return an isolated environment that never writes to real %LOCALAPPDATA%\\ElmerStudio or recovery."""
    env = dict(os.environ)
    env["ELMERSTUDIO_DATA"] = str(data_dir)
    env["ELMERSTUDIO_RECOVERY_DIR"] = str(recovery_dir)
    env.update(extra)
    return env


def _pid_alive(pid: int) -> bool:
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return False
    try:
        code = wintypes.DWORD(0)
        if not ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code)):
            return False
        return code.value == STILL_ACTIVE
    finally:
        ctypes.windll.kernel32.CloseHandle(h)


def _compile_stub(out_exe: Path) -> Path:
    src = out_exe.with_suffix(".c")
    src.write_text(_STUB_C, encoding="utf-8")
    env = dict(os.environ)
    env["PATH"] = str(_TOOLCHAIN.gcc.parent) + os.pathsep + env.get("PATH", "")
    subprocess.run(
        [str(_TOOLCHAIN.gcc), "-std=c99", "-O2", "-municode", "-static", "-static-libgcc",
         str(src), "-lkernel32", "-lshell32", "-o", str(out_exe)],
        check=True, env=env, timeout=60,
    )
    return out_exe


@pytest.fixture(scope="module")
def built_binaries(tmp_path_factory):
    """Compile launcher.exe and stub ElmerStudio.exe once for the module."""
    base = tmp_path_factory.mktemp("win_launcher_bins")
    launcher = winpack.build_launcher(base / "launcher.exe", toolchain=_TOOLCHAIN)
    stub = _compile_stub(base / "ElmerStudio.exe")
    return {"base": base, "launcher": launcher, "stub": stub}


def _make_payload_dir(dest: Path, stub_exe: Path, extra_files: dict[str, bytes] | None = None) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "ElmerStudio.exe").write_bytes(stub_exe.read_bytes())
    (dest / "sub" / "nested").mkdir(parents=True, exist_ok=True)
    (dest / "sub" / "nested" / "config.txt").write_bytes(b"elmer-studio-config-v1\n")
    (dest / "empty.txt").write_bytes(b"")
    if extra_files:
        for rel, content in extra_files.items():
            p = dest / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(content)
    return dest


@_launcher_test
def test_launcher_pe_subsystem_and_system_dlls_only(built_binaries):
    """The launcher is a GUI-subsystem binary that imports only Windows system DLLs."""
    objdump = _TOOLCHAIN.libz.parent.parent / "bin" / "objdump.exe"
    if not objdump.is_file():
        pytest.fail(f"objdump.exe not found next to toolchain at {objdump}")
    r = subprocess.run([str(objdump), "-p", str(built_binaries["launcher"])],
                       capture_output=True, text=True, check=True, timeout=30)
    assert "Subsystem\t\t00000002" in r.stdout or "(Windows GUI)" in r.stdout, r.stdout
    dlls = [line.split("DLL Name:", 1)[1].strip().lower()
            for line in r.stdout.splitlines() if "DLL Name:" in line]
    assert dlls, "Expected PE import table entries"
    allowed_exact = {"kernel32.dll", "user32.dll", "gdi32.dll", "shell32.dll", "msvcrt.dll", "ucrtbase.dll"}
    for dll in dlls:
        ok = dll in allowed_exact or dll.startswith("api-ms-win-crt-") or dll.startswith("api-ms-win-core-")
        assert ok, f"Unexpected non-system DLL import: {dll} (all: {dlls})"


@_launcher_test
def test_first_start_and_second_start_zero_payload_writes(built_binaries, tmp_path):
    """First start unpacks once; second start writes zero bytes from the launcher and leaves mtimes untouched."""
    # ~2 MiB payload so first vs second start bytes written and timing difference are unmistakable.
    big_blob = (b"ElmerStudioPayloadBlock0123456789" * 64000)
    src = _make_payload_dir(tmp_path / "src", built_binaries["stub"], {"data/blob.bin": big_blob})
    packed = tmp_path / "ElmerStudio-1.5.0-windows-x64.exe"
    res = winpack.pack(built_binaries["launcher"], src, packed, version="1.5.0")

    data_dir = tmp_path / "data"
    rec_dir = tmp_path / "recovery"
    rep1 = tmp_path / "rep1.json"
    rep2 = tmp_path / "rep2.json"

    rc1, _, err1, dt1, bytes1 = _run_with_io_bytes(
        [str(packed), "--quit-after", "1"],
        _isolated_env(data_dir, rec_dir, STUB_REPORT_FILE=str(rep1)),
    )
    assert rc1 == 0, err1
    install_dir = data_dir / "app" / res.install_dir_name
    assert install_dir.is_dir()
    assert (install_dir / ".elmerstudio-ready").is_file()
    assert (install_dir / "data" / "blob.bin").read_bytes() == big_blob
    assert (install_dir / "empty.txt").read_bytes() == b""
    assert bytes1 >= res.total_raw_size, f"first start wrote {bytes1} bytes, expected >= {res.total_raw_size}"

    # Snapshot every file's mtime_ns and size after first start.
    before = {
        p.relative_to(install_dir): (p.stat().st_mtime_ns, p.stat().st_size)
        for p in install_dir.rglob("*") if p.is_file()
    }
    time.sleep(0.05)

    rc2, _, err2, dt2, bytes2 = _run_with_io_bytes(
        [str(packed), "--quit-after", "1"],
        _isolated_env(data_dir, rec_dir, STUB_REPORT_FILE=str(rep2)),
    )
    assert rc2 == 0, err2
    after = {
        p.relative_to(install_dir): (p.stat().st_mtime_ns, p.stat().st_size)
        for p in install_dir.rglob("*") if p.is_file()
    }
    assert after == before, "Second start modified or added files in the unpacked folder"
    assert bytes2 == 0, f"Second start launcher wrote {bytes2} bytes (expected 0); first={dt1:.3f}s second={dt2:.3f}s"
    assert dt2 <= dt1 + 0.5, f"Second start ({dt2:.3f}s) unexpectedly slower than first ({dt1:.3f}s)"


@_launcher_test
def test_non_headless_first_start_exercises_progress_window(built_binaries, tmp_path):
    """A normal GUI launch (without run/--quit-after/--selftest-*) creates and closes the progress window cleanly."""
    blob = b"ProgressWindowTestData" * 4096
    src = _make_payload_dir(tmp_path / "src", built_binaries["stub"], {"data/p.bin": blob})
    packed = tmp_path / "ElmerStudio-1.5.0-windows-x64.exe"
    res = winpack.pack(built_binaries["launcher"], src, packed, version="1.5.0")

    data_dir = tmp_path / "data"
    rec_dir = tmp_path / "rec"
    rep = tmp_path / "rep.json"
    r = subprocess.run([str(packed)], env=_isolated_env(data_dir, rec_dir, STUB_REPORT_FILE=str(rep)),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert (data_dir / "app" / res.install_dir_name / "data" / "p.bin").read_bytes() == blob
    assert json.loads(rep.read_text(encoding="utf-8"))["argv"][1:] == []


@_launcher_test
def test_arguments_exit_codes_pipe_and_working_folder(built_binaries, tmp_path):
    """Arguments (spaces, quotes, non-ASCII), exit codes (0, 3, 255), pipes, and cwd pass through unchanged."""
    src = _make_payload_dir(tmp_path / "src", built_binaries["stub"])
    packed = tmp_path / "ElmerStudio-1.5.0-windows-x64.exe"
    winpack.pack(built_binaries["launcher"], src, packed, version="1.5.0")

    data_dir = tmp_path / "data"
    rec_dir = tmp_path / "recovery"
    work_dir = tmp_path / "work dir café"
    work_dir.mkdir()
    report = tmp_path / "report.json"

    tricky_args = [
        "run",
        "model with spaces.esm",
        '--note=say "hello"',
        r"C:\path with space\\",
        "café-Ω-日本語",
        "",
        "--json",
        "out.json",
    ]
    env = _isolated_env(
        data_dir, rec_dir,
        STUB_REPORT_FILE=str(report),
        STUB_STDOUT="stdout-via-pipe\n",
        STUB_STDERR="stderr-via-pipe\n",
        STUB_EXIT_CODE="0",
    )
    r = subprocess.run([str(packed), *tricky_args], cwd=work_dir, env=env,
                       capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout == "stdout-via-pipe\n"
    assert r.stderr == "stderr-via-pipe\n"

    info = json.loads(report.read_text(encoding="utf-8"))
    assert info["argv"][1:] == tricky_args
    assert Path(info["cwd"]).resolve() == work_dir.resolve()
    assert info["stdout_type"] == "pipe"
    assert info["stderr_type"] == "pipe"

    for code in (0, 3, 255):
        r2 = subprocess.run(
            [str(packed), "run", "m.esm"],
            cwd=work_dir,
            env=_isolated_env(data_dir, rec_dir, STUB_EXIT_CODE=str(code)),
            capture_output=True, text=True, timeout=60,
        )
        assert r2.returncode == code, f"expected exit code {code}, got {r2.returncode}"


@_launcher_test
def test_job_object_kills_child_when_launcher_is_terminated(built_binaries, tmp_path):
    """Force-terminating the launcher terminates the child ElmerStudio.exe via the job object."""
    src = _make_payload_dir(tmp_path / "src", built_binaries["stub"])
    packed = tmp_path / "ElmerStudio-1.5.0-windows-x64.exe"
    winpack.pack(built_binaries["launcher"], src, packed, version="1.5.0")

    data_dir = tmp_path / "data"
    rec_dir = tmp_path / "recovery"
    ready = tmp_path / "ready.pid"
    hold = tmp_path / "hold.flag"
    hold.write_text("hold", encoding="utf-8")

    proc = subprocess.Popen(
        [str(packed), "--quit-after", "1"],
        env=_isolated_env(data_dir, rec_dir, STUB_READY_FILE=str(ready), STUB_HOLD_FILE=str(hold)),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 30.0
        while not ready.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready.is_file(), "Child stub did not signal readiness"
        child_pid = int(ready.read_text(encoding="utf-8").strip())
        assert _pid_alive(child_pid), "Child should be alive before launcher is killed"

        proc.kill()
        proc.wait(timeout=10)

        deadline = time.monotonic() + 10.0
        while _pid_alive(child_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _pid_alive(child_pid), f"Child pid {child_pid} survived launcher termination"
    finally:
        if hold.exists():
            hold.unlink()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)


@_launcher_test
def test_two_concurrent_first_starts_ten_times(built_binaries, tmp_path):
    """Two simultaneous first starts both succeed and leave one clean unpacked folder (10 trials)."""
    blob = os.urandom(256 * 1024)
    src = _make_payload_dir(tmp_path / "src", built_binaries["stub"], {"data/rand.bin": blob})
    packed = tmp_path / "ElmerStudio-1.5.0-windows-x64.exe"
    res = winpack.pack(built_binaries["launcher"], src, packed, version="1.5.0")

    for trial in range(10):
        data_dir = tmp_path / f"trial_{trial}" / "data"
        rec_dir = tmp_path / f"trial_{trial}" / "rec"
        rep_a = tmp_path / f"trial_{trial}_a.json"
        rep_b = tmp_path / f"trial_{trial}_b.json"

        barrier = threading.Barrier(2)
        results: list[subprocess.CompletedProcess | None] = [None, None]

        def worker(idx: int, rep: Path):
            barrier.wait(timeout=10)
            results[idx] = subprocess.run(
                [str(packed), "--quit-after", "1"],
                env=_isolated_env(data_dir, rec_dir, STUB_REPORT_FILE=str(rep)),
                capture_output=True, text=True, timeout=60,
            )

        t0 = threading.Thread(target=worker, args=(0, rep_a))
        t1 = threading.Thread(target=worker, args=(1, rep_b))
        t0.start()
        t1.start()
        t0.join(timeout=65)
        t1.join(timeout=65)
        assert not t0.is_alive() and not t1.is_alive()
        for idx, r in enumerate(results):
            assert r is not None and r.returncode == 0, f"trial {trial} worker {idx} failed: {r}"

        info_a = json.loads(rep_a.read_text(encoding="utf-8"))
        info_b = json.loads(rep_b.read_text(encoding="utf-8"))
        assert Path(info_a["exe"]).resolve() == Path(info_b["exe"]).resolve()

        app_dirs = [p.name for p in (data_dir / "app").iterdir() if p.is_dir()]
        assert app_dirs == [res.install_dir_name], f"trial {trial} unexpected app dirs: {app_dirs}"
        assert (data_dir / "app" / res.install_dir_name / "data" / "rand.bin").read_bytes() == blob


@_launcher_test
def test_killed_mid_unpack_leaves_no_complete_folder_and_next_start_cleans_up(built_binaries, tmp_path):
    """Killing a launcher mid-unpack leaves no target folder; a later start removes the orphan,
    while never touching an active launcher's staging folder."""
    # ~18 MiB of incompressible data across 12 files gives a reliable window to kill mid-unpack.
    extra = {f"chunks/c{i:02d}.bin": os.urandom(1536 * 1024) for i in range(12)}
    src = _make_payload_dir(tmp_path / "src", built_binaries["stub"], extra)
    packed = tmp_path / "ElmerStudio-1.5.0-windows-x64.exe"
    res = winpack.pack(built_binaries["launcher"], src, packed, version="1.5.0", compress_level=1)

    data_dir = tmp_path / "data"
    rec_dir = tmp_path / "rec"
    app_dir = data_dir / "app"
    target_dir = app_dir / res.install_dir_name

    proc = subprocess.Popen(
        [str(packed), "--quit-after", "1"],
        env=_isolated_env(data_dir, rec_dir),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    killed_mid = False
    try:
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline and proc.poll() is None:
            if app_dir.is_dir():
                staging = [p for p in app_dir.iterdir() if p.is_dir() and p.name.startswith(".unpack-")]
                if staging:
                    proc.kill()
                    proc.wait(timeout=10)
                    killed_mid = True
                    break
            time.sleep(0.002)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)

    assert killed_mid, "Did not observe staging folder before unpack finished"
    assert not target_dir.exists(), "Killed unpack must never leave a published target folder"
    orphans = [p for p in app_dir.iterdir() if p.is_dir() and p.name.startswith(".unpack-")]
    assert orphans, "Expected an abandoned .unpack-* folder after mid-unpack kill"

    # Also simulate a second live launcher's staging folder (locked .unpack-active.lock held exclusively).
    live_staging = app_dir / ".unpack-live-other"
    live_staging.mkdir()
    (live_staging / "keep.txt").write_text("still unpacking", encoding="utf-8")
    live_lock = app_dir / ".unpack-live-other.lock"
    h_live = ctypes.windll.kernel32.CreateFileW(
        str(live_lock), 0x40000000 | 0x00010000, 0, None, 2, 0x04000000, None
    )  # GENERIC_WRITE | DELETE, share=0, CREATE_ALWAYS, FILE_FLAG_DELETE_ON_CLOSE
    assert h_live != wintypes.HANDLE(-1).value, "Failed to create exclusive live staging lock"
    try:
        r = subprocess.run([str(packed), "--quit-after", "1"],
                           env=_isolated_env(data_dir, rec_dir),
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        assert target_dir.is_dir() and (target_dir / ".elmerstudio-ready").is_file()
        for o in orphans:
            assert not o.exists(), f"Abandoned staging folder was not cleaned up: {o}"
        assert (live_staging / "keep.txt").is_file(), "Active launcher's staging folder was wrongly removed"
    finally:
        ctypes.windll.kernel32.CloseHandle(h_live)


@_launcher_test
def test_file_removed_or_truncated_afterwards_is_repaired(built_binaries, tmp_path):
    """If a file is deleted or altered in size (e.g. by antivirus), the next start repairs it."""
    payload_bytes = b"important-dll-contents-1234567890"
    src = _make_payload_dir(tmp_path / "src", built_binaries["stub"], {"libs/core.dat": payload_bytes})
    packed = tmp_path / "ElmerStudio-1.5.0-windows-x64.exe"
    res = winpack.pack(built_binaries["launcher"], src, packed, version="1.5.0")

    data_dir = tmp_path / "data"
    rec_dir = tmp_path / "rec"
    env = _isolated_env(data_dir, rec_dir)
    r1 = subprocess.run([str(packed), "--quit-after", "1"], env=env, capture_output=True, text=True, timeout=60)
    assert r1.returncode == 0, r1.stderr

    target_file = data_dir / "app" / res.install_dir_name / "libs" / "core.dat"
    assert target_file.read_bytes() == payload_bytes

    # Case 1: file deleted
    target_file.unlink()
    r2 = subprocess.run([str(packed), "--quit-after", "1"], env=env, capture_output=True, text=True, timeout=60)
    assert r2.returncode == 0, r2.stderr
    assert target_file.read_bytes() == payload_bytes

    # Case 2: file truncated to wrong size
    target_file.write_bytes(b"short")
    r3 = subprocess.run([str(packed), "--quit-after", "1"], env=env, capture_output=True, text=True, timeout=60)
    assert r3.returncode == 0, r3.stderr
    assert target_file.read_bytes() == payload_bytes


@_launcher_test
def test_damaged_payload_and_unsafe_paths_are_rejected(built_binaries, tmp_path):
    """Damaged payload bytes, damaged footer, and unsafe paths (.., drive letter, absolute) are refused."""
    src = _make_payload_dir(tmp_path / "src", built_binaries["stub"], {"data/a.txt": b"A" * 4096})
    packed = tmp_path / "ElmerStudio-1.5.0-windows-x64.exe"
    res = winpack.pack(built_binaries["launcher"], src, packed, version="1.5.0")

    # 1. Flip a byte inside the compressed payload data.
    corrupt_data = tmp_path / "corrupt_data.exe"
    raw = bytearray(packed.read_bytes())
    raw[res.payload_offset + 10] ^= 0xFF
    corrupt_data.write_bytes(raw)
    d1 = tmp_path / "d1"
    r1 = subprocess.run([str(corrupt_data), "--quit-after", "1"],
                        env=_isolated_env(d1, tmp_path / "r1"),
                        capture_output=True, text=True, timeout=60)
    assert r1.returncode != 0
    assert "damaged" in r1.stderr.lower() or "checksum" in r1.stderr.lower() or "zlib" in r1.stderr.lower(), r1.stderr
    assert not (d1 / "app" / res.install_dir_name).exists()

    # 2. Corrupt the footer magic.
    corrupt_magic = tmp_path / "corrupt_magic.exe"
    raw2 = bytearray(packed.read_bytes())
    raw2[-winpack.FOOTER_SIZE] ^= 0xFF
    corrupt_magic.write_bytes(raw2)
    r2 = subprocess.run([str(corrupt_magic), "--quit-after", "1"],
                        env=_isolated_env(tmp_path / "d2", tmp_path / "r2"),
                        capture_output=True, text=True, timeout=60)
    assert r2.returncode != 0
    assert "payload" in r2.stderr.lower(), r2.stderr

    # 3. Hand-craft payloads with unsafe relative paths (bypassing pack.py) and confirm launcher refuses them.
    launcher_bytes = built_binaries["launcher"].read_bytes()
    for bad_path in (b"../escape.txt", b"sub/../../escape.txt", b"C:/Windows/evil.txt", b"/abs/evil.txt"):
        comp_stub = zlib.compress(b"stub")
        comp_bad = zlib.compress(b"evil")
        t0 = winpack.ENTRY_HEADER.pack(len(b"ElmerStudio.exe"), 0, zlib.crc32(b"stub") & 0xFFFFFFFF,
                                       4, len(comp_stub), 0) + b"ElmerStudio.exe"
        t1 = winpack.ENTRY_HEADER.pack(len(bad_path), 0, zlib.crc32(b"evil") & 0xFFFFFFFF,
                                       4, len(comp_bad), len(comp_stub)) + bad_path
        table = t0 + t1
        payload_body = comp_stub + comp_bad + table
        digest = hashlib.sha256(payload_body).digest()
        footer = winpack.FOOTER_STRUCT.pack(
            winpack.MAGIC, winpack.FORMAT_VERSION, 2, len(launcher_bytes),
            len(comp_stub) + len(comp_bad), len(table), 8, digest, winpack.validate_version("1.0.0"),
        )
        evil_exe = tmp_path / f"evil_{abs(hash(bad_path))}.exe"
        evil_exe.write_bytes(launcher_bytes + payload_body + footer)
        dd = tmp_path / f"evil_data_{abs(hash(bad_path))}"
        re_bad = subprocess.run([str(evil_exe), "--quit-after", "1"],
                                env=_isolated_env(dd, tmp_path / "r_evil"),
                                capture_output=True, text=True, timeout=60)
        assert re_bad.returncode != 0, f"Launcher failed to reject {bad_path!r}"
        assert "unsafe" in re_bad.stderr.lower() or "invalid" in re_bad.stderr.lower(), re_bad.stderr
        assert not (dd / "escape.txt").exists()


@_launcher_test
def test_unwritable_folder_and_insufficient_disk_space(built_binaries, tmp_path):
    """Unwritable ELMERSTUDIO_DATA and insufficient disk space fail non-zero with clear stderr text."""
    src = _make_payload_dir(tmp_path / "src", built_binaries["stub"])
    packed = tmp_path / "ElmerStudio-1.5.0-windows-x64.exe"
    res = winpack.pack(built_binaries["launcher"], src, packed, version="1.5.0")

    # 1. Path under a regular file cannot be created as a directory.
    blocker = tmp_path / "blocker_file"
    blocker.write_text("not a directory", encoding="utf-8")
    r_block = subprocess.run([str(packed), "--quit-after", "1"],
                             env=_isolated_env(blocker / "sub", tmp_path / "r_block"),
                             capture_output=True, text=True, timeout=60)
    assert r_block.returncode != 0
    assert "CreateDirectoryW" in r_block.stderr, r_block.stderr
    assert "blocker_file" in r_block.stderr, r_block.stderr

    # 2. Existing file at <data_dir>\app prevents creating the application folder.
    app_file_data = tmp_path / "app_is_file"
    app_file_data.mkdir()
    (app_file_data / "app").write_text("file blocking app dir", encoding="utf-8")
    r_appf = subprocess.run([str(packed), "--quit-after", "1"],
                            env=_isolated_env(app_file_data, tmp_path / "r_appf"),
                            capture_output=True, text=True, timeout=60)
    assert r_appf.returncode != 0
    assert "CreateDirectoryW" in r_appf.stderr, r_appf.stderr
    assert "app_is_file" in r_appf.stderr, r_appf.stderr

    # 3. Existing <app> folder where the lock file cannot be opened (exclusive lock / unwritable).
    locked_data = tmp_path / "locked_data"
    (locked_data / "app").mkdir(parents=True)
    lock_file = locked_data / "app" / f".{res.install_dir_name}.lock"
    h_lock = ctypes.windll.kernel32.CreateFileW(
        str(lock_file), 0x40000000, 0, None, 2, 0x80, None
    )  # GENERIC_WRITE, share=0, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL
    assert h_lock != wintypes.HANDLE(-1).value
    try:
        r_lock = subprocess.run([str(packed), "--quit-after", "1"],
                                env=_isolated_env(locked_data, tmp_path / "r_lock"),
                                capture_output=True, text=True, timeout=60)
        assert r_lock.returncode != 0
        assert "CreateFileW" in r_lock.stderr, r_lock.stderr
        assert "locked_data" in r_lock.stderr, r_lock.stderr
    finally:
        ctypes.windll.kernel32.CloseHandle(h_lock)

    # 4. Existing directory with write access denied via icacls (when DACL edits are permitted).
    denied_dir = tmp_path / "denied_dir"
    (denied_dir / "app").mkdir(parents=True)
    user = os.environ.get("USERNAME") or os.environ.get("USER")
    if user:
        acl = subprocess.run(["icacls", str(denied_dir / "app"), "/deny", f"{user}:(OI)(CI)(W,AD,WD)"],
                             capture_output=True, timeout=30)
        if acl.returncode == 0:
            try:
                r_deny = subprocess.run([str(packed), "--quit-after", "1"],
                                        env=_isolated_env(denied_dir, tmp_path / "r_deny"),
                                        capture_output=True, text=True, timeout=60)
                assert r_deny.returncode != 0
                assert "denied_dir" in r_deny.stderr, r_deny.stderr
                assert "error 5" in r_deny.stderr.lower() or "access" in r_deny.stderr.lower(), r_deny.stderr
            finally:
                subprocess.run(["icacls", str(denied_dir / "app"), "/remove:d", user],
                               check=False, capture_output=True, timeout=30)

    # 5. Insufficient disk space: craft a valid-table payload claiming 100 TiB uncompressed.
    launcher_bytes = built_binaries["launcher"].read_bytes()
    huge_raw = 100 * (1024 ** 4)
    comp_dummy = zlib.compress(b"x")
    table = (winpack.ENTRY_HEADER.pack(len(b"ElmerStudio.exe"), 0, 0, huge_raw, len(comp_dummy), 0)
             + b"ElmerStudio.exe")
    body = comp_dummy + table
    digest = hashlib.sha256(body).digest()
    footer = winpack.FOOTER_STRUCT.pack(
        winpack.MAGIC, winpack.FORMAT_VERSION, 1, len(launcher_bytes),
        len(comp_dummy), len(table), huge_raw, digest, winpack.validate_version("1.5.0"),
    )
    huge_exe = tmp_path / "huge.exe"
    huge_exe.write_bytes(launcher_bytes + body + footer)
    d_full = tmp_path / "disk_full_data"
    r_full = subprocess.run([str(huge_exe), "--quit-after", "1"],
                            env=_isolated_env(d_full, tmp_path / "r_full"),
                            capture_output=True, text=True, timeout=60)
    assert r_full.returncode != 0
    assert "disk space" in r_full.stderr.lower(), r_full.stderr
    assert "space needed" in r_full.stderr.lower(), r_full.stderr
    assert "disk_full_data" in r_full.stderr, r_full.stderr


@_launcher_test
def test_data_dir_with_spaces_non_ascii_and_over_260_chars(built_binaries, tmp_path):
    """Works with spaces, non-ASCII letters, and paths exceeding 260 characters."""
    deep_rel = "deep/" + "/".join([f"segment_{i:02d}_abcdefghij" for i in range(6)]) + "/leaf.txt"
    deep_content = b"deep-file-content-ok"
    src = _make_payload_dir(tmp_path / "src", built_binaries["stub"], {deep_rel: deep_content})
    packed = tmp_path / "ElmerStudio-1.5.0-windows-x64.exe"
    res = winpack.pack(built_binaries["launcher"], src, packed, version="1.5.0")

    # 1. Spaces and non-ASCII in ELMERSTUDIO_DATA.
    uni_data = tmp_path / "Elmer Daten café Ω 日本語"
    rep_uni = tmp_path / "rep_uni.json"
    r_uni = subprocess.run(
        [str(packed), "--quit-after", "1"],
        env=_isolated_env(uni_data, tmp_path / "r_uni", STUB_REPORT_FILE=str(rep_uni)),
        capture_output=True, text=True, timeout=60,
    )
    assert r_uni.returncode == 0, r_uni.stderr
    info_uni = json.loads(rep_uni.read_text(encoding="utf-8"))
    assert "café Ω 日本語" in info_uni["exe"]

    # 2. Path > 260 characters (both the executable path and a nested payload file exceed 260 chars).
    long_data = tmp_path
    while len(str(long_data)) < 230:
        long_data = long_data / "long_folder_segment_0123456789"
    target_exe = long_data / "app" / res.install_dir_name / "ElmerStudio.exe"
    deep_target = long_data / "app" / res.install_dir_name / Path(deep_rel)
    assert len(str(target_exe)) > 260, f"target_exe len={len(str(target_exe))}"
    assert len(str(deep_target)) > 320, f"deep_target len={len(str(deep_target))}"

    rep_long = tmp_path / "rep_long.json"
    r_l1 = subprocess.run(
        [str(packed), "--quit-after", "1"],
        env=_isolated_env(long_data, tmp_path / "r_long", STUB_REPORT_FILE=str(rep_long)),
        capture_output=True, text=True, timeout=60,
    )
    assert r_l1.returncode == 0, r_l1.stderr
    # Read via \\?\ prefix from Python too in case LongPathsEnabled is off on the machine.
    deep_long_str = "\\\\?\\" + str(deep_target.resolve())
    assert Path(deep_long_str).read_bytes() == deep_content

    # Second start on the >260 char path.
    r_l2 = subprocess.run(
        [str(packed), "--quit-after", "1"],
        env=_isolated_env(long_data, tmp_path / "r_long"),
        capture_output=True, text=True, timeout=60,
    )
    assert r_l2.returncode == 0, r_l2.stderr


@_launcher_test
def test_old_versions_removed_only_when_unused(built_binaries, tmp_path):
    """Old version folders are removed in the background only when no process runs from them;
    unrelated folders inside app\\ and data_dir are never touched."""
    src_old = _make_payload_dir(tmp_path / "src_old", built_binaries["stub"], {"ver.txt": b"1.0.0"})
    src_new = _make_payload_dir(tmp_path / "src_new", built_binaries["stub"], {"ver.txt": b"2.0.0"})
    old_exe = tmp_path / "ElmerStudio-1.0.0-windows-x64.exe"
    new_exe = tmp_path / "ElmerStudio-2.0.0-windows-x64.exe"
    res_old = winpack.pack(built_binaries["launcher"], src_old, old_exe, version="1.0.0")
    res_new = winpack.pack(built_binaries["launcher"], src_new, new_exe, version="2.0.0")

    data_dir = tmp_path / "data"
    rec_dir = tmp_path / "rec"
    app_dir = data_dir / "app"
    old_dir = app_dir / res_old.install_dir_name
    new_dir = app_dir / res_new.install_dir_name

    # Unrelated folders that must never be touched.
    (data_dir / "solvers").mkdir(parents=True)
    (data_dir / "solvers" / "elmer.txt").write_text("keep solver", encoding="utf-8")
    (app_dir / "custom-user-folder").mkdir(parents=True)
    (app_dir / "custom-user-folder" / "note.txt").write_text("keep note", encoding="utf-8")

    # Start old version and keep it running.
    ready = tmp_path / "old_ready.pid"
    hold = tmp_path / "old_hold.flag"
    hold.write_text("hold", encoding="utf-8")
    old_proc = subprocess.Popen(
        [str(old_exe), "--quit-after", "1"],
        env=_isolated_env(data_dir, rec_dir, STUB_READY_FILE=str(ready), STUB_HOLD_FILE=str(hold)),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 30.0
        while not ready.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready.is_file(), "Old version did not start"
        assert old_dir.is_dir()

        # Run new version while old version is still running: old_dir must NOT be removed.
        r1 = subprocess.run([str(new_exe), "--quit-after", "1"],
                            env=_isolated_env(data_dir, rec_dir),
                            capture_output=True, text=True, timeout=60)
        assert r1.returncode == 0, r1.stderr
        assert new_dir.is_dir()
        assert old_dir.is_dir(), "Running old version folder must not be removed"

        # Stop old version cleanly.
        hold.unlink()
        old_proc.wait(timeout=15)
        assert old_proc.returncode == 0
    finally:
        if hold.exists():
            hold.unlink()
        if old_proc.poll() is None:
            old_proc.kill()
            old_proc.wait(timeout=10)

    # Next start of new version removes the now-unused old version folder and leaves everything else intact.
    r2 = subprocess.run([str(new_exe), "--quit-after", "1"],
                        env=_isolated_env(data_dir, rec_dir),
                        capture_output=True, text=True, timeout=60)
    assert r2.returncode == 0, r2.stderr
    assert not old_dir.exists(), "Unused old version folder was not removed"
    assert new_dir.is_dir()
    assert (data_dir / "solvers" / "elmer.txt").read_text(encoding="utf-8") == "keep solver"
    assert (app_dir / "custom-user-folder" / "note.txt").read_text(encoding="utf-8") == "keep note"


@_launcher_test
def test_junction_inside_app_left_alone(built_binaries, tmp_path):
    """A directory junction inside app\\ matching the version-folder pattern is never followed or removed."""
    src_new = _make_payload_dir(tmp_path / "src_new", built_binaries["stub"], {"ver.txt": b"2.0.0"})
    new_exe = tmp_path / "ElmerStudio-2.0.0-windows-x64.exe"
    winpack.pack(built_binaries["launcher"], src_new, new_exe, version="2.0.0")

    data_dir = tmp_path / "data"
    rec_dir = tmp_path / "rec"
    app_dir = data_dir / "app"
    app_dir.mkdir(parents=True)

    outside = tmp_path / "outside_target"
    outside.mkdir()
    (outside / "precious.txt").write_text("do not delete", encoding="utf-8")
    junction = app_dir / "0.9.0-abcdef012345"
    mk = subprocess.run(["cmd", "/c", "mklink", "/J", str(junction), str(outside)],
                        capture_output=True, text=True, timeout=30)
    assert mk.returncode == 0, f"mklink /J failed ({mk.returncode}): {mk.stdout}{mk.stderr}"
    assert junction.exists()

    r = subprocess.run([str(new_exe), "--quit-after", "1"],
                       env=_isolated_env(data_dir, rec_dir),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert junction.exists(), "Junction inside app\\ was removed"
    assert (outside / "precious.txt").read_text(encoding="utf-8") == "do not delete"


@_launcher_test
def test_pack_rejects_invalid_paths_and_versions(built_binaries, tmp_path):
    """pack.py validates versions and relative paths before writing an archive."""
    for bad_ver in ("", ".1.0", "1.0/2", "a" * 32, "1.0 2"):
        with pytest.raises(ValueError):
            winpack.validate_version(bad_ver)
    for bad_rel in ("", "/abs", "a/", "../x", "a/../b", "a/./b", "C:foo", "a\\b", "a//b"):
        with pytest.raises(ValueError):
            winpack.validate_rel_path(bad_rel)


def _terminate_pid(pid: int) -> None:
    h = ctypes.windll.kernel32.OpenProcess(0x0001, False, pid)  # PROCESS_TERMINATE
    if h:
        try:
            ctypes.windll.kernel32.TerminateProcess(h, 1)
        finally:
            ctypes.windll.kernel32.CloseHandle(h)


def _windows_of_pid(pid: int) -> list[tuple[int, str, bool]]:
    """Return [(hwnd, class_name, visible)] for all top-level windows owned by pid."""
    user32 = ctypes.windll.user32
    found: list[tuple[int, str, bool]] = []
    cb_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd, _lp):
        wpid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(wpid))
        if wpid.value == pid:
            cls = ctypes.create_unicode_buffer(256)
            user32.GetClassNameW(hwnd, cls, 256)
            found.append((int(hwnd), cls.value, bool(user32.IsWindowVisible(hwnd))))
        return True

    user32.EnumWindows(cb_type(_cb), 0)
    return found


class _OVERLAPPED(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_void_p),
        ("InternalHigh", ctypes.c_void_p),
        ("Offset", wintypes.DWORD),
        ("OffsetHigh", wintypes.DWORD),
        ("hEvent", wintypes.HANDLE),
    ]


@_launcher_test
def test_child_spawned_by_studio_survives_normal_exit_and_dies_on_launcher_kill(built_binaries, tmp_path):
    """Programs opened by Studio survive normal exit; killing the launcher ends Studio and its children."""
    src = _make_payload_dir(tmp_path / "src", built_binaries["stub"])
    packed = tmp_path / "ElmerStudio-1.5.0-windows-x64.exe"
    winpack.pack(built_binaries["launcher"], src, packed, version="1.5.0")

    data_dir = tmp_path / "data"
    rec_dir = tmp_path / "rec"

    # Part 1: normal exit -> grandchild spawned by stub lives on after launcher exits.
    g_hold = tmp_path / "grand_hold.flag"
    g_pid_file = tmp_path / "grand.pid"
    g_hold.write_text("hold", encoding="utf-8")
    g_pid = None
    try:
        r = subprocess.run(
            [str(packed), "--quit-after", "1"],
            env=_isolated_env(
                data_dir, rec_dir,
                STUB_SPAWN_HOLD_FILE=str(g_hold),
                STUB_SPAWN_PID_FILE=str(g_pid_file),
            ),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
        )
        assert r.returncode == 0
        assert g_pid_file.is_file(), "Stub did not spawn grandchild"
        g_pid = int(g_pid_file.read_text(encoding="utf-8").strip())
        time.sleep(0.2)
        assert _pid_alive(g_pid), f"Grandchild pid {g_pid} was killed when Studio exited normally"
    finally:
        if g_hold.exists():
            g_hold.unlink()
        if g_pid is not None:
            deadline = time.monotonic() + 5.0
            while _pid_alive(g_pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            if _pid_alive(g_pid):
                _terminate_pid(g_pid)

    # Part 2: killed launcher -> both stub and grandchild die together.
    s_ready = tmp_path / "stub2.pid"
    s_hold = tmp_path / "stub2_hold.flag"
    g_hold2 = tmp_path / "grand2_hold.flag"
    g_pid_file2 = tmp_path / "grand2.pid"
    s_hold.write_text("hold", encoding="utf-8")
    g_hold2.write_text("hold", encoding="utf-8")
    g_pid2 = None
    proc = subprocess.Popen(
        [str(packed), "--quit-after", "1"],
        env=_isolated_env(
            data_dir, rec_dir,
            STUB_READY_FILE=str(s_ready),
            STUB_HOLD_FILE=str(s_hold),
            STUB_SPAWN_HOLD_FILE=str(g_hold2),
            STUB_SPAWN_PID_FILE=str(g_pid_file2),
        ),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 30.0
        while (not s_ready.is_file() or not g_pid_file2.is_file()) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert s_ready.is_file() and g_pid_file2.is_file(), "Stub or grandchild did not start"
        s_pid = int(s_ready.read_text(encoding="utf-8").strip())
        g_pid2 = int(g_pid_file2.read_text(encoding="utf-8").strip())
        assert _pid_alive(s_pid) and _pid_alive(g_pid2)

        proc.kill()
        proc.wait(timeout=10)

        deadline = time.monotonic() + 10.0
        while (_pid_alive(s_pid) or _pid_alive(g_pid2)) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _pid_alive(s_pid), f"Stub pid {s_pid} survived launcher kill"
        assert not _pid_alive(g_pid2), f"Grandchild pid {g_pid2} survived launcher kill"
    finally:
        for f in (s_hold, g_hold2):
            if f.exists():
                f.unlink()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        if g_pid2 is not None and _pid_alive(g_pid2):
            _terminate_pid(g_pid2)


@_launcher_test
def test_error_dialog_closes_progress_window_first(built_binaries, tmp_path):
    """When unpacking fails interactively, the progress window is closed before the error MessageBox opens."""
    src = _make_payload_dir(
        tmp_path / "src", built_binaries["stub"],
        {"a_first.bin": b"A" * (64 * 1024), "z_last.bin": os.urandom(64 * 1024)},
    )
    packed = tmp_path / "ElmerStudio-1.5.0-windows-x64.exe"
    res = winpack.pack(built_binaries["launcher"], src, packed, version="1.5.0")
    info = winpack.inspect_packed(packed)
    last_entry = max(info["entries"], key=lambda e: e["data_offset"])
    assert last_entry["path"] == "z_last.bin"

    # Flip bytes inside the last entry's compressed stream so earlier files unpack first with progress open.
    raw = bytearray(packed.read_bytes())
    corrupt_at = res.payload_offset + last_entry["data_offset"] + min(16, last_entry["comp_size"] - 1)
    raw[corrupt_at] ^= 0xFF
    damaged = tmp_path / "damaged_last.exe"
    damaged.write_bytes(raw)

    data_dir = tmp_path / "data"
    rec_dir = tmp_path / "rec"
    WM_CLOSE = 0x0010
    # DETACHED_PROCESS + close_fds=True gives no inherited stderr handle (like launching from Explorer),
    # even when pytest itself runs with stderr redirected to a pipe or file.
    proc = subprocess.Popen(
        [str(damaged)],
        env=_isolated_env(data_dir, rec_dir),
        stdin=None,
        stdout=None,
        stderr=None,
        close_fds=True,
        creationflags=subprocess.DETACHED_PROCESS,
    )
    try:
        deadline = time.monotonic() + 20.0
        wins: list[tuple[int, str, bool]] = []
        msgbox_hwnds: list[int] = []
        while time.monotonic() < deadline and proc.poll() is None:
            wins = _windows_of_pid(proc.pid)
            msgbox_hwnds = [h for h, cls, vis in wins if cls == "#32770" and vis]
            if msgbox_hwnds:
                break
            time.sleep(0.05)

        assert msgbox_hwnds, f"Expected error MessageBox (#32770), saw windows={wins} rc={proc.poll()}"
        progress_wins = [(h, vis) for h, cls, vis in wins if cls == "ElmerStudioUnpackProgress"]
        assert not progress_wins, f"Progress window still open behind error dialog: {wins}"

        for h in msgbox_hwnds:
            ctypes.windll.user32.PostMessageW(wintypes.HWND(h), WM_CLOSE, 0, 0)
        rc = proc.wait(timeout=10)
        assert rc != 0
    finally:
        for h, _cls, _vis in _windows_of_pid(proc.pid):
            ctypes.windll.user32.PostMessageW(wintypes.HWND(h), WM_CLOSE, 0, 0)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)


@_launcher_test
def test_publish_retries_when_file_held_by_scanner_and_fails_on_timeout(built_binaries, tmp_path):
    """A transient file handle held during unpack does not fail publish; a permanent hold times out cleanly."""
    extra = {
        "a_first.bin": b"F" * 4096,
        "m_mid.bin": os.urandom(2 * 1024 * 1024),
        "z_last.bin": os.urandom(2 * 1024 * 1024),
    }
    src = _make_payload_dir(tmp_path / "src", built_binaries["stub"], extra)

    def _spawn_scanner_holder(app_dir: Path, hold_seconds: float | None, stop_event: threading.Event,
                              held_event: threading.Event) -> threading.Thread:
        def _watch():
            h = wintypes.HANDLE(-1).value
            try:
                staging_dir: Path | None = None
                while not stop_event.is_set():
                    if app_dir.is_dir():
                        cands = [p for p in app_dir.iterdir() if p.is_dir() and p.name.startswith(".unpack-")]
                        for d in cands:
                            first = d / "a_first.bin"
                            if first.is_file():
                                # Open without FILE_SHARE_DELETE: blocks parent folder rename on Windows.
                                cand_h = ctypes.windll.kernel32.CreateFileW(
                                    str(first), 0x80000000, 0x00000001 | 0x00000002, None, 3, 0x80, None
                                )
                                if cand_h != wintypes.HANDLE(-1).value:
                                    h = cand_h
                                    staging_dir = d
                                    held_event.set()
                                    break
                        if staging_dir is not None:
                            break
                    time.sleep(0.005)
                if staging_dir is None:
                    return
                if hold_seconds is None:
                    stop_event.wait(timeout=30.0)
                else:
                    # Wait until the last file and marker are written, then keep holding for hold_seconds.
                    deadline = time.monotonic() + 20.0
                    while time.monotonic() < deadline and not stop_event.is_set():
                        if (staging_dir / ".elmerstudio-ready").is_file():
                            break
                        time.sleep(0.02)
                    time.sleep(hold_seconds)
            finally:
                if h != wintypes.HANDLE(-1).value:
                    ctypes.windll.kernel32.CloseHandle(wintypes.HANDLE(h))

        t = threading.Thread(target=_watch, daemon=True)
        t.start()
        return t

    # Part 1: scanner releases handle 2.0 s after unpacking finishes -> start succeeds.
    packed = tmp_path / "ElmerStudio-1.5.0-windows-x64.exe"
    res = winpack.pack(built_binaries["launcher"], src, packed, version="1.5.0", compress_level=1)
    data1 = tmp_path / "data1"
    rec1 = tmp_path / "rec1"
    stop1 = threading.Event()
    held1 = threading.Event()
    wt1 = _spawn_scanner_holder(data1 / "app", 2.0, stop1, held1)
    try:
        r1 = subprocess.run([str(packed), "--quit-after", "1"],
                            env=_isolated_env(data1, rec1),
                            capture_output=True, text=True, timeout=60)
    finally:
        stop1.set()
        wt1.join(timeout=10)
    assert held1.is_set(), "Watcher never acquired handle on a_first.bin in .unpack-*"
    assert r1.returncode == 0, f"Transient scanner hold failed publish: {r1.stderr}"
    assert (data1 / "app" / res.install_dir_name / "z_last.bin").is_file()

    # Part 2: file held permanently with shortened timeout -> fails cleanly after retrying, no target folder.
    short_launcher = winpack.build_launcher(
        tmp_path / "short_launcher.exe",
        toolchain=_TOOLCHAIN,
        extra_cflags=("-DPUBLISH_RENAME_TIMEOUT_MS=800",),
    )
    packed_short = tmp_path / "ElmerStudio-1.5.0-short.exe"
    res2 = winpack.pack(short_launcher, src, packed_short, version="1.5.0", compress_level=1)
    data2 = tmp_path / "data2"
    rec2 = tmp_path / "rec2"
    stop2 = threading.Event()
    held2 = threading.Event()
    wt2 = _spawn_scanner_holder(data2 / "app", None, stop2, held2)
    try:
        t0 = time.perf_counter()
        r2 = subprocess.run([str(packed_short), "--quit-after", "1"],
                            env=_isolated_env(data2, rec2),
                            capture_output=True, text=True, timeout=60)
        dt2 = time.perf_counter() - t0
    finally:
        stop2.set()
        wt2.join(timeout=10)
    assert held2.is_set(), "Watcher never acquired permanent handle on a_first.bin"
    assert r2.returncode != 0
    assert dt2 >= 0.7, f"Publish did not retry up to timeout (finished in {dt2:.3f}s)"
    assert res2.install_dir_name in r2.stderr, r2.stderr
    assert "MoveFileExW" in r2.stderr, r2.stderr
    assert "error 5" in r2.stderr.lower() or "error 32" in r2.stderr.lower(), r2.stderr
    assert not (data2 / "app" / res2.install_dir_name).exists()


@_launcher_test
def test_cleanup_respects_byte1_shared_lock_and_live_repair_does_not_wait(built_binaries, tmp_path):
    """Byte-1 shared lock protects an idle version folder from cleanup; repair takes byte 0 without waiting."""
    src_old = _make_payload_dir(tmp_path / "src_old", built_binaries["stub"], {"ver.txt": b"1.0.0"})
    src_new = _make_payload_dir(
        tmp_path / "src_new", built_binaries["stub"],
        {"ver.txt": b"2.0.0", "libs/core.dat": b"core-payload-data-200"},
    )
    old_exe = tmp_path / "ElmerStudio-1.0.0-windows-x64.exe"
    new_exe = tmp_path / "ElmerStudio-2.0.0-windows-x64.exe"
    res_old = winpack.pack(built_binaries["launcher"], src_old, old_exe, version="1.0.0")
    res_new = winpack.pack(built_binaries["launcher"], src_new, new_exe, version="2.0.0")

    data_dir = tmp_path / "data"
    rec_dir = tmp_path / "rec"
    app_dir = data_dir / "app"
    old_dir = app_dir / res_old.install_dir_name
    new_dir = app_dir / res_new.install_dir_name

    # Unpack old version and let it exit so no process runs from old_dir.
    r0 = subprocess.run([str(old_exe), "--quit-after", "1"],
                        env=_isolated_env(data_dir, rec_dir),
                        capture_output=True, text=True, timeout=60)
    assert r0.returncode == 0, r0.stderr
    assert old_dir.is_dir()

    # Part 1: Hold byte 1 SHARED on old version's lock file from Python -> new version must leave old_dir.
    old_lock = app_dir / f".{res_old.install_dir_name}.lock"
    k32 = ctypes.windll.kernel32
    h_lock = k32.CreateFileW(str(old_lock), 0x80000000 | 0x40000000, 0x1 | 0x2, None, 4, 0x2, None)
    assert h_lock != wintypes.HANDLE(-1).value
    ov = _OVERLAPPED()
    ov.Offset = 1
    assert k32.LockFileEx(wintypes.HANDLE(h_lock), 0, 0, 1, 0, ctypes.byref(ov)), "LockFileEx byte 1 shared failed"
    try:
        r1 = subprocess.run([str(new_exe), "--quit-after", "1"],
                            env=_isolated_env(data_dir, rec_dir),
                            capture_output=True, text=True, timeout=60)
        assert r1.returncode == 0, r1.stderr
        assert new_dir.is_dir()
        assert old_dir.is_dir(), "Cleanup removed old version folder while byte 1 shared lock was held"
    finally:
        k32.UnlockFileEx(wintypes.HANDLE(h_lock), 0, 1, 0, ctypes.byref(ov))
        k32.CloseHandle(wintypes.HANDLE(h_lock))

    # After releasing byte 1, the next start removes old_dir and keeps the lock file on disk.
    r2 = subprocess.run([str(new_exe), "--quit-after", "1"],
                        env=_isolated_env(data_dir, rec_dir),
                        capture_output=True, text=True, timeout=60)
    assert r2.returncode == 0, r2.stderr
    assert not old_dir.exists(), "Old version folder was not removed after byte 1 lock release"
    assert old_lock.is_file(), "Lock file must not be deleted by cleanup"

    # Part 2: Instance A runs (holding byte 1 shared), a file is deleted, Instance B repairs and runs without waiting.
    ready_a = tmp_path / "a_ready.pid"
    hold_a = tmp_path / "a_hold.flag"
    hold_a.write_text("hold", encoding="utf-8")
    proc_a = subprocess.Popen(
        [str(new_exe), "--quit-after", "1"],
        env=_isolated_env(data_dir, rec_dir, STUB_READY_FILE=str(ready_a), STUB_HOLD_FILE=str(hold_a)),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 30.0
        while not ready_a.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready_a.is_file(), "Instance A did not start"
        pid_a = int(ready_a.read_text(encoding="utf-8").strip())
        assert _pid_alive(pid_a)

        core_file = new_dir / "libs" / "core.dat"
        core_file.unlink()
        assert not core_file.exists()

        t0 = time.perf_counter()
        r_b = subprocess.run([str(new_exe), "--quit-after", "1"],
                             env=_isolated_env(data_dir, rec_dir),
                             capture_output=True, text=True, timeout=15)
        dt_b = time.perf_counter() - t0
        assert r_b.returncode == 0, r_b.stderr
        assert dt_b < 10.0, f"Instance B waited too long ({dt_b:.2f}s) while Instance A held byte 1"
        assert core_file.read_bytes() == b"core-payload-data-200"
        assert proc_a.poll() is None and _pid_alive(pid_a), "Instance A was disturbed by Instance B's repair"

        hold_a.unlink()
        proc_a.wait(timeout=15)
        assert proc_a.returncode == 0
    finally:
        if hold_a.exists():
            hold_a.unlink()
        if proc_a.poll() is None:
            proc_a.kill()
            proc_a.wait(timeout=10)


def _read_version_strings(exe_path: Path) -> dict[str, str]:
    """Read VS_VERSION_INFO string fields from a Windows PE file via version.dll."""
    ver = ctypes.windll.version
    ver.GetFileVersionInfoSizeW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
    ver.GetFileVersionInfoSizeW.restype = wintypes.DWORD
    ver.GetFileVersionInfoW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
    ver.GetFileVersionInfoW.restype = wintypes.BOOL
    ver.VerQueryValueW.argtypes = [
        ctypes.c_void_p, wintypes.LPCWSTR,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint),
    ]
    ver.VerQueryValueW.restype = wintypes.BOOL

    handle = wintypes.DWORD(0)
    size = ver.GetFileVersionInfoSizeW(str(exe_path), ctypes.byref(handle))
    if size == 0:
        return {}
    buf = ctypes.create_string_buffer(size)
    if not ver.GetFileVersionInfoW(str(exe_path), 0, size, buf):
        return {}
    out: dict[str, str] = {}
    for field in ("FileVersion", "ProductVersion", "ProductName", "FileDescription"):
        ptr = ctypes.c_void_p()
        length = ctypes.c_uint(0)
        sub = f"\\StringFileInfo\\040904b0\\{field}"
        if ver.VerQueryValueW(buf, sub, ctypes.byref(ptr), ctypes.byref(length)) and ptr.value and length.value:
            out[field] = ctypes.wstring_at(ptr.value).rstrip("\x00")
    return out


@_launcher_test
def test_launcher_sets_env_embeds_version_info_and_cxx_discovery(built_binaries, tmp_path, monkeypatch):
    """Launcher passes ELMERSTUDIO_LAUNCHER to child, embeds version metadata, and find_toolchain works via CXX."""
    # Verify find_toolchain() discovers gcc + libz.a through CXX (as release.yml sets it).
    gxx = _TOOLCHAIN.gcc.with_name("g++.exe")
    if gxx.is_file():
        monkeypatch.delenv("CC", raising=False)
        monkeypatch.setenv("CXX", str(gxx))
        tc_via_cxx = winpack.find_toolchain()
        assert tc_via_cxx is not None
        assert tc_via_cxx.gcc.resolve() == _TOOLCHAIN.gcc.resolve()
        assert tc_via_cxx.libz.is_file()

    ver_launcher = winpack.build_launcher(
        tmp_path / "ver_launcher.exe",
        toolchain=_TOOLCHAIN,
        version="1.5.2",
    )
    meta = _read_version_strings(ver_launcher)
    assert meta.get("ProductName") == "Elmer Studio", meta
    assert meta.get("FileDescription") == "Elmer Studio", meta
    assert meta.get("FileVersion") == "1.5.2", meta
    assert meta.get("ProductVersion") == "1.5.2", meta

    src = _make_payload_dir(tmp_path / "src", built_binaries["stub"])
    packed = tmp_path / "ElmerStudio-1.5.2-windows-x64.exe"
    winpack.pack(ver_launcher, src, packed, version="1.5.2")

    report = tmp_path / "env_report.json"
    r = subprocess.run(
        [str(packed), "--quit-after", "1"],
        env=_isolated_env(tmp_path / "data", tmp_path / "rec", STUB_REPORT_FILE=str(report)),
        capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, r.stderr
    info = json.loads(report.read_text(encoding="utf-8"))
    assert Path(info["launcher_env"]).resolve() == packed.resolve()


@_launcher_test
def test_win_taskbar_relaunch_properties_roundtrip(tmp_path, monkeypatch):
    """Taskbar AppUserModelID and relaunch properties are written to a real window and read back."""
    from elmerstudio.ui import win_taskbar

    user32 = ctypes.windll.user32
    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
    ]
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    user32.DestroyWindow.restype = wintypes.BOOL

    hwnd = user32.CreateWindowExW(0, "STATIC", "ElmerStudioTest", 0, 0, 0, 100, 100, None, None, None, None)
    assert hwnd, "CreateWindowExW failed"
    try:
        # With ELMERSTUDIO_LAUNCHER unset: nothing is written.
        monkeypatch.delenv("ELMERSTUDIO_LAUNCHER", raising=False)
        win_taskbar.apply_window_relaunch_properties(int(hwnd))
        assert win_taskbar.read_window_app_properties(int(hwnd)) == {}

        # With ELMERSTUDIO_LAUNCHER set: process AppID and all four relaunch properties are written.
        fake_launcher = str(tmp_path / "Downloads" / "ElmerStudio-1.5.2-windows-x64.exe")
        monkeypatch.setenv("ELMERSTUDIO_LAUNCHER", fake_launcher)
        assert win_taskbar.set_process_app_id() is True
        assert win_taskbar.get_process_app_id() == win_taskbar.APP_USER_MODEL_ID

        assert win_taskbar.apply_window_relaunch_properties(int(hwnd)) is True
        props = win_taskbar.read_window_app_properties(int(hwnd))
        assert props == {
            "id": "AltElmer.ElmerStudio",
            "relaunch_command": f'"{fake_launcher}"',
            "relaunch_display_name": "Elmer Studio",
            "relaunch_icon": f"{fake_launcher},0",
        }, props

        # An invalid HWND never raises.
        assert win_taskbar.apply_window_relaunch_properties(0) is False
    finally:
        user32.DestroyWindow(hwnd)
