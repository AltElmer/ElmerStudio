"""Build the Windows self-unpacking launcher and attach a one-folder build to it.

Payload format appended after the launcher PE executable (all integers little-endian):

    [launcher.exe bytes]                          0 .. payload_offset - 1
    [entry 0..N-1 zlib-compressed data blocks]    payload_offset .. payload_offset + table_offset - 1
    [entry table: N variable-length records]      payload_offset + table_offset .. footer_offset - 1
        uint16  path_len       UTF-8 byte length of the relative POSIX path (1..4096)
        uint16  flags          reserved, must be 0
        uint32  crc32          IEEE 802.3 CRC-32 of the uncompressed bytes
        uint64  raw_size       uncompressed byte length
        uint64  comp_size      compressed byte length
        uint64  data_offset    offset of compressed bytes relative to payload_offset
        bytes   path_utf8      relative path with '/' separators, no NUL terminator
    [footer: 112 bytes]                           file_size - 112 .. file_size - 1
        char[8]  magic          "ESPACK01"
        uint32   format_version 1
        uint32   file_count     number of entries (>= 1)
        uint64   payload_offset byte offset where entry 0 compressed data begins
        uint64   table_offset   byte offset of the entry table relative to payload_offset
        uint64   table_size     byte length of the entry table
        uint64   total_raw_size sum of raw_size across all entries
        byte[32] payload_sha256 SHA-256 over [payload_offset, footer_offset)
        char[32] version        NUL-padded ASCII version string (1..31 chars)

The launcher unpacks once into ``<data_dir>\\app\\<version>-<first 12 hex of payload_sha256>`` and runs
``ElmerStudio.exe`` there on every start.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import zlib

HERE = Path(__file__).resolve().parent
LAUNCHER_SRC = HERE / "launcher.c"
LAUNCHER_MANIFEST = HERE / "launcher.manifest"

MAGIC = b"ESPACK01"
FORMAT_VERSION = 1
ENTRY_HEADER = struct.Struct("<HHIQQQ")          # 32 bytes
FOOTER_STRUCT = struct.Struct("<8sIIQQQQ32s32s")  # 112 bytes
FOOTER_SIZE = FOOTER_STRUCT.size
CHUNK = 1 << 20

_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,30}$")
_BAD_PATH_CHARS = set('<>:"|?*\\')


@dataclass(frozen=True)
class Toolchain:
    gcc: Path
    libz: Path
    include_dir: Path | None
    windres: Path | None


@dataclass(frozen=True)
class PackResult:
    output: Path
    version: str
    file_count: int
    total_raw_size: int
    payload_offset: int
    table_offset: int
    table_size: int
    payload_sha256: str

    @property
    def install_dir_name(self) -> str:
        return f"{self.version}-{self.payload_sha256[:12]}"


def _probe_toolchain(gcc_path: Path) -> Toolchain | None:
    if not gcc_path.is_file():
        return None
    prefix = gcc_path.parent.parent
    libz = prefix / "lib" / "libz.a"
    inc = prefix / "include"
    if not (libz.is_file() and (inc / "zlib.h").is_file()):
        # Fall back to asking gcc where libz.a sits in its sysroot.
        try:
            r = subprocess.run([str(gcc_path), "-print-file-name=libz.a"],
                               capture_output=True, text=True, timeout=15)
        except OSError:
            return None
        cand = Path(r.stdout.strip()) if r.returncode == 0 else Path()
        if not cand.is_file():
            return None
        libz = cand.resolve()
        inc = libz.parent.parent / "include"
        if not (inc / "zlib.h").is_file():
            inc = None
        real_gcc = libz.parent.parent / "bin" / "gcc.exe"
        if real_gcc.is_file():
            gcc_path = real_gcc
    else:
        libz = libz.resolve()
    windres = gcc_path.with_name("windres.exe")
    if not windres.is_file():
        windres = libz.parent.parent / "bin" / "windres.exe"
    return Toolchain(gcc=gcc_path, libz=libz, include_dir=inc,
                     windres=windres if windres.is_file() else None)


def find_toolchain() -> Toolchain | None:
    """Find a Windows GCC that comes with static zlib (libz.a + zlib.h)."""
    candidates: list[Path] = []
    if os.environ.get("CC"):
        candidates.append(Path(os.environ["CC"]))
    if os.environ.get("CXX"):
        candidates.append(Path(os.environ["CXX"]).with_name("gcc.exe"))
    which = shutil.which("gcc")
    if which:
        candidates.append(Path(which))
    candidates += [
        Path(r"C:\msys64\ucrt64\bin\gcc.exe"),
        Path(r"C:\msys64\mingw64\bin\gcc.exe"),
        Path(r"C:\ProgramData\mingw64\mingw64\bin\gcc.exe"),
    ]
    seen: set[str] = set()
    for c in candidates:
        key = os.path.normcase(os.path.abspath(str(c)))
        if key in seen:
            continue
        seen.add(key)
        tc = _probe_toolchain(c)
        if tc is not None:
            return tc
    return None


def validate_version(version: str) -> bytes:
    """Validate the version tag and return its 32-byte NUL-padded ASCII encoding."""
    if not isinstance(version, str) or not _VERSION_RE.fullmatch(version):
        raise ValueError(f"Invalid version {version!r}: expected 1..31 ASCII chars in [A-Za-z0-9._+-]")
    raw = version.encode("ascii")
    return raw + b"\x00" * (32 - len(raw))


def validate_rel_path(rel: str) -> bytes:
    """Validate a relative POSIX path for the payload and return its UTF-8 bytes."""
    if not rel or rel.startswith("/") or rel.endswith("/"):
        raise ValueError(f"Payload path must be a non-empty relative path: {rel!r}")
    if any(ch in _BAD_PATH_CHARS or ord(ch) < 0x20 for ch in rel):
        raise ValueError(f"Payload path contains forbidden characters: {rel!r}")
    parts = rel.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise ValueError(f"Payload path contains invalid component {part!r}: {rel!r}")
    encoded = rel.encode("utf-8")
    if len(encoded) > 4096:
        raise ValueError(f"Payload path exceeds 4096 UTF-8 bytes: {rel!r}")
    return encoded


def _version_rc(version: str) -> str:
    """Build a Win32 VS_VERSION_INFO resource block for windres."""
    validate_version(version)
    nums = [int(x) for x in re.findall(r"\d+", version)[:4]]
    while len(nums) < 4:
        nums.append(0)
    quad = ",".join(str(min(n, 65535)) for n in nums)
    return (
        "1 VERSIONINFO\n"
        f"FILEVERSION {quad}\n"
        f"PRODUCTVERSION {quad}\n"
        "FILEOS 0x40004L\n"
        "FILETYPE 0x1L\n"
        "BEGIN\n"
        '  BLOCK "StringFileInfo"\n'
        "  BEGIN\n"
        '    BLOCK "040904B0"\n'
        "    BEGIN\n"
        '      VALUE "CompanyName", "AltElmer\\0"\n'
        '      VALUE "FileDescription", "Elmer Studio\\0"\n'
        f'      VALUE "FileVersion", "{version}\\0"\n'
        '      VALUE "InternalName", "ElmerStudio\\0"\n'
        '      VALUE "OriginalFilename", "ElmerStudio.exe\\0"\n'
        '      VALUE "ProductName", "Elmer Studio\\0"\n'
        f'      VALUE "ProductVersion", "{version}\\0"\n'
        "    END\n"
        "  END\n"
        '  BLOCK "VarFileInfo"\n'
        "  BEGIN\n"
        '    VALUE "Translation", 0x0409, 1200\n'
        "  END\n"
        "END"
    )


def build_launcher(output_exe: Path | str, *, toolchain: Toolchain | None = None,
                   icon: Path | str | None = None, version: str | None = None,
                   extra_cflags: tuple[str, ...] = ()) -> Path:
    """Compile packaging/windows/launcher.c into a static, GUI-subsystem Win32 executable."""
    tc = toolchain or find_toolchain()
    if tc is None:
        raise RuntimeError("No Windows GCC with static libz.a and zlib.h found.")
    output_exe = Path(output_exe)
    output_exe.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="es_launcher_build_") as tmp:
        env = dict(os.environ)
        env["PATH"] = str(tc.gcc.parent) + os.pathsep + env.get("PATH", "")
        res_obj: Path | None = None
        if tc.windres is not None and (LAUNCHER_MANIFEST.is_file() or icon is not None or version is not None):
            rc_lines = []
            if icon is not None:
                ico_posix = Path(icon).resolve().as_posix()
                rc_lines.append(f'1 ICON "{ico_posix}"')
            if LAUNCHER_MANIFEST.is_file():
                man_posix = LAUNCHER_MANIFEST.resolve().as_posix()
                rc_lines.append(f'1 24 "{man_posix}"')
            if version is not None:
                rc_lines.append(_version_rc(version))
            rc_file = Path(tmp) / "launcher.rc"
            res_obj = Path(tmp) / "launcher_res.o"
            rc_file.write_text("\n".join(rc_lines) + "\n", encoding="utf-8")
            subprocess.run([str(tc.windres), "--use-temp-file", "-i", str(rc_file),
                            "-o", str(res_obj), "-O", "coff"],
                           check=True, env=env, timeout=60)

        cmd = [
            str(tc.gcc),
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O2",
            "-mwindows",
            "-municode",
            "-static",
            "-static-libgcc",
        ]
        if tc.include_dir is not None:
            cmd += ["-I", str(tc.include_dir)]
        cmd += list(extra_cflags)
        cmd += [str(LAUNCHER_SRC)]
        if res_obj is not None:
            cmd.append(str(res_obj))
        cmd += [
            str(tc.libz),
            "-lkernel32",
            "-luser32",
            "-lgdi32",
            "-lshell32",
            "-o",
            str(output_exe),
        ]
        subprocess.run(cmd, check=True, env=env, timeout=120)
    return output_exe


def _collect_files(source_dir: Path) -> list[tuple[str, Path]]:
    """Collect regular files under source_dir as sorted (posix_rel_path, abs_path) pairs."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")
    found: list[tuple[str, Path]] = []
    for root, dirs, files in os.walk(source_dir, followlinks=False):
        dirs.sort()
        files.sort()
        for name in files:
            full = Path(root) / name
            if full.is_symlink():
                raise ValueError(f"Refusing to pack symlink: {full}")
            rel = full.relative_to(source_dir).as_posix()
            validate_rel_path(rel)
            found.append((rel, full))
    found.sort(key=lambda item: item[0].encode("utf-8"))
    if not found:
        raise ValueError(f"Source directory is empty: {source_dir}")
    if not any(rel.lower() == "elmerstudio.exe" for rel, _ in found):
        raise ValueError(f"Source directory does not contain ElmerStudio.exe at its root: {source_dir}")
    return found


def pack(launcher_exe: Path | str, source_dir: Path | str, output_exe: Path | str, version: str,
         *, compress_level: int = 6) -> PackResult:
    """Attach a one-folder build to a compiled launcher executable."""
    launcher_exe = Path(launcher_exe)
    source_dir = Path(source_dir)
    output_exe = Path(output_exe)
    version_bytes = validate_version(version)
    entries = _collect_files(source_dir)

    output_exe.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_exe.with_name(output_exe.name + ".tmp")

    payload_hasher = hashlib.sha256()
    table_chunks: list[bytes] = []
    total_raw_size = 0
    rel_data_offset = 0

    try:
        with launcher_exe.open("rb") as src_exe, tmp_out.open("wb") as out:
            shutil.copyfileobj(src_exe, out, CHUNK)
            payload_offset = out.tell()
            if payload_offset == 0:
                raise ValueError(f"Launcher executable is empty: {launcher_exe}")

            for rel, full in entries:
                path_utf8 = validate_rel_path(rel)
                compressor = zlib.compressobj(compress_level)
                crc = 0
                raw_size = 0
                comp_size = 0
                entry_offset = rel_data_offset

                with full.open("rb") as fin:
                    while True:
                        buf = fin.read(CHUNK)
                        if not buf:
                            break
                        raw_size += len(buf)
                        crc = zlib.crc32(buf, crc)
                        compressed = compressor.compress(buf)
                        if compressed:
                            out.write(compressed)
                            payload_hasher.update(compressed)
                            comp_size += len(compressed)

                tail = compressor.flush()
                if tail:
                    out.write(tail)
                    payload_hasher.update(tail)
                    comp_size += len(tail)

                crc &= 0xFFFFFFFF
                total_raw_size += raw_size
                rel_data_offset += comp_size
                table_chunks.append(
                    ENTRY_HEADER.pack(len(path_utf8), 0, crc, raw_size, comp_size, entry_offset)
                    + path_utf8
                )

            table_offset = rel_data_offset
            table_bytes = b"".join(table_chunks)
            out.write(table_bytes)
            payload_hasher.update(table_bytes)
            payload_digest = payload_hasher.digest()

            footer = FOOTER_STRUCT.pack(
                MAGIC,
                FORMAT_VERSION,
                len(entries),
                payload_offset,
                table_offset,
                len(table_bytes),
                total_raw_size,
                payload_digest,
                version_bytes,
            )
            out.write(footer)

        os.replace(tmp_out, output_exe)
    except Exception:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
        raise

    return PackResult(
        output=output_exe,
        version=version,
        file_count=len(entries),
        total_raw_size=total_raw_size,
        payload_offset=payload_offset,
        table_offset=table_offset,
        table_size=len(table_bytes),
        payload_sha256=payload_digest.hex(),
    )


def inspect_packed(exe_path: Path | str) -> dict:
    """Read and validate the footer and entry table of a packed executable."""
    p = Path(exe_path)
    size = p.stat().st_size
    if size < FOOTER_SIZE:
        raise ValueError(f"File too small for footer: {size} bytes")
    with p.open("rb") as f:
        f.seek(size - FOOTER_SIZE)
        (magic, fmt_ver, file_count, payload_offset, table_offset,
         table_size, total_raw_size, digest, raw_ver) = FOOTER_STRUCT.unpack(f.read(FOOTER_SIZE))
        if magic != MAGIC:
            raise ValueError(f"Bad magic: {magic!r}")
        if fmt_ver != FORMAT_VERSION:
            raise ValueError(f"Unsupported format version: {fmt_ver}")
        footer_offset = size - FOOTER_SIZE
        if payload_offset + table_offset + table_size != footer_offset:
            raise ValueError("Footer offsets do not match file size")
        f.seek(payload_offset + table_offset)
        table = f.read(table_size)
    pos = 0
    entries = []
    for _ in range(file_count):
        path_len, flags, crc, raw_size, comp_size, data_offset = ENTRY_HEADER.unpack_from(table, pos)
        pos += ENTRY_HEADER.size
        rel = table[pos:pos + path_len].decode("utf-8")
        pos += path_len
        entries.append({
            "path": rel,
            "flags": flags,
            "crc32": crc,
            "raw_size": raw_size,
            "comp_size": comp_size,
            "data_offset": data_offset,
        })
    if pos != len(table):
        raise ValueError("Trailing bytes in entry table")
    version = raw_ver.split(b"\x00", 1)[0].decode("ascii")
    return {
        "version": version,
        "file_count": file_count,
        "payload_offset": payload_offset,
        "table_offset": table_offset,
        "table_size": table_size,
        "total_raw_size": total_raw_size,
        "payload_sha256": digest.hex(),
        "entries": entries,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build and pack the Windows self-unpacking launcher.")
    ap.add_argument("--source-dir", required=True, help="One-folder build containing ElmerStudio.exe")
    ap.add_argument("--output", required=True, help="Destination single-file executable")
    ap.add_argument("--version", required=True, help="Version tag (e.g. 1.5.0)")
    ap.add_argument("--launcher", help="Pre-built launcher.exe (compiles launcher.c if omitted)")
    ap.add_argument("--icon", help="Optional .ico file embedded when compiling launcher.c")
    ap.add_argument("--level", type=int, default=6, help="zlib compression level (0..9)")
    args = ap.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="es_pack_") as tmp:
        launcher = Path(args.launcher) if args.launcher else build_launcher(
            Path(tmp) / "launcher.exe", icon=args.icon, version=args.version
        )
        res = pack(launcher, args.source_dir, args.output, args.version, compress_level=args.level)
    print(f"Packed {res.file_count} files ({res.total_raw_size} bytes raw) into {res.output} "
          f"[{res.install_dir_name}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
