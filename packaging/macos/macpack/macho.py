"""Read Mach-O files on any OS: processor, oldest macOS, libraries and search paths, and the embedded code signature.

The load command reader follows tools/macpack/macho.py of https://github.com/Foadsf/floss-macos-gui-mwe (MIT).
"""
from __future__ import annotations

import hashlib
import os
import struct
from dataclasses import dataclass, field

MAGIC_64 = b"\xcf\xfa\xed\xfe"
FAT = (b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf")          # 32-bit and 64-bit offsets
OTHER = (b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf")      # 32-bit or big-endian: no Mac runs them now
ARM64 = 0x0100000C
X86_64 = 0x01000007
CPUS = {ARM64: "arm64", X86_64: "x86_64"}
# the subtype every processor of the kind runs: not arm64e, which only Apple's own programs may use, not x86_64h (Haswell)
BASE_SUBTYPE = {"arm64": 0, "x86_64": 3}
EXECUTE = 2

LC_ID_DYLIB, LC_RPATH, LC_CODE_SIGNATURE = 0x0D, 0x8000001C, 0x1D
LC_SYMTAB = 0x02
LC_LOAD_WEAK_DYLIB = 0x80000018
LC_LOAD = {0x0C, LC_LOAD_WEAK_DYLIB, 0x8000001F, 0x20, 0x80000023}     # load, weak, re-export, lazy, upward
LC_VERSION_MIN_MACOSX, LC_BUILD_VERSION = 0x24, 0x32
SYSTEM = ("/usr/lib/", "/System/Library/")


class MachOError(ValueError):
    pass


@dataclass
class Image:
    """One processor's part of a Mach-O file."""
    arch: str
    subtype: int
    filetype: int
    dylibs: list = field(default_factory=list)
    weak: set = field(default_factory=set)
    rpaths: list = field(default_factory=list)
    install_name: str = ""
    minos: tuple = ()
    signature: bytes = b""                                # the embedded signature (a SuperBlob); empty: unsigned
    signature_at: int = 0


def is_macho(path) -> bool:
    """A Mach-O file of any kind.  A fat file counts by what it holds: a static library (.a) can be fat too, and a Java
    class file starts with the same four bytes."""
    with open(path, "rb") as f:
        head = f.read(40)
        if head[:4] in FAT and len(head) == 40:
            f.seek(struct.unpack_from(">Q" if head[:4] == FAT[1] else ">I", head, 16)[0])
            head = f.read(4)
    return head[:4] == MAGIC_64 or head[:4] in OTHER


def parse(data: bytes) -> Image:
    """The image in *data*, which must be a 64-bit Mach-O file for one processor."""
    if data[:4] in FAT:
        raise MachOError("holds the code of several processors")
    if data[:4] != MAGIC_64:
        raise MachOError(f"not a 64-bit little-endian Mach-O file (starts with {data[:4].hex()})")
    try:
        _magic, cpu, sub, filetype, count = struct.unpack_from("<5I", data)
        im = Image(CPUS.get(cpu, f"cpu {cpu:#x}"), sub & 0xFFFFFF, filetype)
        off = 32
        for _ in range(count):
            cmd, size = struct.unpack_from("<2I", data, off)
            if size < 8 or off + size > len(data):
                raise MachOError(f"load command {cmd:#x} runs past the end of the file")
            if cmd in LC_LOAD or cmd in (LC_ID_DYLIB, LC_RPATH):
                at = struct.unpack_from("<I", data, off + 8)[0]
                text = data[off + at:off + size].split(b"\0", 1)[0].decode()
                if cmd == LC_ID_DYLIB:
                    im.install_name = text
                elif cmd == LC_RPATH:
                    im.rpaths.append(text)
                else:
                    im.dylibs.append(text)
                    if cmd == LC_LOAD_WEAK_DYLIB:
                        im.weak.add(text)
            elif cmd in (LC_VERSION_MIN_MACOSX, LC_BUILD_VERSION):
                v = struct.unpack_from("<I", data, off + (12 if cmd == LC_BUILD_VERSION else 8))[0]
                im.minos = (v >> 16, v >> 8 & 0xFF)
            elif cmd == LC_CODE_SIGNATURE:
                im.signature_at, n = struct.unpack_from("<2I", data, off + 8)
                im.signature = data[im.signature_at:im.signature_at + n]
            off += size
    except (struct.error, UnicodeDecodeError) as e:
        raise MachOError(f"damaged load commands: {e}") from e
    return im


def exports(data: bytes) -> set[str]:
    """The names a single-processor Mach-O file offers to others: external symbols defined in one of its sections,
    without the underscore that C names get.  *data* must have passed parse()."""
    out, off = set(), 32
    for _ in range(struct.unpack_from("<I", data, 16)[0]):
        cmd, size = struct.unpack_from("<2I", data, off)
        if cmd == LC_SYMTAB:
            symbols, count, strings, _length = struct.unpack_from("<4I", data, off + 8)
            for i in range(count):
                name, kind = struct.unpack_from("<IB", data, symbols + 16 * i)
                if kind & 0xFF == 0x0F:                  # N_SECT | N_EXT, neither private nor a debugger entry
                    text = data[strings + name:data.index(b"\0", strings + name)].decode()
                    out.add(text.removeprefix("_"))
        off += size
    return out


def thin(data: bytes, arch: str = "arm64") -> bytes:
    """The *arch* part of a file that carries several processors' code; any other file as it is."""
    if data[:4] not in FAT:
        return data
    wide = data[:4] == FAT[1]
    fmt, step = (">2I2Q2I", 32) if wide else (">5I", 20)
    for i in range(struct.unpack_from(">I", data, 4)[0]):
        cpu, sub, start, size = struct.unpack_from(fmt, data, 8 + step * i)[:4]
        if CPUS.get(cpu) == arch and sub & 0xFFFFFF == BASE_SUBTYPE[arch]:
            return data[start:start + size]
    raise MachOError(f"has no {arch} code")


def without_rpaths(data: bytes, drop) -> bytes:
    """*data* without the search paths for which *drop(path)* is true.  Nothing but the load commands moves; the file
    has to be signed again afterwards."""
    count, total = struct.unpack_from("<2I", data, 16)
    kept, off = [], 32
    for _ in range(count):
        cmd, size = struct.unpack_from("<2I", data, off)
        text = data[off + struct.unpack_from("<I", data, off + 8)[0]:off + size].split(b"\0", 1)[0] if cmd == LC_RPATH else b""
        if cmd != LC_RPATH or not drop(text.decode()):
            kept.append(data[off:off + size])
        off += size
    commands = b"".join(kept)
    return (data[:16] + struct.pack("<2I", len(kept), len(commands)) + data[24:32] + commands.ljust(total, b"\0")
            + data[32 + total:])


# --------------------------------------------------------------------------- code signature
CODE_DIRECTORY = 0xFADE0C02
SUPERBLOB = 0xFADE0CC0
ADHOC = 0x2
HASHES = {1: hashlib.sha1, 2: hashlib.sha256}
SLOT_INFO, SLOT_RESOURCES = 1, 3                          # special slots: Info.plist, _CodeSignature/CodeResources


@dataclass
class CodeDirectory:
    identifier: str
    flags: int
    hash_name: str
    special: dict                                         # slot number -> digest


def check_signature(data: bytes, im: Image | None = None) -> list[CodeDirectory]:
    """The code directories of the file's signature, after comparing every page of the file with the digest signed for
    it: the same comparison macOS makes before it lets a page run.  Raises MachOError."""
    im = im or parse(data)
    sig = im.signature
    if not sig:
        raise MachOError("is not signed")
    try:
        magic, _length, count = struct.unpack_from(">3I", sig)
        if magic != SUPERBLOB:
            raise MachOError(f"has no signature where one is announced ({magic:#x})")
        found = []
        for i in range(count):
            _slot, at = struct.unpack_from(">2I", sig, 12 + 8 * i)
            if struct.unpack_from(">I", sig, at)[0] == CODE_DIRECTORY:
                found.append(_code_directory(data, sig[at:], im.signature_at))
    except struct.error as e:
        raise MachOError(f"damaged signature: {e}") from e
    if not any(d.hash_name == "sha256" for d in found):
        raise MachOError("has no SHA-256 code directory")
    return found


def _code_directory(data, cd, end) -> CodeDirectory:
    _magic, length, _version, flags, hashes, ident, n_special, n_code, limit = struct.unpack_from(">9I", cd)
    size, kind, _platform, page = struct.unpack_from(">4B", cd, 36)
    if kind not in HASHES or size != HASHES[kind]().digest_size or length > len(cd):
        raise MachOError(f"unknown kind of code digest ({kind}, {size} bytes)")
    if limit != end:
        raise MachOError(f"the signature covers {limit} of {end} bytes")
    step = 1 << page if page else limit
    if n_code != -(-limit // step):
        raise MachOError(f"the signature holds {n_code} pages, the file has {-(-limit // step)}")
    for i in range(n_code):
        want = cd[hashes + i * size:hashes + (i + 1) * size]
        if HASHES[kind](data[i * step:min((i + 1) * step, limit)]).digest() != want:
            raise MachOError(f"page {i} does not match the signature")
    special = {k: cd[hashes - k * size:hashes - (k - 1) * size] for k in range(1, n_special + 1)}
    return CodeDirectory(cd[ident:].split(b"\0", 1)[0].decode(), flags, HASHES[kind]().name, special)


# --------------------------------------------------------------------------- folders of files
def files(top) -> list[str]:
    """Every regular file below *top*, sorted (a symbolic link is not one)."""
    out = []
    for folder, _dirs, names in os.walk(top):
        out += [p for p in (os.path.join(folder, n) for n in names) if not os.path.islink(p)]
    return sorted(out)


def binaries(top) -> list[str]:
    return [p for p in files(top) if is_macho(p)]
