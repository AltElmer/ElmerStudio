"""Apple .icns writer: PNG renditions in a big-endian type/length container.

Equivalent to `iconutil -c icns` for the PNG-based types macOS 10.7+ reads.
From https://github.com/Foadsf/floss-macos-gui-mwe (MIT), tools/macpack/icns.py.
"""
from __future__ import annotations

import struct
from pathlib import Path

# (OSType, pixel size) in the order iconutil writes them
RENDITIONS = [
    ("icp4", 16), ("ic11", 32), ("icp5", 32), ("ic12", 64), ("ic07", 128),
    ("ic13", 256), ("ic08", 256), ("ic14", 512), ("ic09", 512), ("ic10", 1024),
]
SIZES = sorted({px for _, px in RENDITIONS})


def write_icns(png_for_size: dict[int, Path], output: Path) -> None:
    body = b""
    for ostype, px in RENDITIONS:
        data = png_for_size[px].read_bytes()
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"{png_for_size[px]} is not a PNG")
        width, height = struct.unpack(">II", data[16:24])
        if (width, height) != (px, px):
            raise ValueError(f"{png_for_size[px]} is {width}x{height}, expected {px}x{px}")
        body += ostype.encode("ascii") + struct.pack(">I", 8 + len(data)) + data
    output.write_bytes(b"icns" + struct.pack(">I", 8 + len(body)) + body)


def read_icns(path: Path) -> list[tuple[str, int]]:
    data = path.read_bytes()
    if data[:4] != b"icns":
        raise ValueError("not an icns file")
    out, off = [], 8
    while off < len(data):
        ostype, length = data[off: off + 4].decode("ascii"), struct.unpack(">I", data[off + 4: off + 8])[0]
        out.append((ostype, length))
        off += length
    return out
