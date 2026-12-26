"""A compressed disk image (.dmg) made on Linux, the way Mozilla makes Firefox's: format an empty file as HFS+
(mkfs.hfsplus), copy the folder into it (hfsplus addall), convert it to Apple's compressed format (dmg build).

After tools/macpack/dmg.py of https://github.com/Foadsf/floss-macos-gui-mwe (MIT).
"""
from __future__ import annotations

import os
import subprocess

BLOCK = 4096


def _run(*cmd):
    r = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if r.returncode:
        raise SystemExit(f"{' '.join(map(str, cmd))}\n{r.stdout[-4000:]}")


def volume_size(folder) -> int:
    """Bytes for an HFS+ volume that holds *folder*: whole blocks, the catalogue, and room to spare."""
    blocks = entries = 0
    for top, dirs, names in os.walk(folder):
        entries += len(dirs) + len(names)
        blocks += sum(-(-os.lstat(os.path.join(top, n)).st_size // BLOCK) for n in names)
    return (int(blocks * 1.03) + entries) * BLOCK + 32 * 2**20


def build(folder, volume_name, icon, output, work, mkfs, hfsplus, dmg):
    """*folder*'s contents next to a link to /Applications, as the compressed image *output*."""
    raw = os.path.join(work, "volume.hfs")
    with open(raw, "wb") as f:
        f.truncate(volume_size(folder))
    _run(mkfs, "-v", volume_name, raw)
    _run(hfsplus, "--special-modes", "no", raw, "addall", folder)
    _run(hfsplus, raw, "symlink", "/Applications", "/Applications")
    _run(hfsplus, raw, "add", icon, "/.VolumeIcon.icns")
    _run(hfsplus, raw, "attr", "/", "C")                  # the volume has an icon of its own
    # bzip2: lzma would be a fifth smaller, but 7-Zip, with which verify.py opens the image, does not read that kind
    _run(dmg, "--compression", "bzip2", "build", raw, output)
    os.remove(raw)
