"""The text of a GitHub Release, from the files in it:  python packaging/release_notes.py <folder>

Windows and Linux are required.  A macOS package is there when its job made it; it is built and checked on Linux and
nothing in a release waits for a Mac, so the text says that it was not run on one.
"""
import os
import sys

GENERAL = """One file per system: download it and run it. Elmer FEM 26.2.1 comes with it (the upstream release with two \
fixes, plus Elmer Studio's own solver module, built by AltElmer/elmer-portable; pinned and checked against its SHA-256, unpacked into Elmer \
Studio's own data folder on first start): nothing else has to be installed.

**Windows x64, Linux x86_64 and Linux aarch64 (64-bit ARM):** each file solved an example from a clean environment before this \
release was made. Linux: glibc 2.35 or newer (Ubuntu 22.04 or later). All three include the native optical backend, verified by a \
small packaged transport and dose check."""

MACS = {"arm64": "Apple silicon", "x86_64": "Intel Macs"}
MACOS = """**macOS on {mac} (`macos-{arch}.dmg`, macOS 15 or newer): this package was not run on a Mac before the release.** It was built on \
Linux, where these points were checked: every program file in it is for {arch} and signed, and finds its libraries in the package or in \
macOS. It includes the native optical backend (Ray Optics), built without OpenMP, so it uses one thread; like the rest it was built \
and checked, not run. If it does not start or compute on your Mac, please open an issue. To use it, open the `.dmg` and drag Elmer Studio to \
Applications. It has no Apple Developer ID, so macOS blocks the first start: allow it under *System Settings > Privacy & Security > \
Open Anyway*."""

NO_MACOS = "**macOS on {mac}:** this release has no package for it; run Elmer Studio from source there."


def notes(names):
    def there(ending):
        return any(n.startswith("ElmerStudio-") and n.endswith(ending) for n in names)
    for ending in ("-windows-x64.exe", "-linux-x86_64.AppImage", "-linux-aarch64.AppImage"):
        if not there(ending):
            raise SystemExit(f"the release has no ElmerStudio-*{ending}")
    macs = [(MACOS if there(f"-macos-{arch}.dmg") else NO_MACOS).format(mac=mac, arch=arch) for arch, mac in MACS.items()]
    return "\n\n".join([GENERAL, *macs]) + "\n"


if __name__ == "__main__":
    sys.stdout.write(notes(os.listdir(sys.argv[1])))
