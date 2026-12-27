"""Every APDL command, and what Elmer Studio does with it.

A command has one of four states (:func:`status`):

* ``implemented``: a handler carries it out;
* ``no effect``: it only steers the display, the menus or the solver's bookkeeping, so leaving it out cannot change a
  result; it is accepted and listed in the run's notes;
* ``not supported``: it would change the model or the results; it is reported and the next SOLVE refuses to run;
* unknown: not an APDL command (nor a macro file).

Nothing that could change a result is dropped silently.
"""
from __future__ import annotations

from collections import defaultdict

from .command_names import GROUPS

# older commands that input files still use but the 18.2 list no longer documents, by group
LEGACY = {
    "PREP7": "ANSYMMETRY ELBOW FLDATA FLDATA1 FLDATA2 FLDATA7 FLDATA8 FLDATA12 FLDATA13 FLDATA14 FLDATA15 KNODE LSSCALE "
             "MPDRES PIPE TEE VALVE BRANCH FLANGE KEYOPT RMORE SHSD SMRTSIZE",
    "SOLUTION": "EXPSOL ITER KEYW LSBAC M MONITOR TOTAL",
    "SESSION": "/EOF /TEE /UNDO /VT /AUX3 /OPT /RUNST",
}
HANDLERS: dict[str, object] = {}

# Commands that cannot change a number, a file or a listing: menus, windows, colours and views, and the bookkeeping of the
# original program's own solvers.  Commands that print or draw something (NLIST, PLNSOL) do not belong here, nor do any
# that choose what is computed or read (FORCE, FILE, LSOPER).
INERT = set(["/NOPR", "/GOPR", "/GO", "/NERR", "/PAGE", "/HEADER", "/FORMAT", "/UI", "/UIS", "/BATCH", "/CONFIG", "/MENU", "/MAIL", "/WAIT", "/DFLAB", "/VT", "/UNDO", "/RUNST", "/GST", "/TEE", "C***", "/COM", "KEYW", "HELP", "*ABBR", "ABBRES", "ABBSAV", "LGWRITE", "MEMM", "PAUSE", "UNPAUSE", "BCSOPT", "PCGOPT", "DSPOPTION", "EQSLV", "PSCONTROL", "QSOPT", "SNOPTION", "LNSRCH", "PRED", "PIVCHECK", "MONITOR", "NLDIAG", "NLHIST", "GAUGE", "CHECK", "MCHECK", "SHPP", "MSHPATTERN"])
# the part of the GRAPHICS and DISPLAY groups that styles a picture without choosing what it shows
INERT |= {n for g in ("GRAPHICS", "DISPLAY") for n in GROUPS.get(g, "").split() if n.startswith("/")}
INERT -= {"/EXPAND", "/CYCEXPAND", "/DSCALE", "/CONTOUR", "/CVAL", "/ESHAPE", "/EFACET", "/SHOW", "/PBC", "/PSF", "/PNUM",
          "/WINDOW", "/VIEW", "/ANGLE", "/DIST", "/FOCUS", "/ZOOM", "/TYPE", "/CPLANE", "/EDGE", "/GLINE", "/AN3D",
          "/ANNOT", "/TLABEL", "/ANUM", "/REPLOT", "/SEG", "/ANFILE", "/XRANGE", "/YRANGE", "/AXLAB", "/GROPT"}

GROUP_OF: dict[str, str] = {}
for _g, _names in list(GROUPS.items()) + list(LEGACY.items()):
    for _n in _names.split():
        GROUP_OF.setdefault(_n, _g)
_PREFIX = defaultdict(list)
for _n in GROUP_OF:
    _PREFIX[_n[:4]].append(_n)


def command(*names):
    """Decorator: the function carries out these commands: ``fn(session, a)`` with the arguments *a*."""
    def deco(fn):
        for n in names:
            HANDLERS[n] = fn
            if n not in GROUP_OF:
                GROUP_OF[n] = "OTHER"
                _PREFIX[n[:4]].append(n)
        return fn
    return deco


def candidates(name: str) -> list[str]:
    """The commands an abbreviated or lengthened name can mean: four characters are enough when they are unique."""
    name = name.upper()
    if name in GROUP_OF:
        return [name]
    if len(name) < 4:
        return []
    pool = _PREFIX.get(name[:4], [])
    longer = [c for c in pool if c.startswith(name)]
    return longer or pool


def resolve(name: str) -> str | None:
    """The full name of a command, or None when it is unknown or ambiguous."""
    c = candidates(name)
    if len(c) == 1:
        return c[0]
    done = [n for n in c if n in HANDLERS]              # NSLL can only be one of the names that exist
    return done[0] if len(done) == 1 and name.upper()[:4] == done[0][:4] and done[0].startswith(name.upper()) else None


def status(name: str) -> str:
    full = resolve(name)
    if full is None:
        return "unknown"
    if full in HANDLERS:
        return "implemented"
    return "no effect" if full in INERT else "not supported"


def table() -> dict[str, dict[str, list[str]]]:
    """group -> state -> names: the coverage list of the reference manual."""
    out: dict = {}
    for n, g in sorted(GROUP_OF.items(), key=lambda kv: kv[0].lstrip("*/~")):
        out.setdefault(g, {}).setdefault(status(n), []).append(n)
    return out
