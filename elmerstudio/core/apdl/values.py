"""APDL parameters, arrays, tables and functions, and the evaluation of expressions."""
from __future__ import annotations

import itertools
import math
import random
import re

import numpy as np

from .parser import Binary, Num, Range, Ref, Str, Unary

TINY = 2.0 ** -100                 # what an undefined parameter is worth
CTOL = 1e-10                       # tolerance of *IF comparisons
LOCALS = {f"ARG{i}" for i in range(1, 10)} | {f"AR{i}" for i in range(10, 100)}
NAME_RE = re.compile(r"[A-Z_][A-Z0-9_]{0,31}$")


class ApdlError(RuntimeError):
    """A command that cannot be carried out; the run goes on and the next SOLVE refuses."""
    code = "value"


class Unsupported(ApdlError):
    """Valid APDL that Elmer Studio does not translate."""
    code = "unsupported"


class NeedsModule(Unsupported):
    """What Elmer's own structural solvers cannot do, but Elmer Studio's module for Elmer can (mixed.py)."""


def nint(x: float) -> int:
    """Fortran's nearest integer: halves away from zero."""
    return int(math.floor(abs(x) + 0.5) * (1 if x >= 0 else -1))


class Array:
    """A *DIM array: ARRAY, CHAR, STRING, or TABLE (whose index 0 of every axis holds the axis values)."""

    def __init__(self, kind: str, dims, var=()):
        self.kind = kind
        self.dims = [max(1, nint(d)) for d in dims]
        self.var = tuple(var)
        shape = [d + 1 for d in self.dims] if kind == "TABLE" else self.dims
        if math.prod(shape) > 50_000_000:
            raise ApdlError(f"an array of {'x'.join(map(str, self.dims))} is too large")
        if kind in ("CHAR", "STRING"):
            shape = self.dims[1:] if kind == "STRING" else shape
            self.data = np.full(shape, "", dtype=object)
        else:
            self.data = np.zeros(shape)

    def _index(self, idx):
        idx = [nint(v) for v in idx] + [1] * (len(self.dims) - len(idx))
        if len(idx) > len(self.dims):
            raise ApdlError(f"{len(idx)} subscripts for an array of {len(self.dims)} dimensions")
        lo = 0 if self.kind == "TABLE" else 1
        for i, n in zip(idx, self.dims):
            if not lo <= i <= n:
                raise ApdlError(f"subscript {i} is outside {lo}..{n}")
        if self.kind == "TABLE":                      # T(i,0) and T(0,j) are the row and column values, for every plane
            if idx[1] == 0 and idx[0] > 0:
                idx[1:] = [0] * (len(idx) - 1)
            elif idx[0] == 0 and idx[1] > 0:
                idx[2:] = [0] * (len(idx) - 2)
            return tuple(idx)
        if self.kind == "STRING":
            return tuple(i - 1 for i in idx[1:])
        return tuple(i - 1 for i in idx)

    def get(self, idx):
        return self.data[self._index(idx)] if self.kind != "TABLE" else self.interpolate(idx)

    def set(self, idx, v):
        if self.kind in ("CHAR", "STRING"):
            v = v if isinstance(v, str) else ""
        elif isinstance(v, str):
            raise ApdlError("a string cannot be stored in a numeric array")
        self.data[self._index(idx)] = v

    def axis(self, k: int) -> np.ndarray:
        at = [0] * len(self.dims)
        at[k] = slice(1, None)
        return self.data[tuple(at)]

    def interpolate(self, at) -> float:
        """Linear between the axis values, constant beyond the first and the last."""
        d = self.data[tuple(slice(1, None) for _ in self.dims)]
        at = list(at) + [0.0] * (len(self.dims) - len(at))
        for k, x in enumerate(at):
            ax = self.axis(k)
            if len(ax) == 1:
                d = d[0]
                continue
            if np.any(np.diff(ax) < 0):
                raise ApdlError(f"the values of table axis {k + 1} are not in ascending order")
            i = int(np.clip(np.searchsorted(ax, x, side="right") - 1, 0, len(ax) - 2))
            w = (x - ax[i]) / (ax[i + 1] - ax[i]) if ax[i + 1] > ax[i] else 1.0
            w = min(1.0, max(0.0, w))
            d = d[i] * (1 - w) + d[i + 1] * w
        return float(d)

    def column(self, idx):
        """The vector that starts at element *idx* and runs along the first dimension (a view)."""
        ix = self._index(idx)
        return self.data[(slice(ix[0], None),) + ix[1:]]


class TableRef:
    """%NAME% of a TABLE in a load field: the load follows the table's primary variables."""

    def __init__(self, name: str, table: Array):
        self.name, self.table = name, table

    def at(self, **where) -> float:
        out = []
        for v in self.table.var or ("TIME",):
            v = (v or "TIME").upper()
            if v not in where:
                raise Unsupported(f"table {self.name} depends on {v}, which is not available for this load")
            out.append(where[v])
        return self.table.interpolate(out)

    def __repr__(self):
        return f"%{self.name}%"


# --------------------------------------------------------------------------- functions
def _chrval(x):
    a = abs(x)
    if a < 10:
        return f"{x:8.5f}"[:8].strip()
    if a < 1000:
        return f"{x:8.3f}".strip()
    if a < 1e8:
        return f"{x:8.0f}".strip()
    return ""


def _valchr(s):
    try:
        return float(str(s).upper().replace("D", "E")) if isinstance(s, str) else 0.0
    except ValueError:
        return 0.0


def _big(f):
    return lambda x: 0.0 if x > 80 else f(x)               # documented: SINH, COSH, TANH and EXP are 0 above 80


def _domain(f, name):
    def g(*x):
        try:
            return f(*x)
        except (ValueError, OverflowError, ZeroDivisionError):
            raise ApdlError(f"{name}({', '.join(f'{v:g}' for v in x)}) is not defined") from None
    return g


FUNCTIONS = {
    "ABS": abs, "SIGN": lambda x, y=1.0: -abs(x) if y < 0 else abs(x), "NINT": lambda x: float(nint(x)),
    "MOD": lambda x, y=0.0: math.fmod(x, y) if y else 0.0, "EXP": _big(math.exp), "LOG": _domain(math.log, "LOG"),
    "LOG10": _domain(math.log10, "LOG10"), "SQRT": _domain(math.sqrt, "SQRT"), "SINH": _big(math.sinh),
    "COSH": _big(math.cosh), "TANH": _big(math.tanh), "CXABS": math.hypot,
    "VALCHR": _valchr, "CHRVAL": _chrval, "UPCASE": lambda s: str(s).upper(), "LWCASE": lambda s: str(s).lower(),
    "STRCAT": lambda a, b: f"{a}{b}", "STRLENG": lambda s: float(len(str(s))), "STRCOMP": lambda s: str(s).replace(" ", ""),
    "STRLEFT": lambda s: str(s).lstrip(), "STRPOS": lambda a, b: float(str(a).find(str(b)) + 1),
    "STRSUB": lambda s, a, n: str(s)[nint(a) - 1:nint(a) - 1 + nint(n)],
    "STRFILL": lambda a, b, n: str(a)[:nint(n) - 1].ljust(nint(n) - 1) + str(b) + str(a)[nint(n) - 1 + len(str(b)):],
    "IBSET": lambda b, n: float(int(b) | 1 << int(n)), "IBCLR": lambda b, n: float(int(b) & ~(1 << int(n))),
    "BTEST": lambda b, n: float(int(b) >> int(n) & 1), "BITAND": lambda a, b: float(int(a) & int(b)),
    "BITOR": lambda a, b: float(int(a) | int(b)), "BITXOR": lambda a, b: float(int(a) ^ int(b)),
    "BITSET": lambda a, b: float(int(a) | int(b)), "BITCLEAR": lambda a, b: float(int(a) & ~int(b)),
}
ANGLE_IN = {"SIN": math.sin, "COS": math.cos, "TAN": math.tan}
ANGLE_OUT = {"ASIN": _domain(math.asin, "ASIN"), "ACOS": _domain(math.acos, "ACOS"), "ATAN": math.atan,
             "ATAN2": math.atan2}
STRING_FUNCTIONS = {"VALCHR", "UPCASE", "LWCASE", "STRCAT", "STRLENG", "STRCOMP", "STRLEFT", "STRPOS", "STRSUB", "STRFILL"}


class Parameters:
    """The parameters of a run and the expression evaluator.  ARG1..AR99 belong to the running macro."""

    def __init__(self, warn=lambda msg: None):
        self.vars: dict[str, object] = {}
        self.locals: list[dict] = [{}]
        self.degrees = False
        self.warn = warn
        self.get_function = lambda name, args: None        # NX(5), NODE(x,y,z), ...: set by the session
        self.rng = random.Random(0)                        # a run is repeatable
        self._warned = set()

    def _scope(self, name):
        return self.locals[-1] if name in LOCALS else self.vars

    def get(self, name, default=None):
        return self._scope(name).get(name, default)

    def set(self, name: str, value):
        if not NAME_RE.match(name):
            raise ApdlError(f"'{name}' is not a parameter name (a letter, then letters, digits and _, 32 at most)")
        if value is None:
            self._scope(name).pop(name, None)
        else:
            self._scope(name)[name] = value

    def assign(self, name: str, subs, values: list):
        """NAME = v or NAME(i,j,k) = v1,v2,...: further values go to the next rows of the column."""
        cur = self.get(name)
        if subs is None:
            if not values or values[0] is None:
                self.set(name, None)
                return
            if isinstance(cur, Array):
                raise ApdlError(f"{name} is an array: give the element, {name}(1)")
            self.set(name, values[0])
            return
        if not isinstance(cur, Array):
            raise ApdlError(f"{name} is not an array: dimension it with *DIM first")
        spans = [self.span(s) for s in subs]
        targets = [t[::-1] for t in itertools.product(*spans[::-1])]
        if len(targets) == 1:                          # the values run down the column
            i, *rest = targets[0]
            targets = [(i + k, *rest) for k in range(len(values))]
        elif len(values) == 1:
            values = values * len(targets)
        for t, v in zip(targets, values):
            if v is not None:
                cur.set(t, v)

    def span(self, s) -> list[float]:
        """The values of a subscript: one, or those of an implied loop (1:9:2)."""
        if s is None:
            return [1.0]
        if isinstance(s, Range):
            a, b = self.number(s.start), self.number(s.stop)
            c = self.number(s.step) if s.step is not None else 1.0
            if c == 0 or (b - a) / c < 0:
                raise ApdlError("an implied loop (first:last:step) needs a step from first to last")
            return [a + k * c for k in range(int(math.floor((b - a) / c + 1e-9)) + 1)]
        return [self.number(s)]

    # ------------------------------------------------------------------ evaluation
    def number(self, e) -> float:
        v = self.eval(e)
        if isinstance(v, str):
            raise ApdlError(f"a number is needed, not the text '{v}'")
        return v

    def eval(self, e):
        """The value of an expression: a float or a string."""
        if isinstance(e, Num):
            return e.value
        if isinstance(e, Str):
            return e.value
        if isinstance(e, Unary):
            return -self.number(e.arg)
        if isinstance(e, Binary):
            a, b = self.number(e.left), self.number(e.right)
            return self._binary(e.op, a, b)
        if isinstance(e, Range):
            raise ApdlError("an implied loop (first:last:step) can only be a field of its own")
        if isinstance(e, Ref):
            return self._ref(e)
        raise ApdlError("no value")

    @staticmethod
    def _binary(op, a, b):
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            if b == 0:
                raise ApdlError(f"division of {a:g} by zero")
            return a / b
        if op == "<":
            return min(a, b)
        if op == ">":
            return max(a, b)
        try:                                              # **: a negative base with a broken exponent keeps its sign
            if a < 0 and b != nint(b):
                return -(abs(a) ** b)
            return float(a ** (nint(b) if b == nint(b) and abs(b) < 1e6 else b))
        except (OverflowError, ZeroDivisionError):
            raise ApdlError(f"{a:g}**{b:g} is not defined") from None

    def _ref(self, e: Ref):
        v = self.get(e.name)
        if e.args is None:
            if v is None:
                if e.name not in self._warned:
                    self._warned.add(e.name)
                    self.warn(f"{e.name} is not defined; APDL uses a near-zero value for it")
                return TINY
            if isinstance(v, Array):
                raise ApdlError(f"{e.name} is an array: give the element, {e.name}(1)")
            return v
        if isinstance(v, Array):
            return v.get([1.0 if a is None else self.number(a) for a in e.args])
        args = [None if a is None else self.eval(a) for a in e.args]
        return self.call(e.name, args)

    def call(self, name, args):
        while args and args[-1] is None:
            args.pop()
        k = math.pi / 180 if self.degrees else 1.0
        try:
            if name in ANGLE_IN:
                return ANGLE_IN[name](args[0] * k)
            if name in ANGLE_OUT:
                return ANGLE_OUT[name](*args) / k
            if name == "RAND":
                return self.rng.uniform(*(args or [0.0, 1.0]))
            if name == "GDIS":
                return self.rng.gauss(*args)
            if name in FUNCTIONS:
                if name not in STRING_FUNCTIONS and any(isinstance(a, str) for a in args):
                    raise ApdlError(f"{name} needs numbers")
                r = FUNCTIONS[name](*args)
                return r if isinstance(r, str) else float(r)
            r = self.get_function(name, args)
        except (TypeError, IndexError):
            raise ApdlError(f"wrong number or type of arguments for {name}") from None
        if r is None:
            raise ApdlError(f"{name} is neither a function nor an array")
        return r


def compare(a, op: str, b) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        if op not in ("EQ", "NE"):
            raise ApdlError(f"text can be compared with EQ and NE only, not {op}")
        same = isinstance(a, str) and isinstance(b, str) and a.strip().upper() == b.strip().upper()
        return same == (op == "EQ")
    if op in ("ABLT", "ABGT"):
        a, b, op = abs(a), abs(b), op[2:]
    eq = abs(a - b) <= CTOL
    return {"EQ": eq, "NE": not eq, "LT": a < b and not eq, "GT": a > b and not eq, "LE": a < b or eq, "GE": a > b or eq}[op]


# --------------------------------------------------------------------------- formats
_FMT = re.compile(r"\s*(?:(\d+)?\s*(\()|(\))|(,)|(/)|'((?:[^']|'')*)'|\"([^\"]*)\"|(\d+)X|T(\d+)|([-+]?\d+)P|"
                  r"(\d+)?\s*([FEDGIA])\s*(\d+)?(?:\.(\d+))?(?:E(\d+))?)", re.IGNORECASE)


def fortran_items(fmt: str) -> list[tuple]:
    """A Fortran format as a flat list: ("lit", text), ("x", n), ("t", n), ("nl",), ("p", n), ("d", letter, width, digits)."""
    pos = 0

    def group(depth):
        nonlocal pos
        out = []
        while pos < len(fmt):
            m = _FMT.match(fmt, pos)
            if not m or m.end() == pos:
                if fmt[pos:].strip():
                    raise ApdlError(f"format not understood at '{fmt[pos:]}'")
                break
            pos = m.end()
            rep, lpar, rpar, comma, nl, s1, s2, nx, nt, np_, rd, letter, w, d, _e = m.groups()
            if lpar:
                out += group(depth + 1) * int(rep or 1)
            elif rpar:
                return out
            elif nl:
                out.append(("nl",))
            elif s1 is not None or s2 is not None:
                out.append(("lit", s1.replace("''", "'") if s1 is not None else s2))
            elif nx:
                out.append(("x", int(nx)))
            elif nt:
                out.append(("t", int(nt)))
            elif np_:
                out.append(("p", int(np_)))
            elif letter:
                out += [("d", letter.upper(), int(w or 0), int(d or 0))] * int(rep or 1)
        if depth:
            raise ApdlError(f"a parenthesis is not closed in the format {fmt}")
        return out
    return group(0)


def fortran_number(letter, w, d, v, scale=0) -> str:
    if letter == "I":
        s = str(nint(v))
    elif letter == "F":
        s = f"{v * 10 ** scale:.{d}f}" + ("" if d else ".")          # Fortran always writes the point
    elif letter == "G" and v != 0 and 0.1 <= abs(v) < 10 ** d:
        s = f"{v:.{max(0, d - 1 - int(math.floor(math.log10(abs(v)))))}f}    "
    else:                                                   # 0.123E+04, or 1.234E+03 with 1P
        if v == 0:
            m, e = 0.0, 0
        else:
            e = int(math.floor(math.log10(abs(v)))) + 1 - scale
            m = v / 10.0 ** e
            if abs(round(m, d + (1 if scale else 0) - (1 if scale else 0))) >= 10 ** scale:
                m, e = m / 10, e + 1
        s = f"{m:.{d}f}{'D' if letter == 'D' else 'E'}{'-' if e < 0 else '+'}{abs(e):02d}"
    if w and len(s) > w and s.lstrip("-").startswith("0."):
        s = s.replace("0.", ".", 1)
    return s.rjust(w) if not w or len(s) <= w else "*" * w


def write_fortran(fmt: str, values: list) -> str:
    out, line, scale, k = [], "", 0, 0
    items = fortran_items(fmt)
    if values and not any(i[0] == "d" for i in items):
        raise ApdlError("the format has no field for the values")
    while True:
        for it in items:
            if it[0] == "d":
                if k >= len(values):
                    return "\n".join(out + [line])
                v, k = values[k], k + 1
                if it[1] == "A":
                    s = v if isinstance(v, str) else f"{v:g}"
                    line += s[:it[2]].rjust(it[2]) if it[2] else s
                else:
                    line += fortran_number(it[1], it[2], it[3], 0.0 if isinstance(v, str) else float(v), scale)
            elif it[0] == "lit":
                line += it[1]
            elif it[0] == "x":
                line += " " * it[1]
            elif it[0] == "t":
                line = line[:it[1] - 1].ljust(it[1] - 1)
            elif it[0] == "p":
                scale = it[1]
            else:
                out.append(line)
                line = ""
        if k >= len(values):
            return "\n".join(out + [line])
        out.append(line)                                    # more values than fields: the format begins again
        line = ""


_CFMT = re.compile(r"%(?:(/)|(%)|([-+ 0]*)(\d+)?(?:\.(\d+))?([IGFECSDX]))", re.IGNORECASE)


def write_c(fmt: str, values: list) -> str:
    vals = iter(values)

    def one(m):
        if m.group(1):
            return "\n"
        if m.group(2):
            return "%"
        flags, w, p, t = m.group(3), m.group(4) or "", m.group(5), m.group(6).upper()
        v = next(vals, None)
        if v is None:
            return ""
        if t in "CS" or isinstance(v, str):
            s = v if isinstance(v, str) else f"{v:g}"
            s = s[:int(p)] if p else s
            return s.ljust(int(w or 0)) if "-" in flags else s.rjust(int(w or 0))
        if t in "IDX":
            return f"%{flags}{w}{'x' if t == 'X' else 'd'}" % nint(v)
        return f"%{flags}{w}.{p if p is not None else ('9' if t == 'G' else '6')}{t.lower() if t == 'F' else t}" % float(v)
    return _CFMT.sub(one, fmt)


def write_format(fmt: str, values: list) -> str:
    return write_fortran(fmt, values) if fmt.lstrip().startswith("(") else write_c(fmt, values)


def read_fortran(fmt: str, line: str) -> list:
    """The values of one line, read by a fixed-width format."""
    out, pos = [], 0
    for it in fortran_items(fmt):
        if it[0] == "x":
            pos += it[1]
        elif it[0] == "t":
            pos = it[1] - 1
        elif it[0] == "lit":
            pos += len(it[1])
        elif it[0] == "nl":
            break
        elif it[0] == "d":
            w = it[2] or len(line)
            s, pos = line[pos:pos + w], pos + w
            if it[1] == "A":
                out.append(s.strip())
                continue
            s = s.strip().upper().replace("D", "E")
            try:
                v = float(s) if s else 0.0
            except ValueError:
                raise ApdlError(f"'{s}' is not a number (format {fmt})") from None
            if it[1] in "FEG" and s and "." not in s and "E" not in s and it[3]:
                v /= 10 ** it[3]
            out.append(v)
    return out
