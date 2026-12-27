"""The APDL interpreter: runs a parsed program against a model database.

Errors do not stop a run, as in APDL: they are collected, and SOLVE refuses to start while there are any, so one run lists
every problem of an input file.  A deck cannot reach outside its run folder: files are written there only, and /SYS and
/SYP (operating system commands) run only when the user allows it (--allow-sys).
"""
from __future__ import annotations

import itertools
import math
import os
import re

import numpy as np

from . import commands
from .commands import command
from .parser import (
    Diagnostic,
    Field,
    Num,
    Program,
    Range,
    Ref,
    Stmt,
    Str,
    parse,
    parse_field,
)
from .values import (
    ApdlError,
    Array,
    Parameters,
    TableRef,
    Unsupported,
    compare,
    nint,
    read_fortran,
    write_c,
    write_format,
)

_SUBST = re.compile(r"%([^%]+)%")
MAX_DEPTH = 40


class Stop(Exception):
    """/EXIT, or *IF,...,STOP."""


class _Return(Exception):
    def __init__(self, levels=1):
        self.levels = levels


class Cancelled(Exception):
    pass


class Args:
    """The arguments of a running command, numbered from 1 as in the manual."""

    def __init__(self, s: Session, fields: list[Field], name: str):
        self.s, self.name = s, name
        self.f = [s.substitute(f) if f.dynamic else f for f in fields]
        # archive files carry a revision field: MPDATA,R5.0,1,EX,...
        if self.f and re.fullmatch(r"R\d+\.\d+", self.f[0].raw, re.IGNORECASE) and "R" + self.f[0].raw[1:].split(".")[0] not in s.par.vars:
            self.revision = self.f.pop(0).raw
        else:
            self.revision = ""

    def __len__(self):
        return len(self.f)

    def field(self, i) -> Field:
        return self.f[i - 1] if 0 < i <= len(self.f) else Field("")

    def blank(self, i) -> bool:
        return self.field(i).blank

    def raw(self, i) -> str:
        return self.field(i).raw

    def value(self, i, default=None):
        """A number, a string, or a table reference."""
        f = self.field(i)
        if f.blank:
            return default
        if f.dynamic and (t := self.s.table_ref(f.raw)) is not None:
            return t
        if f.expr is None:
            return f.raw
        return self.s.par.eval(f.expr)

    def num(self, i, default=0.0, nonzero=False) -> float:
        """A number; *nonzero*: a zero also means the default (the documented rule for nonzero defaults)."""
        v = self.value(i, None)
        if v is None:
            return default
        if isinstance(v, TableRef):
            raise Unsupported(f"{self.name}: a table ({v}) in field {i} is not supported")
        if isinstance(v, str):
            raise ApdlError(f"{self.name}: field {i} needs a number, not '{v}'")
        return default if nonzero and abs(v) < 1e-29 else v

    def load(self, i, default=0.0):
        """A load value: a number or a table."""
        v = self.value(i, None)
        return v if isinstance(v, TableRef) else self.num(i, default)

    def int(self, i, default=0, nonzero=True) -> int:
        return nint(self.num(i, default, nonzero))

    def label(self, i, *valid, default="") -> str:
        """An upper-case label.  A label of the command wins over a parameter of the same name."""
        f = self.field(i)
        if f.blank:
            return default
        up = f.raw.upper()
        for v in valid:
            if up == v or (len(up) >= 4 and len(v) > 4 and v.startswith(up)) or (len(v) >= 4 and up[:4] == v):
                return v
        if isinstance(f.expr, Str):
            up = f.expr.value.strip().upper()
        elif isinstance(f.expr, Ref):
            v = self.s.par.get(f.expr.name)
            if isinstance(v, Array) and f.expr.args is not None:
                v = self.s.par.eval(f.expr)
            if isinstance(v, str):
                up = v.strip().upper()
        for v in valid:
            if up == v or (len(up) >= 4 and len(v) > 4 and v.startswith(up)):
                return v
        if valid:
            raise ApdlError(f"{self.name}: '{f.raw}' in field {i} is not one of {', '.join(valid)}")
        return up

    def text(self, i, default="") -> str:
        """Text as written (file names, titles); a character parameter is replaced by its value."""
        f = self.field(i)
        if f.blank:
            return default
        if isinstance(f.expr, Str):
            return f.expr.value
        if isinstance(f.expr, Ref):
            v = self.s.par.get(f.expr.name)
            if isinstance(v, Array) and f.expr.args is not None:
                v = self.s.par.eval(f.expr)
            if isinstance(v, str):
                return v
        return f.raw

    def is_num(self, i) -> bool:
        f = self.field(i)
        if f.blank or f.expr is None or isinstance(f.expr, Str):
            return False
        if isinstance(f.expr, Ref) and f.expr.args is None:
            v = self.s.par.get(f.expr.name)
            return isinstance(v, float)
        try:
            return isinstance(self.value(i), float)
        except ApdlError:
            return False

    def picking(self, i=1):
        if self.raw(i).upper() == "P" and "P" not in self.s.par.vars:
            raise Unsupported(f"{self.name},P picks entities with the mouse: replace it by numbers or a component")


class Frame:
    def __init__(self, prog: Program):
        self.prog, self.pc, self.loops = prog, 0, []


class Session:
    """One run of the program: parameters, model database, output."""

    def __init__(self, workdir: str, source_dir: str = "", on_output=None, target: str = "elmer", check_only=False):
        from .db import Database
        self.workdir = os.path.abspath(workdir)
        self.source_dir = os.path.abspath(source_dir) if source_dir else self.workdir
        self.on_output = on_output or (lambda text: None)
        self.target = target
        self.allow_sys = False                     # /SYS and /SYP run programs only when the user says so
        self.check_only = check_only               # translate and check: SOLVE builds the case, but does not run it
        self.par = Parameters(self._param_warning)
        self.par.get_function = self._get_function
        self.db = Database(self)
        self.diagnostics: list[Diagnostic] = []
        self.ignored: dict[str, int] = {}
        self.frames: list[Frame] = []
        self.macros: dict[str, str] = {}
        self.search = [self.workdir, self.source_dir]
        self.jobname, self.title, self.units, self.routine = "file", "", "", ""
        self.cfile = None
        self.out_file = None
        self.vec: dict = {"len": None, "mask": None, "col": (1, 1), "fact": (1.0, 1.0, 1.0), "abs": (0, 0, 0), "cum": 0}
        self.last: Stmt | None = None
        self.steps = 0
        self.max_steps = 20_000_000
        self.cancelled = lambda: False
        self.stmt: Stmt | None = None
        self.solutions: list = []                    # every completed solve (see solve.py)
        self.tables: dict | None = None              # the values tables over time have while loads are taken apart (dynamics.py)
        self.pictures: list = []                     # display requests of POST1, drawn after the run
        self.files_written: list[str] = []

    # ------------------------------------------------------------------ messages
    def out(self, text: str = ""):
        if self.out_file is not None:
            self.out_file.write(text + "\n")
        else:
            self.on_output(text)

    def diag(self, severity: str, message: str, code="value"):
        st = self.stmt
        f = self.frames[-1].prog.file if self.frames else ""
        d = Diagnostic(severity, message, st.line if st else 0, st.col if st else 0, st.end if st else 0, f, code)
        if any(x.message == message and x.line == d.line and x.file == f for x in self.diagnostics[-50:]):
            return                                    # the same statement in a loop reports once
        self.diagnostics.append(d)
        self.on_output(f" *** {severity.upper()} *** {d}")

    def warn(self, message: str, code="value"):
        self.diag("warning", message, code)

    def note(self, message: str, code="note"):
        self.diag("info", message, code)

    def _param_warning(self, msg):
        self.warn(msg, "undefined")

    @property
    def errors(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.severity == "error"]

    # ------------------------------------------------------------------ substitution
    def table_ref(self, raw: str):
        m = re.fullmatch(r"%\s*([A-Za-z_]\w*)\s*%", raw.strip())
        v = self.par.get(m.group(1).upper()) if m else None
        return TableRef(m.group(1).upper(), v) if isinstance(v, Array) and v.kind == "TABLE" else None

    def expand(self, text: str) -> str:
        """Forced substitution: %A% becomes the value of A."""
        def one(m):
            f = parse_field(m.group(1))
            if not isinstance(f.expr, Ref):
                return m.group(0)
            v = self.par.get(f.expr.name)
            if v is None or (isinstance(v, Array) and f.expr.args is None):
                return m.group(0)
            v = self.par.eval(f.expr)
            return v if isinstance(v, str) else f"{v:.10g}"
        return _SUBST.sub(one, text)

    def substitute(self, f: Field) -> Field:
        if self.table_ref(f.raw) is not None:
            return f
        t = self.expand(f.raw)
        return parse_field(t) if t != f.raw else Field(f.raw, None, f.reason)

    # ------------------------------------------------------------------ files
    def out_path(self, name: str, ext: str = "", directory: str = "") -> str:
        """Where the deck may write: a file name inside the run folder."""
        base = f"{name or self.jobname}.{ext}" if ext else (name or self.jobname)
        path = os.path.normpath(os.path.join(self.workdir, directory or "", base))
        if os.path.commonpath([self.workdir, os.path.abspath(path)]) != self.workdir:
            raise ApdlError(f"'{base}' is outside the run folder; an input file can write only inside {self.workdir}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if path not in self.files_written:
            self.files_written.append(path)
        return path

    def find_file(self, name: str, ext: str = "", directory: str = "") -> str | None:
        names = [f"{name}.{ext}"] if ext else [name]
        for d in ([directory] if directory else []) + self.search:
            for n in names:
                for cand in (n, n.upper(), n.lower()):
                    p = os.path.join(self.source_dir, d, cand) if not os.path.isabs(cand) else cand
                    if os.path.isfile(p):
                        return p
        return None

    def read_text(self, path: str) -> str:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()

    # ------------------------------------------------------------------ running
    def run_text(self, text: str, file: str = "") -> None:
        """Run a whole input; stops at its end, at /EXIT or when cancelled."""
        try:
            self.run_program(parse(text, file))
        except (Stop, _Return):
            pass
        finally:
            self.stmt = None
            for f in (self.cfile, self.out_file):
                if f is not None:
                    f.close()
            self.cfile = self.out_file = None

    def run_program(self, prog: Program, start: int = 0, macro_args: list | None = None):
        if len(self.frames) >= MAX_DEPTH:
            raise ApdlError(f"more than {MAX_DEPTH} nested macros or input files")
        seen = {(d.file, d.line, d.message) for d in self.diagnostics}
        for d in prog.diagnostics:
            if (d.file, d.line, d.message) not in seen:
                self.diagnostics.append(d)
                self.on_output(f" *** {d.severity.upper()} *** {d}")
        fr = Frame(prog)
        fr.pc = start
        self.frames.append(fr)
        if macro_args is not None:
            loc = {}
            for i, v in enumerate(macro_args, 1):
                if v is not None:
                    loc[f"ARG{i}" if i < 10 else f"AR{i}"] = v
            self.par.locals.append(loc)
        try:
            while fr.pc < len(prog.stmts):
                self.steps += 1
                if self.steps % 256 == 0 and self.cancelled():
                    raise Cancelled()
                if self.steps > self.max_steps:
                    raise ApdlError(f"stopped after {self.max_steps} statements: an endless loop?")
                pc = fr.pc
                self.stmt = prog.stmts[pc]
                fr.pc = pc + 1
                self.execute(self.stmt, fr, pc)
        except _Return as r:
            if r.levels > 1:
                raise _Return(r.levels - 1) from None
        finally:
            self.frames.pop()
            if macro_args is not None:
                self.par.locals.pop()

    def execute(self, st: Stmt, fr: Frame, pc: int):
        try:
            if st.kind == "label":
                return
            if st.kind == "assign":
                self._assign(st)
                return
            flow = _FLOW.get(st.name)
            if flow is not None:
                flow(self, st, fr, pc)
                return
            self.dispatch(st)
        except ApdlError as exc:
            self.diag("error", str(exc), exc.code)
        except (Stop, _Return, Cancelled):
            raise
        except RecursionError:
            self.diag("error", "the expression is nested too deeply")
        except Exception as exc:                      # gmsh raises plain exceptions; no input may end the run without a message
            self.diag("error", f"{st.name} could not be carried out: {type(exc).__name__}: {exc}", "internal")

    def _assign(self, st: Stmt):
        vals = []
        for f in st.args:
            f = self.substitute(f) if f.dynamic else f
            if f.blank:
                vals.append(None)
            elif f.expr is None:
                raise ApdlError(f"invalid expression '{f.raw}': {f.reason}")
            else:
                vals.append(self.par.eval(f.expr))
        self.par.assign(st.name, st.subs, vals)

    def dispatch(self, st: Stmt):
        name = self.expand(st.name).upper() if "%" in st.name else st.name
        full = commands.resolve(name)
        exact = full == name
        if not exact:                                   # an own macro file comes before a guess at an abbreviation
            text, path = self.find_macro(name)
            if text is not None:
                self.call_macro(text, path, st.args)
                return
        if full is None:
            c = commands.candidates(name)
            if c:
                raise ApdlError(f"{name} is ambiguous: {', '.join(sorted(c))}")
            d = ApdlError(f"{name} is not an APDL command, and there is no macro file {name}.mac")
            d.code = "unknown"
            raise d
        fn = commands.HANDLERS.get(full)
        if fn is None:
            if full in commands.INERT:
                self.ignored[full] = self.ignored.get(full, 0) + 1
                return
            raise Unsupported(f"{full} is not supported by Elmer Studio, and it can change the results")
        if any(isinstance(f.expr, Range) for f in st.args):       # implied loops run the command several times
            spans = [self.par.span(f.expr) if isinstance(f.expr, Range) else None for f in st.args]
            n = max(len(x) for x in spans if x)
            if any(x and len(x) not in (1, n) for x in spans):
                raise ApdlError("the implied loops of a command must have the same number of values")
            for k in range(n):
                fields = [f if x is None else _lit(x[k % len(x)]) for f, x in zip(st.args, spans)]
                fn(self, Args(self, fields, full))
        else:
            fn(self, Args(self, st.args, full))
        if st.name != "*REPEAT":
            self.last = st

    # ------------------------------------------------------------------ macros
    def find_macro(self, name: str, exts=("mac", "MAC")):
        if name.startswith(("*", "/", "~")):
            return None, ""
        for key in [name] + [f"{name}.{e.upper()}" for e in exts]:
            if key.upper() in self.macros:
                return self.macros[key.upper()], key
        for e in exts:
            p = self.find_file(name, e)
            if p:
                return self.read_text(p), p
        return None, ""

    def call_macro(self, text: str, path: str, fields: list[Field]):
        a = Args(self, fields, path)
        vals = []
        for i in range(1, len(a) + 1):
            f = a.field(i)
            if isinstance(f.expr, Ref) and f.expr.args is None and self.par.get(f.expr.name) is None:
                vals.append(f.raw)                         # a label passed on: MYMAC,ALL
            else:
                vals.append(a.value(i))
        self.run_program(parse(text, path), 0, vals)

    def _get_function(self, name, args):
        from .getdata import get_function
        return get_function(self, name, args)


def _lit(v: float) -> Field:
    return Field(repr(v), Num(v))


# --------------------------------------------------------------------------- control flow
def _truth(s: Session, st: Stmt) -> bool:
    a = Args(s, st.args, st.name)

    def val(i):
        v = a.value(i)
        if v is None:
            raise ApdlError(f"{st.name}: a value to compare is missing")
        f = a.field(i)
        if isinstance(f.expr, Ref) and f.expr.args is None and s.par.get(f.expr.name) is None:
            return v                                       # undefined: near zero, with a warning
        return v
    r = compare(val(1), a.raw(2).upper(), val(3))
    op = a.raw(4).upper()
    if op in ("AND", "OR", "XOR"):
        q = compare(val(5), a.raw(6).upper(), val(7))
        r = (r and q) if op == "AND" else (r or q) if op == "OR" else (r != q)
    return r


def _action(st: Stmt) -> str:
    base = st.raw(3).upper()
    return st.raw(7).upper() if base in ("AND", "OR", "XOR") else base


def _if(s, st, fr, pc):
    act = _action(st)
    if act == "THEN":
        _branch(s, fr, pc)
        return
    if not _truth(s, st):
        return
    if act.startswith(":"):
        _goto(s, act, fr)
    elif act == "STOP":
        raise Stop()
    elif act == "EXIT":
        _exit(s, st, fr, pc)
    elif act == "CYCLE":
        _cycle(s, st, fr, pc)
    else:
        raise ApdlError(f"*IF: '{act}' is not an action (THEN, :label, EXIT, CYCLE, STOP)")


def _branch(s, fr, pc):
    """From the *IF at *pc*, go to the first branch that is true."""
    P = fr.prog
    while pc in P.jump:
        st = s.stmt = P.stmts[pc]
        nxt, end = P.jump[pc]
        if st.name == "*ELSE":
            fr.pc = pc + 1
            return
        try:
            true = _truth(s, st)
        except ApdlError as exc:
            s.diag("error", str(exc), exc.code)
            true = False
        if true:
            fr.pc = pc + 1
            return
        pc = nxt
    fr.pc = pc + 1


def _skip_branches(s, st, fr, pc):
    if pc in fr.prog.jump:                                 # reached the next branch: the construct is complete
        fr.pc = fr.prog.jump[pc][1] + 1


def _do(s, st, fr, pc):
    end = fr.prog.jump.get(pc)
    if end is None:
        raise ApdlError("*DO without *ENDDO")
    a = Args(s, st.args, "*DO")
    par = a.raw(1).upper()
    v0, v1, inc = a.num(2, 0.0), a.num(3, a.num(2, 0.0)), a.num(4, 1.0, nonzero=True)
    n = int(math.floor((v1 - v0) / inc + 1e-9)) + 1
    if n <= 0:
        fr.pc = end + 1
        return
    s.par.set(par, v0)
    fr.loops.append([pc, par, v0, inc, n, 0])


def _dowhile(s, st, fr, pc):
    end = fr.prog.jump.get(pc)
    if end is None:
        raise ApdlError("*DOWHILE without *ENDDO")
    if Args(s, st.args, "*DOWHILE").num(1) <= 0:
        fr.pc = end + 1
        return
    fr.loops.append([pc, None])


def _enddo(s, st, fr, pc):
    start = fr.prog.jump.get(pc)
    if start is None or not fr.loops or fr.loops[-1][0] != start:
        return
    lp = fr.loops[-1]
    if lp[1] is None:
        fr.loops.pop()
        fr.pc = start
        return
    lp[5] += 1
    if lp[5] < lp[4]:
        s.par.set(lp[1], lp[2] + lp[5] * lp[3])
        fr.pc = start + 1
    else:
        s.par.set(lp[1], lp[2] + lp[5] * lp[3])
        fr.loops.pop()


def _exit(s, st, fr, pc):
    if not fr.loops:
        raise ApdlError("*EXIT outside a loop")
    fr.pc = fr.prog.jump[fr.loops.pop()[0]] + 1


def _cycle(s, st, fr, pc):
    if not fr.loops:
        raise ApdlError("*CYCLE outside a loop")
    fr.pc = fr.prog.jump[fr.loops[-1][0]]


def _goto(s, label, fr):
    if not label.startswith(":"):
        raise ApdlError(f"*GO: '{label}' is not a label (:NAME)")
    i = fr.prog.labels.get(label)
    if i is None:
        i = next((v for k, v in fr.prog.labels.items() if k[:9] == label[:9]), None)
    if i is None:
        raise ApdlError(f"there is no label {label} in {fr.prog.file or 'this input'}")
    fr.pc = i
    fr.loops = [lp for lp in fr.loops if lp[0] < i <= fr.prog.jump[lp[0]]]


def _go(s, st, fr, pc):
    _goto(s, st.raw(0).upper(), fr)


def _create(s, st, fr, pc):
    a = Args(s, st.args, "*CREATE")
    name, ext = a.text(1), a.text(2)
    if not name:
        raise ApdlError("*CREATE needs a file name")
    text = "\n".join(st.data) + "\n"
    key = f"{name}.{ext}" if ext else name
    s.macros[key.upper()] = text
    with open(s.out_path(name, ext), "w", encoding="utf-8") as f:
        f.write(text)


def _nothing(s, st, fr, pc):
    pass


_FLOW = {"*IF": _if, "*ELSEIF": _skip_branches, "*ELSE": _skip_branches, "*ENDIF": _nothing, "*DO": _do, "*DOWHILE": _dowhile,
         "*ENDDO": _enddo, "*EXIT": _exit, "*CYCLE": _cycle, "*GO": _go, "*CREATE": _create, "*END": _nothing}
for _n in _FLOW:
    command(_n)(lambda s, a: None)


@command("*RETURN")
def _return(s, a):
    lvl = nint(a.num(1, -1))
    raise _Return(abs(lvl) if lvl < 0 else max(1, len(s.frames) - lvl))


@command("/EOF")
def _eof(s, a):
    raise _Return(1)


@command("/EXIT", "/QUIT")
def _exit_run(s, a):
    raise Stop()


@command("*REPEAT")
def _repeat(s, a):
    st = s.last
    if st is None or st.kind != "command" or st.name[0] in "/*":
        raise ApdlError("*REPEAT must follow the command it repeats")
    n = a.int(1, 1)
    inc = [a.num(i, 0.0) for i in range(2, len(a) + 1)]
    base = Args(s, st.args, st.name)
    fn = commands.HANDLERS[commands.resolve(st.name)]
    for k in range(1, n):
        fields = []
        for i in range(max(len(base), len(inc))):
            f = base.field(i + 1)
            d = inc[i] if i < len(inc) else 0.0
            fields.append(f if not d else _lit(base.num(i + 1, 0.0) + k * d))
        fn(s, Args(s, fields, st.name))


@command("*USE")
def _use(s, a):
    name = a.text(1)
    text, path = s.macros.get(name.upper()), name
    if text is None:
        p = s.find_file(name)
        text, path = (s.read_text(p), p) if p else s.find_macro(name)
    if text is None:
        raise ApdlError(f"macro '{name}' was not found in {', '.join(dict.fromkeys(s.search))}")
    s.call_macro(text, path, a.f[1:])


@command("*ULIB")
def _ulib(s, a):
    p = s.find_file(a.text(1), a.text(2), a.text(3))
    if not p:
        raise ApdlError(f"macro library '{a.text(1)}' was not found")
    block, name = [], ""
    for ln in s.read_text(p).splitlines():             # a name, its commands, /EOF
        if not name:
            name = ln.strip().upper()
        elif ln.strip().upper() == "/EOF":
            s.macros[name], block, name = "\n".join(block) + "\n", [], ""
        else:
            block.append(ln)


@command("/INPUT", "CDREAD")
def _input(s, a):
    k = 1
    if a.name == "CDREAD":
        if a.label(1, "ALL", "DB", "SOLID", "COMB", default="ALL") == "SOLID":
            raise Unsupported("CDREAD,SOLID reads an IGES file: open it as geometry instead")
        k = 2
    name, ext, folder = a.text(k, s.jobname), a.text(k + 1), a.text(k + 2)
    if a.name == "CDREAD":
        ext, folder = ext or "cdb", a.text(6)
    p = s.find_file(name, ext, folder)
    if not p:
        raise ApdlError(f"input file '{name}{'.' + ext if ext else ''}' was not found in {', '.join(dict.fromkeys(s.search))}")
    prog = parse(s.read_text(p), os.path.basename(p))
    start = 0
    if a.name == "/INPUT" and not a.blank(4):
        at = a.raw(4)
        if at.startswith(":"):
            start = prog.labels.get(at.upper())
            if start is None:
                raise ApdlError(f"there is no label {at} in {name}")
        else:
            line = a.int(4, 0)
            start = next((i for i, x in enumerate(prog.stmts) if x.line > line), len(prog.stmts)) if line > 0 else 0
    s.run_program(prog, start)


@command("/PSEARCH")
def _psearch(s, a):
    p = a.text(1)
    s.search = [s.workdir, s.source_dir] + ([os.path.join(s.source_dir, p)] if p and p.upper() != "OFF" else [])


@command("/SYS", "/SYP")
def _sys(s, a):
    if not s.allow_sys:
        raise ApdlError(f"{a.name} wants to run a program on this computer: allow it with --allow-sys if you trust this file")
    import subprocess
    line = " ".join(s.expand(a.raw(i)) for i in range(1, len(a) + 1)) if a.name == "/SYP" else ",".join(f.raw for f in a.f)
    r = subprocess.run(line, shell=True, cwd=s.workdir, capture_output=True, text=True, errors="replace", timeout=600)
    s.out((r.stdout + r.stderr).rstrip())
    s.par.vars["_STATUS"] = float(r.returncode)


# --------------------------------------------------------------------------- session
@command("/FILNAME")
def _filname(s, a):
    s.jobname = re.sub(r"[^\w.-]", "_", a.text(1, "file"))


@command("/TITLE")
def _title(s, a):
    s.title = s.expand(a.raw(1))


@command("/STITLE", "/TLABEL")
def _stitle(s, a):
    pass


@command("/UNITS")
def _units(s, a):
    s.units = a.label(1)


@command("/PREP7", "/SOLU", "/POST1", "/POST26", "/AUX2", "/AUX3", "/AUX12", "/AUX15", "/MAP", "/OPT", "/QUIT")
def _enter(s, a):
    s.routine = a.name[1:]


@command("FINISH")
def _finish(s, a):
    s.routine = ""


@command("/CLEAR")
def _clear(s, a):
    from .db import Database
    s.db.close()
    s.db = Database(s)
    s.par.vars.clear()


@command("/OUTPUT")
def _output(s, a):
    if s.out_file is not None:
        s.out_file.close()
        s.out_file = None
    if not a.blank(1) and a.raw(1).upper() != "TERM":
        s.out_file = open(s.out_path(a.text(1), a.text(2), ""), "a" if a.label(4) == "APPEND" else "w", encoding="utf-8")


@command("RESUME")
def _resume(s, a):
    raise Unsupported("RESUME reads the binary database of Mechanical APDL: write an archive there with CDWRITE,DB and read it "
                      "with /INPUT")


# --------------------------------------------------------------------------- parameters
def _dims(a, first, n):
    return [a.num(i, 1.0, nonzero=True) for i in range(first, first + n)]


@command("*DIM")
def _dim(s, a):
    name = a.raw(1).upper()
    kind = a.label(2, "ARRAY", "ARR4", "ARR5", "CHAR", "TABLE", "TAB4", "TAB5", "STRING", default="ARRAY")
    if isinstance(s.par.get(name), Array):
        raise ApdlError(f"{name} is already an array: delete it first ({name}=)")
    n = {"ARR4": 4, "TAB4": 4, "ARR5": 5, "TAB5": 5}.get(kind, 3)
    kind = {"ARR4": "ARRAY", "ARR5": "ARRAY", "TAB4": "TABLE", "TAB5": "TABLE"}.get(kind, kind)
    s.par.set(name, Array(kind, _dims(a, 3, n), [a.label(3 + n + i) for i in range(n)] if kind == "TABLE" else ()))


@command("*SET")
def _set(s, a):
    if len(a) == 0:
        return
    f = a.field(1)
    if not isinstance(f.expr, Ref):
        raise ApdlError(f"*SET: '{f.raw}' is not a parameter name")
    vals = [a.value(i) for i in range(2, max(len(a), 2) + 1)]
    s.par.assign(f.expr.name, f.expr.args, vals)


@command("*DEL")
def _del(s, a):
    what = a.raw(1).upper()
    if what == "ALL":
        s.par.vars.clear()
    elif what:
        s.par.set(what, None)


@command("*AFUN")
def _afun(s, a):
    s.par.degrees = a.label(1, "RAD", "DEG", "STAT", default="RAD") == "DEG"


@command("*STATUS")
def _status(s, a):
    want = a.raw(1).upper()
    for n, v in sorted(s.par.vars.items()):
        if want in ("", "ALL", "PARM") and n.endswith("_") or want not in ("", "ALL", "PARM", n):
            continue
        if isinstance(v, Array):
            s.out(f" {n:<32s} {v.kind} {'x'.join(map(str, v.dims))}")
            if want == n:
                for i in itertools.islice(np.ndindex(v.data.shape), 2000):
                    x = v.data[i]
                    base = 0 if v.kind == "TABLE" else 1
                    s.out("   " + "".join(f"{j + base:8d}" for j in i) + f"  {x if isinstance(x, str) else format(x, '.9g')}")
        else:
            s.out(f" {n:<32s} {v if isinstance(v, str) else format(v, '.10g')}")


@command("*ASK")
def _ask(s, a):
    """No dialog in a batch run: the default value is taken."""
    v = a.value(3)
    if v is None:
        raise ApdlError(f"*ASK,{a.raw(1)}: a batch run cannot ask for a value, and the command has no default")
    s.par.assign(a.raw(1).upper(), None, [v])
    s.warn(f"*ASK: the default value of {a.raw(1).upper()} is used ({v if isinstance(v, str) else format(v, 'g')})")


@command("PARSAV")
def _parsav(s, a):
    with open(s.out_path(a.text(2), a.text(3, "parm")), "w", encoding="utf-8") as f:
        for n, v in s.par.vars.items():
            if isinstance(v, Array):
                if a.label(1, "SCALAR", "ALL", default="SCALAR") == "ALL":
                    f.write(f"*DIM,{n},{v.kind},{','.join(map(str, v.dims))}\n")
                    base = 0 if v.kind == "TABLE" else 1
                    for i in np.ndindex(v.data.shape):
                        x = v.data[i]
                        idx = ((1,) if v.kind == "STRING" else ()) + tuple(j + base for j in i)
                        f.write(f"*SET,{n}({','.join(map(str, idx))}),{repr(x) if isinstance(x, str) else format(x, '.15g')}\n")
            else:
                f.write(f"*SET,{n},{repr(v) if isinstance(v, str) else format(v, '.15g')}\n")


@command("PARRES")
def _parres(s, a):
    p = s.find_file(a.text(2, s.jobname), a.text(3, "parm"))
    if not p:
        raise ApdlError(f"parameter file '{a.text(2, s.jobname)}' was not found")
    if a.label(1, "NEW", "CHANGE", default="NEW") == "NEW":
        s.par.vars.clear()
    s.run_program(parse(s.read_text(p), os.path.basename(p)))


# --------------------------------------------------------------------------- files
@command("*CFOPEN")
def _cfopen(s, a):
    if s.cfile is not None:
        s.cfile.close()
    s.cfile = open(s.out_path(a.text(1), a.text(2, "cmd" if a.blank(1) else ""), a.text(3)),
                   "a" if a.label(4) == "APPEND" else "w", encoding="utf-8")


@command("*CFCLOS")
def _cfclos(s, a):
    if s.cfile is not None:
        s.cfile.close()
        s.cfile = None


@command("*CFWRITE")
def _cfwrite(s, a):
    if s.cfile is None:
        raise ApdlError("*CFWRITE: open a file with *CFOPEN first")
    parts = []
    for i in range(1, len(a) + 1):
        f = a.field(i)
        named = isinstance(f.expr, Ref) and s.par.get(f.expr.name) is None
        v = f.raw if f.expr is None or named or i == 1 and isinstance(f.expr, Ref) else a.value(i)
        parts.append("" if f.blank else v if isinstance(v, str) else f"{v:.15g}")
    if len(parts) == 2 and re.fullmatch(r"[A-Za-z_]\w*(\(.*\))?", parts[0]) and commands.resolve(parts[0]) is None:
        s.cfile.write("*SET," + ",".join(parts) + "\n")
    else:
        s.cfile.write(",".join(parts) + "\n")


def _column(s, f: Field):
    """A vector operand: the column of an array from its first element on, or None for a scalar."""
    if isinstance(f.expr, Ref) and f.expr.args is not None:
        v = s.par.get(f.expr.name)
        if isinstance(v, Array):
            idx = [1.0 if x is None else s.par.number(x) for x in f.expr.args]
            if v.kind == "STRING":
                return np.array([v.data[v._index(idx)]], dtype=object)
            return v.column(idx)
    return None


def _vwrite_rows(s, a):
    cols = []
    for i in range(1, len(a) + 1):
        if a.blank(i):
            break
        if a.raw(i).upper() == "SEQU":
            cols.append("SEQU")
            continue
        c = _column(s, a.field(i))
        cols.append(c if c is not None else a.value(i))
    n = max([len(c) for c in cols if isinstance(c, np.ndarray)] or [1])
    if s.vec["len"]:
        n = s.vec["len"][0]
    mask = s.vec["mask"]
    for k in range(n):
        if mask is not None and (k >= len(mask) or not mask[k] > 0):
            continue
        row = []
        for c in cols:
            if isinstance(c, np.ndarray):
                row.append(c[k] if k < len(c) else ("" if c.dtype == object else 0.0))
            else:
                row.append(float(k + 1) if isinstance(c, str) and c == "SEQU" else c)
        yield row


@command("*VWRITE")
def _vwrite(s, a):
    fmt = s.stmt.data[0] if s.stmt.data else ""
    for row in _vwrite_rows(s, a):
        text = write_format(s.expand(fmt), row)
        if s.cfile is not None:
            s.cfile.write(text + "\n")
        else:
            s.out(text)
    _vec_reset(s)


@command("*MSG")
def _msg(s, a):
    lab = a.label(1, "INFO", "NOTE", "WARN", "ERROR", "FATAL", "UI", default="NOTE")
    vals = [a.value(i) for i in range(2, len(a) + 1)]
    text = write_c(" ".join(ln.rstrip().removesuffix("&") for ln in s.stmt.data), [v for v in vals if v is not None])
    s.out(f" {lab}: {text}")
    if lab in ("ERROR", "FATAL"):
        s.diag("error", f"message of the input file: {text.strip()}")
    if lab == "FATAL":
        raise Stop()


def _array(s, name) -> Array:
    v = s.par.get(name)
    if not isinstance(v, Array):
        raise ApdlError(f"{name} is not an array: dimension it with *DIM first")
    return v


def _target(s, f: Field, n: int):
    """The column a vector operation writes into; the array is dimensioned when it does not exist."""
    if not isinstance(f.expr, Ref):
        raise ApdlError(f"'{f.raw}' is not an array element")
    if s.par.get(f.expr.name) is None:
        idx = [1.0 if x is None else s.par.number(x) for x in (f.expr.args or (None,))]
        s.par.set(f.expr.name, Array("ARRAY", [max(n, 1) + idx[0] - 1] + idx[1:3]))
    arr = _array(s, f.expr.name)
    idx = [1.0 if x is None else s.par.number(x) for x in (f.expr.args or (None,))]
    return arr.column(idx)


@command("*VREAD")
def _vread(s, a):
    p = s.find_file(a.text(2), a.text(3), a.text(4))
    if not p:
        raise ApdlError(f"*VREAD: file '{a.text(2)}' was not found")
    f = a.field(1)
    arr = _array(s, f.expr.name)
    order = a.label(5, "IJK", "IKJ", "JIK", "JKI", "KIJ", "KJI", default="IJK")
    n = [a.int(6, 0), a.int(7, 1), a.int(8, 1)]
    skip = a.int(9, 0)
    start = [nint(s.par.number(x)) if x is not None else 1 for x in (f.expr.args or (None,))] + [1, 1]
    vals = []
    for ln in s.read_text(p).splitlines()[skip:]:
        vals += read_fortran(s.stmt.data[0], ln)
    axes = ["IJK".index(c) for c in order]
    n[0] = n[0] or (arr.dims["IJK".index(order[0])] if not a.blank(5) else len(vals))
    it = iter(vals)
    for k3 in range(n[2]):
        for k2 in range(n[1]):
            for k1 in range(n[0]):
                v = next(it, None)
                if v is None:
                    return
                idx = list(start[:3])
                for ax, k in zip(axes, (k1, k2, k3)):
                    idx[ax] += k
                arr.set(idx, v)


@command("*TREAD")
def _tread(s, a):
    p = s.find_file(a.text(2), a.text(3), a.text(4))
    if not p:
        raise ApdlError(f"*TREAD: file '{a.text(2)}' was not found")
    t = _array(s, a.raw(1).upper())
    rows = []
    for ln in s.read_text(p).splitlines()[a.int(5, 0):]:
        v = []
        for x in re.split(r"[\s,;]+", ln.strip()):
            try:
                v.append(float(x.upper().replace("D", "E")))
            except ValueError:
                break
        if v:
            rows.append(v)
    j = t.dims[1] if len(t.dims) > 1 else 1
    if j == 1:                                               # rows of index and value
        flat = [(r[0], r[1]) for r in rows if len(r) > 1][:t.dims[0]]
        for i, (x, y) in enumerate(flat, 1):
            t.set((i, 0), x)
            t.set((i, 1), y)
        return
    if not rows:
        return
    head = rows[0] if len(rows[0]) == j else rows[0][-j:]    # the column axis, with or without a corner value
    for k, x in enumerate(head, 1):
        t.set((0, k), x)
    for i, r in enumerate(rows[1:t.dims[0] + 1], 1):
        for k, x in enumerate(r[:j + 1]):
            t.set((i, k), x)


@command("*TAXIS")
def _taxis(s, a):
    f = a.field(1)
    t = _array(s, f.expr.name)
    axis = a.int(2, 1)
    first = nint(s.par.number(f.expr.args[axis - 1])) if f.expr.args and len(f.expr.args) >= axis and f.expr.args[axis - 1] else 1
    for k in range(3, len(a) + 1):
        if not a.blank(k):
            idx = [0] * len(t.dims)
            idx[axis - 1] = max(1, first) + k - 3
            t.set(idx, a.num(k))


@command("*MWRITE")
def _mwrite(s, a):
    f = a.field(1)
    arr = _array(s, f.expr.name)
    order = a.label(5, "IJK", "JIK", default="IJK")
    d = arr.data.reshape(arr.data.shape[0], -1)
    d = d if order == "IJK" else d.T
    fmt = s.stmt.data[0] if s.stmt.data else ""
    with open(s.out_path(a.text(2), a.text(3), a.text(4)), "w", encoding="utf-8") as fh:
        fh.writelines(write_format(fmt, list(row)) + "\n" for row in (d.T if order == "IJK" else d.T))


@command("*SREAD")
def _sread(s, a):
    p = s.find_file(a.text(2), a.text(3), a.text(4))
    if not p:
        raise ApdlError(f"*SREAD: file '{a.text(2)}' was not found")
    lines = s.read_text(p).splitlines()[a.int(6, 0):]
    n = a.int(5, 128)
    arr = Array("STRING", [n, max(1, len(lines)), 1])
    for i, ln in enumerate(lines):
        arr.data[i, 0] = ln[:n]
    s.par.set(a.raw(1).upper(), arr)


# --------------------------------------------------------------------------- vector operations
def _vec_reset(s):
    s.vec.update(len=None, mask=None, col=(1, 1), fact=(1.0, 1.0, 1.0), abs=(0, 0, 0), cum=0)


@command("*VLEN")
def _vlen(s, a):
    s.vec["len"] = (a.int(1, 0), a.int(2, 1)) if a.int(1, 0) > 0 else None


@command("*VMASK")
def _vmask(s, a):
    s.vec["mask"] = None if a.blank(1) else np.array(_column(s, a.field(1)), float)


@command("*VCOL")
def _vcol(s, a):
    s.vec["col"] = (a.int(1, 0), a.int(2, 0))


@command("*VFACT")
def _vfact(s, a):
    s.vec["fact"] = (a.num(1, 1.0, True), a.num(2, 1.0, True), a.num(3, 1.0, True))


@command("*VABS")
def _vabs(s, a):
    s.vec["abs"] = (a.int(1), a.int(2), a.int(3))


@command("*VCUM")
def _vcum(s, a):
    s.vec["cum"] = a.int(1)


@command("*VSTAT")
def _vstat(s, a):
    s.out(f" vector settings: {s.vec}")


def _store(s, f: Field, r):
    """Write a vector result under the current *VLEN, *VMASK, *VFACT, *VABS and *VCUM settings, which end here."""
    v = s.vec
    r = np.atleast_1d(r)
    if r.dtype != object:
        r = np.asarray(r, float) * v["fact"][0]
        if v["abs"][0]:
            r = np.abs(r)
    n = len(r) if not v["len"] else min(len(r), v["len"][0])
    to = _target(s, f, n)
    n = min(n, len(to))
    step = v["len"][1] if v["len"] else 1
    on = np.zeros(n, bool)
    on[::step] = True
    if v["mask"] is not None:
        m = np.zeros(n)
        k = min(n, len(v["mask"]))
        m[:k] = v["mask"][:k]
        on &= m > 0
    to[:n][on] = (to[:n][on] + r[:n][on]) if v["cum"] and r.dtype != object else r[:n][on]
    _vec_reset(s)


def _operand(s, a, i, which):
    c = _column(s, a.field(i))
    if c is None:
        x = a.value(i, 0.0)
        return x if isinstance(x, str) else x * s.vec["fact"][which] if not s.vec["abs"][which] else abs(x) * s.vec["fact"][which]
    if c.dtype == object:
        return c
    c = np.array(c, float) * s.vec["fact"][which]
    return np.abs(c) if s.vec["abs"][which] else c


@command("*VFILL")
def _vfill(s, a):
    f = a.field(1)
    func = a.label(2, "DATA", "RAMP", "RAND", "GDIS", "TRIA", "BETA", "GAMM", "RIGID", "CLUSTER", default="DATA")
    n = s.vec["len"][0] if s.vec["len"] else len(_target(s, f, max(1, len(a) - 2)))
    c = [a.num(i, 0.0) for i in range(3, 13)]
    if func == "DATA":
        r = np.array([a.num(i, 0.0) for i in range(3, len(a) + 1)][:n])
    elif func == "RAMP":
        r = c[0] + c[1] * np.arange(n)
    elif func == "RAND":
        lo, hi = (0.0, 1.0) if a.blank(4) else (c[0], c[1])
        r = np.array([s.par.rng.uniform(lo, hi) for _ in range(n)])
    elif func == "GDIS":
        r = np.array([s.par.rng.gauss(c[0], 1.0 if a.blank(4) else c[1]) for _ in range(n)])
    elif func == "TRIA":
        r = np.array([s.par.rng.triangular(c[0], c[2], c[1]) for _ in range(n)])
    else:
        raise Unsupported(f"*VFILL,,{func} is not supported")
    _store(s, f, r)


@command("*VOPER")
def _voper(s, a):
    op = a.label(3)
    x, y = _operand(s, a, 2, 1), _operand(s, a, 4, 2)
    if op == "GATH":
        _store(s, a.field(1), x[np.asarray(y, int) - 1])
        return
    if op == "SCAT":
        to = _target(s, a.field(1), int(np.max(y)))
        to[np.asarray(y, int) - 1] = x[:len(y)]
        _vec_reset(s)
        return
    if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
        n = min(len(x), len(y))
        x, y = x[:n], y[:n]
    elif not isinstance(x, np.ndarray) and not isinstance(y, np.ndarray):
        x = np.full(len(_target(s, a.field(1), 1)), x)
    if op in ("LT", "LE", "EQ", "NE", "GE", "GT"):
        r = {"LT": np.less, "LE": np.less_equal, "EQ": np.equal, "NE": np.not_equal, "GE": np.greater_equal,
             "GT": np.greater}[op](x, y).astype(float)
    elif op in ("ADD", "SUB", "MULT", "MIN", "MAX", "ATN2"):
        r = {"ADD": np.add, "SUB": np.subtract, "MULT": np.multiply, "MIN": np.minimum, "MAX": np.maximum,
             "ATN2": np.arctan2}[op](x, y)
    elif op == "DIV":
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(np.asarray(y, float) == 0, 0.0, np.divide(x, np.where(np.asarray(y, float) == 0, 1.0, y)))
    elif op in ("DER1", "DER2"):
        r = np.gradient(np.asarray(x, float), np.asarray(y, float))
        r = np.gradient(r, np.asarray(y, float)) if op == "DER2" else r
    elif op in ("INT1", "INT2"):
        def cum(u):
            return np.concatenate([[0.0], np.cumsum(0.5 * (u[1:] + u[:-1]) * np.diff(y))])
        r = cum(x) + a.num(5, 0.0)
        r = cum(r) if op == "INT2" else r
    else:
        raise Unsupported(f"*VOPER: operation {op or '(blank)'} is not supported")
    _store(s, a.field(1), r)


@command("*VFUN")
def _vfun(s, a):
    fn = a.label(2)
    x = _operand(s, a, 3, 1)
    x = np.atleast_1d(x)
    k = math.pi / 180 if s.par.degrees else 1.0
    simple = {"SQRT": np.sqrt, "LOG": np.log, "LG10": np.log10, "LOG10": np.log10, "EXP": np.exp, "NINT": lambda v: np.sign(v) * np.floor(np.abs(v) + .5),
              "COPY": lambda v: v, "SIN": lambda v: np.sin(k * v), "COS": lambda v: np.cos(k * v), "TAN": lambda v: np.tan(k * v),
              "ASIN": lambda v: np.arcsin(v) / k, "ACOS": lambda v: np.arccos(v) / k, "ATAN": lambda v: np.arctan(v) / k,
              "SINH": np.sinh, "COSH": np.cosh, "TANH": np.tanh, "ABS": np.abs, "NOT": lambda v: (v <= 0).astype(float),
              "ASORT": np.sort, "DSORT": lambda v: np.sort(v)[::-1], "ASOR": np.sort, "DSOR": lambda v: np.sort(v)[::-1]}
    if fn in simple:
        with np.errstate(all="ignore"):
            r = simple[fn](x)
        if x.dtype != object and not np.all(np.isfinite(r)):
            raise ApdlError(f"*VFUN,{fn}: the function is not defined for all elements")
    elif fn == "COMP":
        r = x[s.vec["mask"][:len(x)] > 0] if s.vec["mask"] is not None else x
        s.vec["mask"] = None
    elif fn == "PWR":
        r = x ** a.num(4, 1.0)
    else:
        raise Unsupported(f"*VFUN,{fn} is not supported")
    _store(s, a.field(1), r)


@command("*VSCFUN")
def _vscfun(s, a):
    fn = a.label(2)
    x = np.asarray(_operand(s, a, 3, 1), float)
    if s.vec["len"]:
        x = x[:s.vec["len"][0]]
    if s.vec["mask"] is not None:
        m = s.vec["mask"][:len(x)] > 0
        x, where = x[:len(m)][m], np.nonzero(m)[0]
    else:
        where = np.arange(len(x))
    f = {"MAX": np.max, "MIN": np.min, "SUM": np.sum, "MEAN": np.mean, "MEDI": np.median,
         "VARI": lambda v: np.var(v, ddof=1), "STDV": lambda v: np.std(v, ddof=1), "RMS": lambda v: np.sqrt(np.mean(v ** 2)),
         "LMAX": lambda v: where[np.argmax(v)] + 1, "LMIN": lambda v: where[np.argmin(v)] + 1, "NUM": len,
         "FIRST": lambda v: next((i + 1 for i in where if x[i] != 0), 0), "LAST": lambda v: max([i + 1 for i in where if x[i] != 0] or [0])}
    if fn not in f:
        raise Unsupported(f"*VSCFUN,,{fn} is not supported")
    if not len(x):
        raise ApdlError("*VSCFUN: the vector is empty")
    t = a.field(1).expr
    s.par.assign(t.name, t.args, [float(f[fn](x))])
    _vec_reset(s)


@command("*VITRP")
def _vitrp(s, a):
    t = _array(s, a.raw(2).upper().split("(")[0])
    ops = [np.atleast_1d(np.asarray(_operand(s, a, i, 1), float)) for i in range(3, len(a) + 1)]
    n = max(len(o) for o in ops)
    r = [t.interpolate([o[min(i, len(o) - 1)] for o in ops]) for i in range(n)]
    _store(s, a.field(1), np.array(r))


def _matrix(s, name) -> np.ndarray:
    arr = _array(s, name.upper().split("(")[0])
    d = arr.data
    return d.reshape(d.shape[0], -1).astype(float)


def _put_matrix(s, name, m):
    name = name.upper().split("(")[0]
    m = np.atleast_2d(m)
    cur = s.par.get(name)
    if not isinstance(cur, Array):
        cur = Array("ARRAY", [m.shape[0], m.shape[1], 1])
        s.par.set(name, cur)
    if cur.data.shape[0] < m.shape[0] or cur.data.shape[1] < m.shape[1]:
        raise ApdlError(f"{name} is too small for a {m.shape[0]} by {m.shape[1]} result")
    cur.data[:m.shape[0], :m.shape[1], 0] = m


@command("*MOPER")
def _moper(s, a):
    op = a.label(3)
    if op == "INVERT" or op == "INVE":
        try:
            r = np.linalg.inv(_matrix(s, a.raw(2)))
        except np.linalg.LinAlgError:
            raise ApdlError(f"*MOPER: {a.raw(2)} has no inverse") from None
    elif op == "MULT":
        x, y = _matrix(s, a.raw(2)), _matrix(s, a.raw(4))
        if x.shape[1] != y.shape[0]:
            raise ApdlError(f"*MOPER: a {x.shape[0]} by {x.shape[1]} matrix cannot multiply a {y.shape[0]} by {y.shape[1]} one")
        r = x @ y
    elif op == "SORT":
        x = _matrix(s, a.raw(2))
        order = np.argsort(np.atleast_1d(np.asarray(_operand(s, a, 4, 1), float)), kind="stable")
        _put_matrix(s, a.raw(2), x[order])
        if not a.blank(1):
            _store(s, a.field(1), order + 1.0)
        return
    elif op in ("SOLV", "SOLVE"):
        r = np.linalg.solve(_matrix(s, a.raw(2)), _matrix(s, a.raw(4)))
    elif op in ("COPY",):
        r = _matrix(s, a.raw(2))
    else:
        raise Unsupported(f"*MOPER,,,{op} is not supported")
    _put_matrix(s, a.raw(1), r)


@command("*MFUN")
def _mfun(s, a):
    fn = a.label(2, "COPY", "TRAN")
    m = _matrix(s, a.raw(3))
    _put_matrix(s, a.raw(1), m.T if fn == "TRAN" else m)


@command("*TOPER")
def _toper(s, a):
    x, y = _array(s, a.raw(2).upper()), _array(s, a.raw(4).upper())
    op = a.label(3, "ADD", "SUB", default="ADD")
    r = Array(x.kind, x.dims, x.var)
    r.data[...] = x.data
    inner = tuple(slice(1, None) for _ in x.dims)
    if x.dims != y.dims:
        raise ApdlError("*TOPER: the tables have different dimensions")
    r.data[inner] = a.num(5, 1.0, True) * x.data[inner] + (1 if op == "ADD" else -1) * a.num(6, 1.0, True) * y.data[inner] \
        + a.num(7, 0.0)
    s.par.set(a.raw(1).upper(), r)


@command("*INQUIRE")
def _inquire(s, a):
    par, what = a.raw(1).upper(), a.label(2, "EXIST", "LINES", "DIRECTORY", "PSEARCH", "LOGIN", "DATE", "SIZE")
    p = s.find_file(a.text(3), a.text(4))
    if what == "EXIST":
        v = 1.0 if p else 0.0
    elif what in ("LINES", "SIZE") and p:
        v = float(len(s.read_text(p).splitlines()) if what == "LINES" else os.path.getsize(p))
    elif what == "DIRECTORY":
        v = s.workdir
    else:
        raise ApdlError(f"/INQUIRE,,{what}: no such file or item")
    s.par.assign(par, None, [v])


command("/INQUIRE")(_inquire)
