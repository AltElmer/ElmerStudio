"""Shared primitives for Elmer Studio's canonical backend language parsers, validators, and transpilers.

Every backend language driver produces lossless span-preserving tokens, a typed AST, structured diagnostics
with exact line/column locations, and (where defined) bidirectional lowering to/from the Canonical IR.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Generic, Literal, Protocol, TypeVar, runtime_checkable

Severity = Literal["error", "warning", "info"]
T = TypeVar("T")


@dataclass(frozen=True)
class Span:
    """1-based line/column range and 0-based character offsets inside *source*."""
    source: str
    line: int
    col: int
    end_line: int
    end_col: int
    start: int
    end: int

    def merge(self, other: Span) -> Span:
        if self.start <= other.start:
            a, b = self, other
        else:
            a, b = other, self
        end = b if b.end >= a.end else a
        return Span(a.source, a.line, a.col, end.end_line, end.end_col, a.start, end.end)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "line": self.line,
            "col": self.col,
            "end_line": self.end_line,
            "end_col": self.end_col,
            "start": self.start,
            "end": self.end,
        }


class LineIndex:
    """Fast O(log N) conversion from character offsets to 1-based (line, col)."""

    def __init__(self, text: str, source: str = "<string>"):
        self.text = text
        self.source = source
        self.starts: list[int] = [0]
        pos = 0
        while True:
            nl = text.find("\n", pos)
            if nl == -1:
                break
            self.starts.append(nl + 1)
            pos = nl + 1

    def line_col(self, offset: int) -> tuple[int, int]:
        offset = max(0, min(offset, len(self.text)))
        idx = bisect_right(self.starts, offset) - 1
        return idx + 1, offset - self.starts[idx] + 1

    def span(self, start: int, end: int) -> Span:
        end = max(start, end)
        l1, c1 = self.line_col(start)
        l2, c2 = self.line_col(end)
        return Span(self.source, l1, c1, l2, c2, start, end)

    def line_text(self, line: int) -> str:
        if line < 1 or line > len(self.starts):
            return ""
        s = self.starts[line - 1]
        e = self.starts[line] - 1 if line < len(self.starts) else len(self.text)
        return self.text[s:e].rstrip("\r")


@dataclass(frozen=True)
class Token:
    """One lexical token, optionally carrying leading comments/whitespace as *trivia*."""
    kind: str
    text: str
    span: Span
    trivia: tuple[Token, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind, "text": self.text, "span": self.span.to_dict()}
        if self.trivia:
            d["trivia"] = [t.to_dict() for t in self.trivia]
        return d


@dataclass(frozen=True)
class Diagnostic:
    """Structured lexical, syntactic, schema, or transpilation diagnostic."""
    severity: Severity
    code: str
    message: str
    span: Span
    hint: str = ""

    def format(self, text: str | None = None) -> str:
        head = f"{self.span.source}:{self.span.line}:{self.span.col}: {self.severity}[{self.code}]: {self.message}"
        out = [head]
        if text is not None and self.span.line >= 1:
            idx = LineIndex(text, self.span.source)
            src_line = idx.line_text(self.span.line)
            if src_line or self.span.line <= len(idx.starts):
                out.append(f"  {self.span.line:4d} | {src_line}")
                width = max(1, (self.span.end_col - self.span.col) if self.span.end_line == self.span.line else 1)
                caret = " " * max(0, self.span.col - 1) + "^" * width
                out.append(f"       | {caret}")
        if self.hint:
            out.append(f"  hint: {self.hint}")
        return "\n".join(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "span": self.span.to_dict(),
            "hint": self.hint,
        }


@dataclass(frozen=True)
class ParseResult(Generic[T]):
    """Outcome of parsing (and optionally validating) a source document."""
    language: str
    ast: T | None
    tokens: tuple[Token, ...]
    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not any(d.severity == "error" for d in self.diagnostics)

    @property
    def errors(self) -> tuple[Diagnostic, ...]:
        return tuple(d for d in self.diagnostics if d.severity == "error")

    @property
    def warnings(self) -> tuple[Diagnostic, ...]:
        return tuple(d for d in self.diagnostics if d.severity == "warning")

    def format_diagnostics(self, text: str | None = None) -> str:
        return "\n".join(d.format(text) for d in self.diagnostics)

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "ok": self.ok,
            "ast": ast_to_dict(self.ast),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }


@dataclass(frozen=True)
class TranspileResult:
    """Outcome of cross-transpiling from one backend language to another via Canonical IR."""
    source_language: str
    target_language: str
    text: str
    diagnostics: tuple[Diagnostic, ...] = ()
    unsupported: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not any(d.severity == "error" for d in self.diagnostics)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_language": self.source_language,
            "target_language": self.target_language,
            "ok": self.ok,
            "text": self.text,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "unsupported": list(self.unsupported),
        }


def ast_to_dict(obj: Any) -> Any:
    """Deterministic JSON-friendly conversion of frozen AST dataclasses, tuples, and primitives."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Span):
        return obj.to_dict()
    if isinstance(obj, (Token, Diagnostic)):
        return obj.to_dict()
    if is_dataclass(obj):
        out: dict[str, Any] = {"_type": type(obj).__name__}
        for f in fields(obj):
            out[f.name] = ast_to_dict(getattr(obj, f.name))
        return out
    if isinstance(obj, (list, tuple)):
        return [ast_to_dict(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): ast_to_dict(v) for k, v in obj.items()}
    return repr(obj)


@runtime_checkable
class LanguageDriver(Protocol):
    """Uniform contract implemented by every backend language module."""
    name: str
    aliases: tuple[str, ...]
    extensions: tuple[str, ...]
    grammar_file: str

    def tokenize(self, text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
        ...

    def parse(self, text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[Any]:
        ...

    def validate(self, ast: Any, source: str = "<string>", **options: Any) -> tuple[Diagnostic, ...]:
        ...

    def render(self, ast: Any) -> str:
        ...

    def to_ir(self, ast: Any) -> tuple[Any, tuple[str, ...]]:
        ...

    def from_ir(self, ir: Any) -> tuple[Any, tuple[str, ...]]:
        ...
