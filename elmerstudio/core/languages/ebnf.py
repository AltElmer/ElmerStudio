"""Executable W3C EBNF (+ PEG ordered choice and lookahead) parser, recognizer, and sentence generator.

Grammar notation (matching docs/modules/reference/examples/apdl.ebnf):
  Rule ::= Expr
  A | B        ordered choice (PEG semantics: first match wins, unambiguous)
  A B          sequence
  A?  A*  A+   optional, zero-or-more, one-or-more
  A - B        match A only when B does not match at the same position
  &A           positive lookahead (A must follow; consumes nothing)
  !A           negative lookahead (A must not follow; consumes nothing)
  "lit"        case-insensitive literal (or case-sensitive when case_sensitive=True)
  'lit'        case-sensitive literal
  [a-z#x09]    character class ([^...] negated)
  #x0A         single Unicode code point
  /* ... */    block comment

This module is zero-dependency pure Python. It lets the canonical `.ebnf` specification files in
`docs/modules/reference/examples/grammars/` act both as human-readable reference documentation and as
an executable conformance/fuzzing oracle for every runtime parser.
"""
from __future__ import annotations

import os
import random
import re
from pathlib import Path
from typing import Any

# Locate docs/modules/reference/examples/grammars relative to the package root
_REPO_ROOT = Path(__file__).resolve().parents[3]
GRAMMARS_DIR = _REPO_ROOT / "docs" / "modules" / "reference" / "examples" / "grammars"

_EBNF_TOKEN = re.compile(
    r'\s*(?:(::=)|"([^"]*)"|\'([^\']*)\'|(\[\^?(?:#x[0-9A-Fa-f]+|[^\]])+\])|#x([0-9A-Fa-f]+)|([A-Za-z_]\w*)|([()|*+?&!-]))'
)


class EbnfError(ValueError):
    """Raised when an EBNF grammar specification itself has a syntax or reference error."""


def _strip_ebnf_comments(text: str) -> str:
    """Strip /* ... */ comments only outside quoted literals and character classes."""
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in "\"'":
            q = ch
            j = i + 1
            while j < n and text[j] != q:
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                j += 1
            out.append(text[i:min(j + 1, n)])
            i = j + 1
        elif ch == "[":
            j = i + 1
            while j < n and text[j] != "]":
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                j += 1
            out.append(text[i:min(j + 1, n)])
            i = j + 1
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            if j == -1:
                raise EbnfError("unterminated /* comment in EBNF grammar")
            out.append(" ")
            i = j + 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _unescape_lit(s: str) -> str:
    return s.replace(r"\r", "\r").replace(r"\n", "\n").replace(r"\t", "\t").replace(r"\\", "\\")


class EbnfGrammar:
    """Parsed W3C EBNF / PEG grammar capable of recognizing and generating sentences."""

    def __init__(self, text: str, *, case_sensitive_double_quotes: bool = False, name: str = "<ebnf>"):
        self.name = name
        self.case_sensitive_dq = case_sensitive_double_quotes
        cleaned = _strip_ebnf_comments(text)
        self._tokens: list[tuple[Any, ...]] = []
        pos = 0
        while cleaned[pos:].strip():
            m = _EBNF_TOKEN.match(cleaned, pos)
            if not m:
                raise EbnfError(f"{name}: unrecognized grammar token near {cleaned[pos:pos + 40]!r}")
            pos = m.end()
            d, dq, sq, cls, hexa, ident, punct = m.groups()
            if d:
                self._tokens.append(("def",))
            elif dq is not None:
                lit = _unescape_lit(dq)
                self._tokens.append(("lit_cs" if case_sensitive_double_quotes else "lit_ci", lit))
            elif sq is not None:
                self._tokens.append(("lit_cs", _unescape_lit(sq)))
            elif cls is not None:
                self._tokens.append(("cls", self._compile_char_class(cls), cls))
            elif hexa is not None:
                self._tokens.append(("lit_cs", chr(int(hexa, 16))))
            elif ident is not None:
                self._tokens.append(("name", ident))
            else:
                self._tokens.append(("p", punct))
        self.rules: dict[str, Any] = {}
        self._i = 0
        while self._i < len(self._tokens):
            tok = self._tokens[self._i]
            if tok[0] != "name" or self._i + 1 >= len(self._tokens) or self._tokens[self._i + 1] != ("def",):
                raise EbnfError(f"{name}: expected rule definition near {tok!r}")
            rule_name = tok[1]
            self._i += 2
            if rule_name in self.rules:
                raise EbnfError(f"{name}: duplicate rule {rule_name!r}")
            self.rules[rule_name] = self._parse_alt()
        self._check_references()

    @classmethod
    def from_file(cls, path: str | os.PathLike[str], **kw: Any) -> EbnfGrammar:
        p = Path(path)
        return cls(p.read_text(encoding="utf-8"), name=p.name, **kw)

    @staticmethod
    def _compile_char_class(spec: str) -> re.Pattern[str]:
        neg = spec.startswith("[^")
        raw = spec[2 if neg else 1:-1]
        body = re.sub(r"#x([0-9A-Fa-f]+)", lambda m: re.escape(chr(int(m.group(1), 16))), raw)
        body = body.replace("[", r"\[")
        if body.endswith("-") and not body.endswith(r"\-"):
            body = body[:-1] + r"\-"
        return re.compile(f"[{'^' if neg else ''}{body}]")

    def _ends(self) -> bool:
        if self._i >= len(self._tokens):
            return True
        tok = self._tokens[self._i]
        if tok in (("p", "|"), ("p", ")")):
            return True
        return self._i + 1 < len(self._tokens) and self._tokens[self._i + 1] == ("def",)

    def _parse_alt(self) -> Any:
        items = [self._parse_seq()]
        while self._i < len(self._tokens) and self._tokens[self._i] == ("p", "|"):
            self._i += 1
            items.append(self._parse_seq())
        return ("alt", items) if len(items) > 1 else items[0]

    def _parse_seq(self) -> Any:
        items = []
        while not self._ends():
            e = self._parse_item()
            if self._i < len(self._tokens) and self._tokens[self._i] == ("p", "-"):
                self._i += 1
                e = ("not", e, self._parse_item())
            items.append(e)
        return ("seq", items) if len(items) != 1 else items[0]

    def _parse_item(self) -> Any:
        tok = self._tokens[self._i]
        self._i += 1
        if tok == ("p", "&"):
            return ("ahead", self._parse_item())
        if tok == ("p", "!"):
            return ("nahead", self._parse_item())
        if tok == ("p", "("):
            e = self._parse_alt()
            if self._i >= len(self._tokens) or self._tokens[self._i] != ("p", ")"):
                raise EbnfError(f"{self.name}: unclosed '(' in grammar")
            self._i += 1
        else:
            e = tok
        while self._i < len(self._tokens) and self._tokens[self._i] in (("p", "*"), ("p", "+"), ("p", "?")):
            e = (self._tokens[self._i][1], e)
            self._i += 1
        return e

    def _check_references(self) -> None:
        missing: set[str] = set()

        def walk(e: Any) -> None:
            k = e[0]
            if k == "name":
                if e[1] not in self.rules:
                    missing.add(e[1])
            elif k in ("seq", "alt"):
                for x in e[1]:
                    walk(x)
            elif k == "not":
                walk(e[1])
                walk(e[2])
            elif k in ("*", "+", "?", "ahead", "nahead"):
                walk(e[1])

        for expr in self.rules.values():
            walk(expr)
        if missing:
            raise EbnfError(f"{self.name}: undefined rules referenced: {sorted(missing)}")

    # ------------------------------------------------------------------ packrat recognizer
    def _match(self, e: Any, s: str, pos: int, memo: dict[tuple[str, int], int | None]) -> int | None:
        k = e[0]
        if k == "name":
            key = (e[1], pos)
            if key not in memo:
                memo[key] = None
                memo[key] = self._match(self.rules[e[1]], s, pos, memo)
            return memo[key]
        if k == "lit_ci":
            lit = e[1]
            return pos + len(lit) if s[pos:pos + len(lit)].upper() == lit.upper() else None
        if k == "lit_cs":
            lit = e[1]
            return pos + len(lit) if s.startswith(lit, pos) else None
        if k == "cls":
            return pos + 1 if pos < len(s) and e[1].match(s[pos]) else None
        if k == "seq":
            for x in e[1]:
                pos = self._match(x, s, pos, memo)
                if pos is None:
                    return None
            return pos
        if k == "alt":
            for x in e[1]:
                r = self._match(x, s, pos, memo)
                if r is not None:
                    return r
            return None
        if k == "ahead":
            return pos if self._match(e[1], s, pos, memo) is not None else None
        if k == "nahead":
            return pos if self._match(e[1], s, pos, memo) is None else None
        if k == "not":
            return None if self._match(e[2], s, pos, memo) is not None else self._match(e[1], s, pos, memo)
        # ?, *, +
        n = 0
        while True:
            r = self._match(e[1], s, pos, memo)
            if r is None or r == pos:
                break
            pos, n = r, n + 1
            if k == "?":
                break
        return None if k == "+" and n == 0 else pos

    def accepts(self, text: str, rule: str | None = None) -> bool:
        """Return True iff *rule* (default: the first rule in the grammar) matches all of *text*."""
        start_rule = rule or next(iter(self.rules))
        if start_rule not in self.rules:
            raise EbnfError(f"{self.name}: unknown start rule {start_rule!r}")
        return self._match(("name", start_rule), text, 0, {}) == len(text)

    # ------------------------------------------------------------------ deterministic sentence generator
    def generate(self, rule: str | None = None, *, seed: int = 0, max_depth: int = 12) -> str:
        """Generate a valid random sentence from *rule* for grammar-to-parser conformance fuzzing."""
        start_rule = rule or next(iter(self.rules))
        rng = random.Random(seed)
        return self._make(("name", start_rule), rng, 0, max_depth)

    def _make(self, e: Any, rng: random.Random, depth: int, max_depth: int) -> str:
        k = e[0]
        if k == "name":
            return self._make(self.rules[e[1]], rng, depth + 1, max_depth)
        if k == "lit_cs":
            return e[1]
        if k == "lit_ci":
            lit = e[1]
            return lit.lower() if rng.random() < 0.3 else lit
        if k == "cls":
            pat = e[1]
            pool = [c for c in "abcXYZ0129_ .-+/(),:;=" if pat.match(c)]
            if not pool:
                pool = [chr(cp) for cp in range(32, 127) if pat.match(chr(cp))]
            return rng.choice(pool) if pool else "a"
        if k == "seq":
            return "".join(self._make(x, rng, depth, max_depth) for x in e[1])
        if k == "alt":
            opts = e[1]
            if depth >= max_depth:
                return self._make(opts[-1], rng, depth, max_depth)
            return self._make(rng.choice(opts), rng, depth, max_depth)
        if k in ("ahead", "nahead"):
            return ""
        if k == "not":
            for _ in range(16):
                cand = self._make(e[1], rng, depth, max_depth)
                if self._match(e[2], cand, 0, {}) is None:
                    return cand
            return self._make(e[1], rng, depth, max_depth)
        if k == "?":
            return "" if depth >= max_depth or rng.random() < 0.5 else self._make(e[1], rng, depth, max_depth)
        if k == "*":
            n = 0 if depth >= max_depth else rng.randint(0, 2)
            return "".join(self._make(e[1], rng, depth, max_depth) for _ in range(n))
        if k == "+":
            n = 1 if depth >= max_depth else rng.randint(1, 3)
            return "".join(self._make(e[1], rng, depth, max_depth) for _ in range(n))
        return ""


def load_grammar(filename: str, **kw: Any) -> EbnfGrammar:
    """Load one of Elmer Studio's canonical `.ebnf` specifications by filename."""
    return EbnfGrammar.from_file(GRAMMARS_DIR / filename, **kw)
