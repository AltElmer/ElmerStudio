"""The APDL tokenizer.

APDL is read line by line, and what a character means depends on the command it stands in: ``$`` separates two commands
but is plain text in ``/COM``; the line after ``*VWRITE`` is a format; the lines after ``NBLOCK`` are fixed-format numbers.
The tokenizer keeps that context, so the parser and the editor's highlighter need no rules of their own.

Every character of the source belongs to one token or is a blank between two tokens (tests/test_apdl_grammar.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# token kinds
COMMAND, NAME, NUMBER, STRING, SUBST, OP, COMMA, LPAREN, RPAREN, ASSIGN, COLON, SEP, LABEL, TEXT, COMMENT, FORMAT, DATA, \
    MACRO, BAD, EOL = ("command", "name", "number", "string", "subst", "op", "comma", "lparen", "rparen", "assign",
                       "colon", "sep", "label", "text", "comment", "format", "data", "macro", "bad", "eol")

RAW_WHOLE = ("C***", "/COM")                                   # the whole rest of the line is text
RAW_TEXT = ("/TITLE", "/STITLE", "/SYP", "/TLABEL")            # ... up to a "!"
FORMATTED = ("*VWRITE", "*VREAD", "*MWRITE", "*MSG")           # the next line is a format
BLOCKS = ("NBLOCK", "EBLOCK", "CMBLOCK", "ETBLOCK", "RLBLOCK", "SECBLOCK", "SFEBLOCK", "BFBLOCK", "BFEBLOCK")


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    line: int           # 1-based
    col: int            # 0-based

    @property
    def end(self) -> int:
        return self.col + len(self.text)


_HEAD = re.compile(r"(?:C\*\*\*|[*/~]?(?:[A-Za-z]|%[^%\n]*%)(?:\w|%[^%\n]*%)*)", re.IGNORECASE)
_NAME = re.compile(r"[A-Za-z_]\w*[ \t]*")
_EQUALS = re.compile(r"[ \t]*=")
_LABEL = re.compile(r":[A-Za-z_]\w*")
_DATA = re.compile(r"\s*(?:\(|[-+]?[\d.])")
_DATA_FMT = re.compile(r"\s*\(")
_END = re.compile(r"\s*\*END\s*(?:$|[!$,])", re.IGNORECASE)
_FIELD = re.compile(r"""
    (?P<ws>[ \t]+)
  | (?P<comment>!.*)
  | (?P<sep>\$)
  | (?P<comma>,)
  | (?P<string>'[^']*')
  | (?P<number>(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+|[-+]0\d\d(?!\d))?(?![A-Za-z_]))
  | (?P<name>[A-Za-z_]\w*)
  | (?P<subst>%[^%,\n]+%)
  | (?P<op>\*\*|[-+*/<>])
  | (?P<lparen>\()
  | (?P<rparen>\))
  | (?P<colon>:)
  | (?P<assign>=)
  | (?P<bad>.)
""", re.VERBOSE)
_KIND = {"comment": COMMENT, "sep": SEP, "comma": COMMA, "string": STRING, "number": NUMBER, "name": NAME, "subst": SUBST,
         "op": OP, "lparen": LPAREN, "rparen": RPAREN, "colon": COLON, "assign": ASSIGN, "bad": BAD}


def _is_assignment(text: str, pos: int) -> bool:
    """Whether NAME = or NAME(subscripts) = stands at *pos*."""
    m = _NAME.match(text, pos)
    if not m:
        return False
    pos, depth, quoted = m.end(), 0, False
    if text[pos:pos + 1] == "(":
        while pos < len(text):
            c = text[pos]
            pos += 1
            if c == "'":
                quoted = not quoted
            elif not quoted:
                if c in "!$":
                    return False
                depth += (c == "(") - (c == ")")
                if depth == 0:
                    break
        if depth:
            return False
    return _EQUALS.match(text, pos) is not None


class LineLexer:
    """Tokenizes one physical line after the other; ``state`` is what the next line is read as.

    state: "" (commands), "format" (after *VWRITE ...), "msg" (a *MSG format that may continue with &), "block" (data of an
    NBLOCK ...), "macro" (between *CREATE and *END)."""

    def __init__(self, state: str = ""):
        self.state = state

    def line(self, text: str, no: int) -> list[Token]:
        out: list[Token] = []
        state = self.state
        if state in ("format", "msg"):
            self.state = "msg" if state == "msg" and text.rstrip().endswith("&") else ""
            return [Token(FORMAT, text, no, 0)] if text else []
        if state == "block":
            if _DATA_FMT.match(text):
                return [Token(FORMAT, text, no, 0)]
            if _DATA.match(text):
                return [Token(DATA, text, no, 0)]
            self.state = ""
        elif state == "macro":
            if not _END.match(text):
                return [Token(MACRO, text, no, 0)] if text.strip() else []
            self.state = ""
        pos, n = 0, len(text)
        start = True                                            # at the first character of a statement
        head = ""
        while pos < n:
            c = text[pos]
            if c in " \t":
                pos += 1
                continue
            if start:
                m = _LABEL.match(text, pos)
                if m:
                    out.append(Token(LABEL, m.group(), no, pos))
                    pos, start, head = m.end(), False, ""
                    continue
                if _is_assignment(text, pos):
                    start, head = False, "="                    # its parts follow as ordinary field tokens
                    continue
                m = _HEAD.match(text, pos)
                if m:
                    head = m.group().upper()
                    if head.startswith("C***"):
                        head = "C***"
                    out.append(Token(COMMAND, text[pos:m.end()], no, pos))
                    pos, start = m.end(), False
                    if head in RAW_WHOLE:
                        if pos < n:
                            out.append(Token(TEXT, text[pos:], no, pos))
                        return out
                    if head in RAW_TEXT:
                        stop = text.find("!", pos)
                        stop = n if stop < 0 else stop
                        if text[pos:stop].strip():
                            lead = pos
                            if text[pos:stop].lstrip().startswith(","):
                                lead = text.index(",", pos)
                                out.append(Token(COMMA, ",", no, lead))
                                lead += 1
                            if text[lead:stop].strip():
                                out.append(Token(TEXT, text[lead:stop], no, lead))
                        if stop < n:
                            out.append(Token(COMMENT, text[stop:], no, stop))
                        return out
                    if head in FORMATTED:
                        self.state = "msg" if head == "*MSG" else "format"
                    elif head in BLOCKS:
                        self.state = "block"
                    elif head == "*CREATE":
                        self.state = "macro"
                    continue
            m = _FIELD.match(text, pos)
            kind = m.lastgroup
            if kind == "ws":
                pos = m.end()
                continue
            # a blank and a star make the rest of the line a comment ("*" and "**" are operators only without a blank)
            if kind == "op" and m.group()[0] == "*" and pos > 0 and text[pos - 1] in " \t":
                out.append(Token(COMMENT, text[pos:], no, pos))
                return out
            out.append(Token(_KIND[kind], m.group(), no, pos))
            pos = m.end()
            start = kind == "sep"
            if kind == "comment":
                return out
        return out


def tokenize(text: str, state: str = "") -> list[Token]:
    """All tokens of *text*; an EOL token ends every line."""
    lx, out = LineLexer(state), []
    for no, ln in enumerate(split_lines(text), 1):
        out += lx.line(ln, no)
        out.append(Token(EOL, "", no, len(ln)))
    return out


def split_lines(text: str) -> list[str]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines
