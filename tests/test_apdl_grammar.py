"""The published grammar (docs/modules/reference/examples/apdl.ebnf) against the tokenizer and the parser.

The grammar file is executed here by a small W3C EBNF engine: it recognises input files, and it makes random ones that the
parser must accept.  So the documentation cannot describe another language than the program reads."""
import os
import random
import re

import pytest

from elmerstudio.core.apdl.lexer import EOL, tokenize
from elmerstudio.core.apdl.parser import parse, parse_field
from elmerstudio.core.apdl.values import Parameters

GRAMMAR = os.path.join(os.path.dirname(__file__), "..", "docs", "modules", "reference", "examples", "apdl.ebnf")


class Ebnf:
    TOKEN = re.compile(r'\s*(?:(::=)|"([^"]*)"|\'([^\']*)\'|(\[\^?(?:#x[0-9A-F]+|[^\]])+\])|#x([0-9A-F]+)|(\w+)|([()|*+?&-]))')

    def __init__(self, text):
        text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
        self.t, pos = [], 0
        while text[pos:].strip():
            m = self.TOKEN.match(text, pos)
            assert m, f"grammar not understood at {text[pos:pos + 40]!r}"
            pos = m.end()
            d, a, b, cls, hexa, name, punct = m.groups()
            self.t.append(("def",) if d else ("lit", a if a is not None else b) if a is not None or b is not None else
                          ("cls", self.char_class(cls)) if cls else ("lit", chr(int(hexa, 16))) if hexa else
                          ("name", name) if name else ("p", punct))
        self.rules, self.i = {}, 0
        while self.i < len(self.t):
            name = self.t[self.i][1]
            self.i += 2
            self.rules[name] = self.alt()

    @staticmethod
    def char_class(c):
        neg = c.startswith("[^")
        body = re.sub(r"#x([0-9A-F]+)", lambda m: re.escape(chr(int(m.group(1), 16))), c[2 if neg else 1:-1])
        body = body.replace("[", r"\[")
        if body.endswith("+-"):
            body = body[:-1] + r"\-"
        return re.compile(f"[{'^' if neg else ''}{body}]")

    def ends(self):
        return self.i >= len(self.t) or self.t[self.i] in (("p", "|"), ("p", ")")) or \
            self.i + 1 < len(self.t) and self.t[self.i + 1] == ("def",)

    def alt(self):
        items = [self.seq()]
        while self.i < len(self.t) and self.t[self.i] == ("p", "|"):
            self.i += 1
            items.append(self.seq())
        return ("alt", items) if len(items) > 1 else items[0]

    def seq(self):
        items = []
        while not self.ends():
            e = self.item()
            if self.i < len(self.t) and self.t[self.i] == ("p", "-"):
                self.i += 1
                e = ("not", e, self.item())
            items.append(e)
        return ("seq", items)

    def item(self):
        k = self.t[self.i]
        self.i += 1
        if k == ("p", "&"):
            return ("ahead", self.item())
        if k == ("p", "("):
            e = self.alt()
            self.i += 1
        else:
            e = k
        while self.i < len(self.t) and self.t[self.i] in (("p", "*"), ("p", "+"), ("p", "?")):
            e = (self.t[self.i][1], e)
            self.i += 1
        return e

    # ------------------------------------------------ recognise: the end of the match from *pos*, or None
    def match(self, e, s, pos, memo):
        k = e[0]
        if k == "name":
            key = (e[1], pos)
            if key not in memo:
                memo[key] = None
                memo[key] = self.match(self.rules[e[1]], s, pos, memo)
            return memo[key]
        if k == "lit":
            return pos + len(e[1]) if s[pos:pos + len(e[1])].upper() == e[1].upper() else None
        if k == "cls":
            return pos + 1 if pos < len(s) and e[1].match(s[pos]) else None
        if k == "seq":
            for x in e[1]:
                pos = self.match(x, s, pos, memo)
                if pos is None:
                    return None
            return pos
        if k == "alt":
            return next((r for r in (self.match(x, s, pos, memo) for x in e[1]) if r is not None), None)
        if k == "ahead":
            return pos if self.match(e[1], s, pos, memo) is not None else None
        if k == "not":
            return None if self.match(e[2], s, pos, memo) is not None else self.match(e[1], s, pos, memo)
        n = 0
        while (r := self.match(e[1], s, pos, memo)) is not None and r > pos:
            pos, n = r, n + 1
            if k == "?":
                break
        return None if k == "+" and n == 0 else pos

    def accepts(self, text, rule="Program"):
        return self.match(("name", rule), text, 0, {}) == len(text)

    # ------------------------------------------------ generate
    def make(self, e, rng, depth=0):
        k = e[0]
        if k == "name":
            if e[1] in ("Comment", "Substitution") and depth > 3:
                return "!x" if e[1] == "Comment" else "%A%"
            return self.make(self.rules[e[1]], rng, depth + 1)
        if k == "lit":
            return e[1]
        if k == "cls":
            return rng.choice([c for c in "abXY019_.-+/ ()EeDd*%;" if e[1].match(c)] or ["0"])
        if k == "seq":
            return "".join(self.make(x, rng, depth) for x in e[1])
        if k == "alt":
            return self.make(e[1][-1] if depth > 26 and len(e[1]) < 3 else rng.choice(e[1]), rng, depth)
        if k == "ahead":
            return ""
        if k == "not":
            for _ in range(50):
                t = self.make(e[1], rng, depth)
                if self.match(e[2], t + "\n", 0, {}) is None:
                    return t
            return "K"
        most = {"?": 1, "*": 2, "+": 2}[k]
        n = rng.randint(1 if k == "+" else 0, most if depth < 14 else (1 if k == "+" else 0))
        return "".join(self.make(e[1], rng, depth) for _ in range(n))


@pytest.fixture(scope="module")
def grammar():
    with open(GRAMMAR, encoding="utf-8") as f:
        return Ebnf(f.read())


VALID = ["", "\n", "/PREP7\n", "K,1,0,0\n", "k , 1 , 0\n", "A=1\n", "A(1,2)=1,2,3\n", "A=\n", "X=-4**2+3*(B-1)/2\n",
         "N,(1:6),(2:12:2)\n", "/COM, any $ text ! here\n", "/TITLE, beam %L% long ! note\n", "K,1 $ K,2 $ L,1,2 ! c\n",
         "*VWRITE,A(1),'x'\n(F8.2,A8)\n", "*IF,A,EQ,1,AND,B,LT,2,THEN\nK,1\n*ELSEIF,A,GT,3\n*ELSE\n*ENDIF\n",
         "*IF,A,EQ,1,:END\n:END\n", "*DO,I,1,10,2\n*IF,I,EQ,5,EXIT\n*ENDDO\n", "*DOWHILE,A\nA=A-1\n*ENDDO\n",
         "*CREATE,M,mac\n*IF,broken\n  anything $ goes\n*END\n*USE,M,1\n", "/INPUT,file,inp,..\\dir\n", "MP,EX,1,2.1E11\n",
         "NBLOCK,3\n(3i8,6e16.9)\n       1       0       0\nN,R5.3,LOC,       -1,\n", "D,ALL,ALL\nF%I%,1\n"]
INVALID = ["*DO,I,1,3\nK,1\n", "*ENDDO\n", "*IF,A,EQ,1,THEN\n", "*ELSE\n", ",1,2\n", "A=(1+2\n", "A=1+\n", "A='open\n",
           "*IF,A,IS,1,THEN\n*ENDIF\n", "*CREATE,M\nK,1\n", "K 1,2\n", "A=B * C\n"]


@pytest.mark.parametrize("text", VALID)
def test_grammar_and_parser_accept(grammar, text):
    assert grammar.accepts(text)
    assert not parse(text).errors, [str(d) for d in parse(text).errors]


@pytest.mark.parametrize("text", INVALID)
def test_grammar_and_parser_reject(grammar, text):
    assert not grammar.accepts(text)
    assert parse(text).errors


def test_parser_accepts_what_the_grammar_makes(grammar):
    rng, made = random.Random(7), 0
    for _ in range(1500):
        text = grammar.make(("name", "Element"), rng)
        if len(text) > 4000 or not grammar.accepts(text):
            continue                          # ordered choice: a random derivation need not be the one the grammar takes
        made += 1
        errors = parse(text).errors
        assert not errors, f"{text!r}: {errors[0]}"
    assert made > 700


def test_tokens_cover_the_source(grammar):
    rng = random.Random(3)
    for text in VALID + INVALID + [grammar.make(("name", "Element"), rng) for _ in range(300)]:
        lines = text.split("\n")
        rows = {}
        for t in tokenize(text):
            if t.kind != EOL:
                rows.setdefault(t.line, []).append(t)
        for no, toks in rows.items():
            pos = 0
            for t in toks:
                assert t.col >= pos and lines[no - 1][t.col:t.end] == t.text
                assert not lines[no - 1][pos:t.col].strip()
                pos = t.end
            assert not lines[no - 1][pos:].strip()


@pytest.mark.parametrize("text,value", [
    ("-4**2", -16), ("(-4)**2", 16), ("2**3**2", 512), ("8/4/2", 1), ("2+3*4", 14), ("5<3", 3), ("5>3", 5), ("-2*3", -6),
    ("1.5D3", 1500), ("123-002", 1.23), ("123-2", 121), ("SIGN(3,-1)", -3), ("MOD(7,0)", 0), ("NINT(-2.5)", -3),
    ("STRLENG(STRCAT('ab','c'))", 3), ("ATAN2(1,1)*4/ACOS(-1)", 1), ("EXP(81)", 0)])
def test_expressions(text, value):
    assert Parameters().eval(parse_field(text).expr) == pytest.approx(value)
