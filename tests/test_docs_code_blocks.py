"""Every Python source block in docs/modules/reference/pages/programming.adoc
and docs/modules/reference/pages/headless.adoc must run against the real API.

Each block is executed end to end (all blocks of a page share one namespace,
like a notebook, with CWD redirected to a scratch directory). The namespace
starts EMPTY: a block must import what it uses, exactly as a reader copying it
would have to. A snippet that calls a nonexistent builder method
(add_parameters, add_block, add_difference ...) fails when it is executed.

Without Elmer the blocks cannot run, so checks that need no solver also run
everywhere: every name a block uses is imported or defined by the block (or an
earlier block of the page), and the pages use AsciiDoc tables and
cross-reference anchors that exist.
"""
from __future__ import annotations

import ast
import builtins
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES = [
    ROOT / "docs" / "modules" / "reference" / "pages" / "programming.adoc",
    ROOT / "docs" / "modules" / "reference" / "pages" / "headless.adoc",
]

BLOCK_RE = re.compile(r"\[source,python\]\n----\n(.*?)\n----", re.S)


def _python_blocks(page: Path) -> list[str]:
    return BLOCK_RE.findall(page.read_text(encoding="utf-8"))


def test_docs_have_python_blocks():
    """The extraction pattern still matches the pages (an empty list would make every check below vacuous)."""
    counts = {p.name: len(_python_blocks(p)) for p in PAGES}
    assert counts["programming.adoc"] >= 5 and counts["headless.adoc"] >= 1, counts


def _bound_names(tree: ast.AST) -> set[str]:
    bound = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
    return bound


def test_docs_blocks_use_only_names_they_import_or_define():
    """A reader copies a block into an empty script: it may rely on names defined by earlier blocks of the page
    (notebook style) but not on anything a test harness injects (a pytest fixture, a pre-imported module)."""
    problems = []
    for page in PAGES:
        known = set(dir(builtins))
        for number, block in enumerate(_python_blocks(page), 1):
            tree = ast.parse(block)
            known |= _bound_names(tree)
            used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            problems += [f"{page.name} block {number}: '{u}' is not imported or defined" for u in sorted(used - known)]
    assert not problems, "\n".join(problems)


def _heading_ids(text: str) -> set[str]:
    ids = set(re.findall(r"^\[#([\w-]+)\]", text, re.M))
    for title in re.findall(r"^=+ (.+)$", text, re.M):
        ids.add("_" + re.sub(r"[^\w]+", "_", title.strip().lower()).strip("_"))
    return ids


def test_docs_pages_use_asciidoc_tables_and_existing_anchors():
    """Markdown pipe tables are not AsciiDoc: they render as running text. An xref fragment must exist on its page."""
    problems = []
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        in_table = False
        for no, line in enumerate(text.split("\n"), 1):
            if line.startswith("|==="):
                in_table = not in_table
            elif not in_table and re.match(r"^\|[-|]{3,}\|?$", line):
                problems.append(f"{page.name}:{no}: Markdown table (use [%header] and |===)")
        for target, frag in re.findall(r"xref:([\w.-]+\.adoc)#([\w-]+)\[", text):
            other = page.parent / target
            if not other.is_file() or frag not in _heading_ids(other.read_text(encoding="utf-8")):
                problems.append(f"{page.name}: xref:{target}#{frag} has no such anchor")
        for frag in re.findall(r"<<([\w-]+)[,>]", text):
            if frag not in _heading_ids(text):
                problems.append(f"{page.name}: <<{frag}>> has no such anchor")
    assert not problems, "\n".join(problems)


def test_docs_code_blocks_run_end_to_end(tmp_path, elmer):
    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        for page in PAGES:
            ns: dict = {"__name__": "docs_block"}     # nothing pre-imported; one namespace per page
            for block in _python_blocks(page):
                exec(compile(block, f"<docs {page.name}>", "exec"), ns)
    finally:
        os.chdir(old_cwd)
