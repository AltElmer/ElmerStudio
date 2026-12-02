#!/usr/bin/env python3
"""Generate capability documentation from docs/capabilities.yml, and check the ledger against the test suite.

    python tools/capability_ledger.py            # dry run: print the generated pages
    python tools/capability_ledger.py --write    # regenerate docs/modules/ROOT/pages/capabilities.adoc (+ links)
    python tools/capability_ledger.py --check    # exit 1 if the ledger cites tests that do not exist / do not back
                                                 # its status, or if capabilities.adoc is out of date

Outputs:
- docs/modules/ROOT/pages/capabilities.adoc (summary table)
- updates docs/modules/ROOT/pages/comsol-users.adoc (links to capabilities)
- updates docs/modules/ROOT/pages/known-limitations.adoc (link to the per-physics limitations)

The ledger is a public claim.  A backend may be "qualified" only when at least one test it cites exists, is not
marked xfail, and does more than generate an input file (see SMOKE_ONLY).  Summary counts are computed, never typed.
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CAP_FILE = ROOT / "docs" / "capabilities.yml"
DOCS_DIR = ROOT / "docs" / "modules" / "ROOT" / "pages"
TESTS_DIR = ROOT / "tests"

# Tests that only check that an input file can be generated: they never run a solver, so they are no evidence that a
# backend gives correct results.
SMOKE_ONLY = {"test_examples_build_and_generate_sif"}
STATUSES = ("qualified", "partly qualified", "not qualified")


def load_capabilities() -> dict[str, Any]:
    with open(CAP_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------------------------- evidence checking
def _index_tests(tests_dir: Path = TESTS_DIR) -> dict[str, dict[str, bool]]:
    """{file name: {test function name: is_xfail}} for every test module under tests/."""
    index: dict[str, dict[str, bool]] = {}
    for p in sorted(tests_dir.rglob("test_*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        funcs = index.setdefault(p.name, {})
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
                funcs[node.name] = any("xfail" in ast.unparse(d) for d in node.decorator_list)
    return index


def resolve(evidence: str, index: dict[str, dict[str, bool]]) -> tuple[bool, bool, str]:
    """(exists, is_xfail, test function name) for a ledger test id such as ``test_x``, ``file.py`` or
    ``dir/file.py::test_x[param]``."""
    fpart, _, fn = evidence.rpartition("::")
    if not fpart and evidence.endswith(".py"):
        fpart, fn = evidence, ""
    fname = fpart.replace("\\", "/").rsplit("/", 1)[-1] if fpart else ""
    fn = fn.split("[", 1)[0]
    if fname and fname not in index:
        return False, False, fn
    if not fn:
        return True, False, fn
    for f in ([fname] if fname else list(index)):
        if fn in index[f]:
            return True, index[f][fn], fn
    return False, False, fn


def validate(cap: dict[str, Any], tests_dir: Path = TESTS_DIR) -> list[str]:
    """Problems that make the ledger claim more than the tests back."""
    index = _index_tests(tests_dir)
    problems: list[str] = []
    for phys in cap.get("capabilities", []):
        for b in phys.get("backends", []):
            where = f"{phys['id']}: {b['name']}"
            if b["status"] not in STATUSES:
                problems.append(f"{where}: unknown status {b['status']!r}")
            backing = 0
            for ev in b.get("evidence", []):
                exists, xfail, fn = resolve(ev, index)
                if not exists:
                    problems.append(f"{where}: evidence {ev!r} does not exist in tests/")
                elif xfail:
                    problems.append(f"{where}: evidence {ev!r} is marked xfail")
                elif fn not in SMOKE_ONLY:
                    backing += 1
            if b["status"] == "qualified" and not backing:
                problems.append(f"{where}: status 'qualified' but no existing, non-xfail test beyond input-file "
                                f"generation backs it")
    for row in cap.get("qualification_ladder", []):
        for ev in row.get("tests", []):
            exists, xfail, _fn = resolve(ev, index)
            if not exists:
                problems.append(f"qualification_ladder {row['row']}: test {ev!r} does not exist in tests/")
            elif xfail:
                problems.append(f"qualification_ladder {row['row']}: test {ev!r} is marked xfail (not evidence)")
    return problems


def counts(cap: dict[str, Any]) -> dict[str, int]:
    out = {"total_physics": len(cap.get("capabilities", []))}
    for s in STATUSES:
        out[s] = sum(1 for p in cap.get("capabilities", []) for b in p.get("backends", []) if b["status"] == s)
    return out


# ---------------------------------------------------------------------------------------------------- generation
def _formulation(form: Any) -> str:
    """One formulation entry: a name, or {name: {equation, material, ...}}."""
    if not isinstance(form, dict):
        return str(form)
    parts = []
    for name, spec in form.items():
        if not isinstance(spec, dict):
            parts.append(f"`{name}`: {spec}")
            continue
        text = f"`{name}`"
        if spec.get("equation"):
            text += f": `{spec['equation']}`"
        extra = [f"{k} {', '.join(v) if isinstance(v, list) else v}" for k, v in spec.items() if k != "equation"]
        if extra:
            text += f" ({'; '.join(extra)})"
        parts.append(text)
    return "; ".join(parts)


def generate_capabilities_adoc(cap: dict[str, Any]) -> str:
    """Generate the capabilities.adoc page."""
    summ = cap.get("summary", {})
    n = counts(cap)
    lines = [
        "= Physics capabilities",
        ":description: Versioned capability ledger for Elmer Studio physics interfaces, formulations, studies, and backends.",
        "",
        "This page is generated from `docs/capabilities.yml` by `tools/capability_ledger.py`.",
        "Do not edit directly; update the YAML source and regenerate.",
        "Every test named as evidence is checked to exist (`tools/capability_ledger.py --check`).",
        "A backend is listed as qualified only when a solved test backs it; generating an input file does not count.",
        "",
        f"Last updated: {summ.get('last_updated', 'unknown')}",
        f"Generated by: {summ.get('generated_by', 'unknown')}",
        "",
        "== Summary",
        "",
        f"* Total physics interfaces: {n['total_physics']}",
        f"* Qualified backends: {n['qualified']}",
        f"* Partly qualified backends: {n['partly qualified']}",
        f"* Not qualified backends: {n['not qualified']}",
        "",
        "=== Supported backends",
        "",
    ]
    for b in summ.get('backends', []):
        lines.append(f"* {b}")

    lines += ["", "== Physics interfaces", ""]

    for phys in cap.get('capabilities', []):
        lines += [
            f"=== {phys['name']} (`physics.{phys['id']}`)",
            "",
            f"* Category: {phys['category']}{' / ' + phys.get('subcategory', '') if phys.get('subcategory') else ''}",
            f"* Dimensions: {', '.join(phys['dimensions'])}",
            f"* Studies: {', '.join(phys['studies'])}",
            f"* Material laws: {', '.join(phys['material_laws'])}",
            f"* Mesh: {', '.join(phys['mesh'])}",
            "",
            "==== Formulations",
            "",
        ]
        for form in phys['formulations']:
            lines.append(f"* {_formulation(form)}")
        lines += ["", "==== Couplings", ""]
        for c in phys['couplings']:
            lines.append(f"* {c}")
        lines += ["", "==== Backends", ""]
        for b in phys['backends']:
            status_badge = {
                'qualified': '[Qualified]',
                'partly qualified': '[Partly qualified]',
                'not qualified': '[Not qualified]',
            }.get(b['status'], b['status'])
            lines.append(f"* **{b['name']}** ({b['version']}) — {status_badge}")
            for lim in b.get('limitations', []):
                lines.append(f"  * {lim}")
            for ev in b.get('evidence', []):
                lines.append(f"  * Evidence: `{ev}`")
        lines += [
            "",
            "==== Features",
            "",
            f"* Domain features: {', '.join(phys['features']['domain'])}",
            f"* Boundary features: {', '.join(phys['features']['boundary'])}",
            "",
            "==== Result variables",
            "",
            f"* {', '.join(phys['result_variables'])}",
            "",
        ]
        if phys.get('notes'):
            lines += ["==== Notes", "", phys['notes'], ""]
        lines.append("---")
        lines.append("")

    ladder = cap.get("qualification_ladder", [])
    if ladder:
        index = _index_tests()
        lines += ["== Qualification ladder", "",
                  "Workflow rows with changed-variant and wrong-control tests. A test marked xfail is expected to "
                  "fail today and is not evidence.", ""]
        for row in ladder:
            lines.append(f"* **{row['name']}**")
            for t in row.get("tests", []):
                note = " (xfail: not evidence)" if resolve(t, index)[1] else ""
                lines.append(f"  * `{t}`{note}")
        lines.append("")

    return "\n".join(lines)


def update_comsol_users_adoc(cap: dict[str, Any]) -> str:
    """Update comsol-users.adoc with links to capabilities page."""
    path = DOCS_DIR / "comsol-users.adoc"
    with open(path, encoding="utf-8") as f:
        content = f.read()

    # Add a reference to the capabilities page at the end
    if "xref:capabilities.adoc" not in content:
        content += "\n\n== Physics capability reference\n\n"
        content += "The full versioned capability ledger is on xref:capabilities.adoc[Physics capabilities].\n"
        content += "Each interface lists its formulations, studies, material laws, mesh support, couplings, backends, and test evidence.\n"

    return content


def update_known_limitations_adoc(cap: dict[str, Any]) -> str:
    """Update known-limitations.adoc with a pointer to the per-physics limitations in the ledger."""
    path = DOCS_DIR / "known-limitations.adoc"
    with open(path, encoding="utf-8") as f:
        content = f.read()

    if "xref:capabilities.adoc" not in content:
        content += "\n\n== Per-physics limitations\n\n"
        content += "See xref:capabilities.adoc[Physics capabilities] for limitations specific to each physics interface and backend.\n"

    return content


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="Write output files (default: dry run to stdout)")
    ap.add_argument("--check", action="store_true",
                    help="Exit 1 if the ledger cites missing/xfail/smoke-only tests for a qualified backend, or if "
                         "capabilities.adoc differs from what the YAML generates")
    args = ap.parse_args()

    cap = load_capabilities()

    if args.check:
        problems = validate(cap)
        out_path = DOCS_DIR / "capabilities.adoc"
        current = out_path.read_text(encoding="utf-8") if out_path.exists() else ""
        if current.replace("\r\n", "\n") != generate_capabilities_adoc(cap).replace("\r\n", "\n"):
            problems.append(f"{out_path} is out of date: run python tools/capability_ledger.py --write")
        for p in problems:
            print("LEDGER:", p, file=sys.stderr)
        print(f"ledger check: {len(problems)} problem(s)")
        return 1 if problems else 0

    if args.write:
        capabilities_adoc = generate_capabilities_adoc(cap)
        out_path = DOCS_DIR / "capabilities.adoc"
        out_path.write_text(capabilities_adoc, encoding="utf-8")
        print(f"Wrote {out_path}")

        updated = update_comsol_users_adoc(cap)
        (DOCS_DIR / "comsol-users.adoc").write_text(updated, encoding="utf-8")
        print(f"Updated {DOCS_DIR / 'comsol-users.adoc'}")

        updated = update_known_limitations_adoc(cap)
        (DOCS_DIR / "known-limitations.adoc").write_text(updated, encoding="utf-8")
        print(f"Updated {DOCS_DIR / 'known-limitations.adoc'}")

        print("Done.")
    else:
        print("=== capabilities.adoc ===")
        print(generate_capabilities_adoc(cap))
        print("\n=== comsol-users.adoc (updated) ===")
        print(update_comsol_users_adoc(cap))
        print("\n=== known-limitations.adoc (updated) ===")
        print(update_known_limitations_adoc(cap))
    return 0


if __name__ == "__main__":
    sys.exit(main())
