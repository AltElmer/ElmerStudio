"""The capability ledger (docs/capabilities.yml) is a public claim: every test it cites must exist, a "qualified"
backend must be backed by a real solved test, and docs/modules/ROOT/pages/capabilities.adoc must be what the
generator produces from the YAML."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("es_capability_ledger", ROOT / "tools" / "capability_ledger.py")
ledger = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ledger)


def test_every_cited_test_exists_and_qualified_means_a_solved_test():
    assert ledger.validate(ledger.load_capabilities()) == []


def test_capabilities_page_is_what_the_generator_writes():
    cap = ledger.load_capabilities()
    page = (ROOT / "docs" / "modules" / "ROOT" / "pages" / "capabilities.adoc").read_text(encoding="utf-8")
    assert page.replace("\r\n", "\n") == ledger.generate_capabilities_adoc(cap).replace("\r\n", "\n")


def test_validate_rejects_a_missing_test_an_xfail_and_input_file_generation_only(tmp_path):
    (tmp_path / "test_x.py").write_text(
        "import pytest\n"
        "def test_solves(): pass\n"
        "@pytest.mark.xfail(strict=True)\n"
        "def test_broken(): pass\n"
        "def test_examples_build_and_generate_sif(): pass\n", encoding="utf-8")

    def cap(*evidence, status="qualified"):
        return {"capabilities": [{"id": "p", "backends": [{"name": "b", "status": status, "evidence": list(evidence)}]}]}

    assert ledger.validate(cap("test_x.py::test_solves"), tmp_path) == []
    assert any("does not exist" in p for p in ledger.validate(cap("test_x.py::test_solves", "test_ghost"), tmp_path))
    assert any("does not exist" in p for p in ledger.validate(cap("test_missing_file.py::test_solves"), tmp_path))
    assert any("xfail" in p for p in ledger.validate(cap("test_x.py::test_solves", "test_broken"), tmp_path))
    assert any("backs it" in p for p in ledger.validate(cap("test_examples_build_and_generate_sif[heat_sink]"), tmp_path))
    assert any("backs it" in p for p in ledger.validate(cap(), tmp_path))
    assert ledger.validate(cap("test_examples_build_and_generate_sif", status="partly qualified"), tmp_path) == []


def test_summary_counts_are_computed_from_the_backends():
    cap = {"capabilities": [{"id": "a", "backends": [{"status": "qualified"}, {"status": "partly qualified"}]},
                            {"id": "b", "backends": [{"status": "qualified"}, {"status": "not qualified"}]}]}
    assert ledger.counts(cap) == {"total_physics": 2, "qualified": 2, "partly qualified": 1, "not qualified": 1}


def test_yaml_is_a_declared_requirement():
    """tools/capability_ledger.py imports yaml; CI installs requirements.txt + pytest only, so an undeclared PyYAML
    made this module fail at collection and aborted the whole run (observed on a clean Linux venv)."""
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "pyyaml" in reqs