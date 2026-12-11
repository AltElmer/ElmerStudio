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


def _cap(*evidence, status="qualified"):
    return {"capabilities": [{"id": "p", "backends": [{"name": "b", "status": status, "evidence": list(evidence)}]}]}


GOOD = "import pytest\ndef test_solves():\n    assert 1 + 1 == 2\n"


def _problems(tmp_path, source, *evidence, status="qualified", extra=None):
    (tmp_path / "test_x.py").write_text(source, encoding="utf-8")
    for name, text in (extra or {}).items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    return ledger.validate(_cap(*evidence, status=status), tmp_path)


def test_a_citation_naming_a_real_asserting_test_is_accepted(tmp_path):
    assert _problems(tmp_path, GOOD, "test_x.py::test_solves") == []
    assert _problems(tmp_path, GOOD, "sub/dir/test_x.py::test_solves[param]") == []


def test_a_missing_function_or_file_is_rejected(tmp_path):
    assert any("no test function" in p for p in _problems(tmp_path, GOOD, "test_x.py::test_solves", "test_x.py::test_ghost"))
    assert any("does not exist" in p for p in _problems(tmp_path, GOOD, "test_missing_file.py::test_solves"))


def test_a_citation_must_name_file_and_function(tmp_path):
    """A bare file name or a bare function name used to count; so did a function matched in whichever file had it."""
    for bad in ("test_x.py", "test_solves", "test_solves[param]"):
        assert any("file.py::test_function" in p for p in _problems(tmp_path, GOOD, bad)), bad


def test_xfail_is_rejected_on_a_function_a_class_and_the_module(tmp_path):
    src = ("import pytest\n"
           "@pytest.mark.xfail(strict=True)\n"
           "def test_f():\n    assert 1\n"
           "@pytest.mark.xfail\n"
           "class TestC:\n    def test_m(self):\n        assert 1\n")
    assert any("xfail" in p for p in _problems(tmp_path, src, "test_x.py::test_f"))
    assert any("xfail" in p for p in _problems(tmp_path, src, "test_x.py::test_m"))
    module = "import pytest\npytestmark = [pytest.mark.slow, pytest.mark.xfail]\ndef test_f():\n    assert 1\n"
    assert any("xfail" in p for p in _problems(tmp_path, module, "test_x.py::test_f"))
    module = "import pytest\npytestmark = pytest.mark.xfail(reason='x')\ndef test_f():\n    assert 1\n"
    assert any("xfail" in p for p in _problems(tmp_path, module, "test_x.py::test_f"))


def test_an_unconditional_skip_is_rejected_a_conditional_one_is_not(tmp_path):
    src = ("import pytest, sys\n"
           "@pytest.mark.skip(reason='later')\n"
           "def test_a():\n    assert 1\n"
           "@pytest.mark.skipif(True, reason='never')\n"
           "def test_b():\n    assert 1\n"
           "def test_c():\n    pytest.skip('not today')\n    assert 1\n"
           "@pytest.mark.skipif(sys.platform == 'nope', reason='platform')\n"
           "def test_d():\n    assert 1\n")
    for name in ("test_a", "test_b", "test_c"):
        assert any("skip" in p for p in _problems(tmp_path, src, f"test_x.py::{name}")), name
    assert _problems(tmp_path, src, "test_x.py::test_d") == []
    module = "import pytest\npytestmark = pytest.mark.skip\ndef test_f():\n    assert 1\n"
    assert any("skip" in p for p in _problems(tmp_path, module, "test_x.py::test_f"))


def test_a_test_that_asserts_nothing_is_rejected(tmp_path):
    """`def test_solves(): pass` used to count as backing."""
    src = "def test_solves():\n    pass\ndef test_runs():\n    x = 1\n    print(x)\n"
    for name in ("test_solves", "test_runs"):
        assert any("no assertion" in p for p in _problems(tmp_path, src, f"test_x.py::{name}")), name


def test_raises_approx_and_assert_helpers_count_as_assertions(tmp_path):
    src = ("import pytest\n"
           "def test_a():\n    with pytest.raises(ValueError):\n        int('x')\n"
           "def test_b():\n    np.testing.assert_allclose([1], [1])\n"
           "def test_c():\n    assert 1.0 == pytest.approx(1.0)\n")
    for name in ("test_a", "test_b", "test_c"):
        assert _problems(tmp_path, src, f"test_x.py::{name}") == [], name


def test_input_file_generation_alone_does_not_make_a_backend_qualified(tmp_path):
    src = "def test_examples_build_and_generate_sif():\n    assert 1\n"
    assert any("backs it" in p for p in _problems(tmp_path, src, "test_x.py::test_examples_build_and_generate_sif[heat_sink]"))
    assert any("backs it" in p for p in _problems(tmp_path, src))
    assert _problems(tmp_path, src, "test_x.py::test_examples_build_and_generate_sif", status="partly qualified") == []


def test_the_qualification_ladder_is_held_to_the_same_rules(tmp_path):
    (tmp_path / "test_x.py").write_text("def test_solves():\n    pass\n", encoding="utf-8")
    cap = {"capabilities": [], "qualification_ladder": [{"row": "r", "name": "n", "tests": ["test_x.py::test_solves", "test_x.py"]}]}
    problems = ledger.validate(cap, tmp_path)
    assert any("no assertion" in p for p in problems) and any("file.py::test_function" in p for p in problems)


def test_summary_counts_are_computed_from_the_backends():
    cap = {"capabilities": [{"id": "a", "backends": [{"status": "qualified"}, {"status": "partly qualified"}]},
                            {"id": "b", "backends": [{"status": "qualified"}, {"status": "not qualified"}]}]}
    assert ledger.counts(cap) == {"total_physics": 2, "qualified": 2, "partly qualified": 1, "not qualified": 1}


def test_yaml_is_a_declared_requirement():
    """tools/capability_ledger.py imports yaml; CI installs requirements.txt + pytest only, so an undeclared PyYAML
    made this module fail at collection and aborted the whole run (observed on a clean Linux venv)."""
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "pyyaml" in reqs