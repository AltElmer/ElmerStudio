"""Small, solver-independent regressions for the two ASCII case dialects."""
import pytest

from elmerstudio.core.backends.openfoam import dicts
from elmerstudio.core.backends.openfoam.install import _linux_tree


@pytest.mark.parametrize("entry", [
    "dom1 { type cellZone; cellLabels List<label> 2 (0 2); }",
    "dom1 { cellLabels List<label> 2 (0 2); }",
])
def test_cell_zone_ascii_families(tmp_path, entry):
    path = tmp_path / "cellZones"
    path.write_text(f"FoamFile {{ format ascii; meta {{ names (dom1); }} }}\n1\n(\n{entry}\n)\n")
    assert dicts.read_cell_zones(path)["dom1"].tolist() == [0, 2]


@pytest.mark.parametrize("entry", [
    "dom1 { cellLabels 3 (0 2); }",
    "dom1 { cellLabels 2 (0 -2); }",
    "dom1 { cellLabels 2 (0 2 3); }",
    "dom1 { cellLabels 2 (0 2); } dom1 { cellLabels 0 (); }",
])
def test_malformed_cell_zones_are_rejected(tmp_path, entry):
    path = tmp_path / "cellZones"
    path.write_text(f"1\n(\n{entry}\n)\n")
    with pytest.raises(ValueError, match="cellZones"):
        dicts.read_cell_zones(path)


@pytest.mark.parametrize("version,family", [("13", "Foundation"), ("14", "Foundation"), ("v2606", "OpenCFD")])
def test_version_from_bashrc_in_a_renamed_install(tmp_path, version, family):
    rc = tmp_path / "etc" / "bashrc"
    rc.parent.mkdir()
    rc.write_text(f"export WM_PROJECT_VERSION={version}\n")
    install = _linux_tree(str(tmp_path))
    assert install.version == version
    assert install.dialect.family == family
    assert family in install.describe()


def test_binary_cell_zones_are_refused_with_an_ascii_diagnostic(tmp_path):
    path = tmp_path / "cellZones"
    path.write_bytes(b"FoamFile { format binary; }\n1\n(\x00)")
    with pytest.raises(ValueError, match="use ASCII"):
        dicts.read_cell_zones(path)


def test_foundation_steady_sst_relaxation_preserves_tolerances():
    from elmerstudio.core.backends.openfoam.case import FoamPlan, _solution
    from elmerstudio.core.backends.openfoam.dialect import FOUNDATION, OPENCFD

    plan = FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence="k_omega_sst")
    external = _solution(plan, OPENCFD)
    foundation = _solution(plan, FOUNDATION)
    before, relaxation = foundation.split("relaxationFactors", 1)
    assert before == external.split("relaxationFactors", 1)[0]
    assert "omega          0.7;" in relaxation
