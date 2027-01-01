"""What differs between the OpenFOAM distributions and versions: detection, names, dictionaries."""
import re
import subprocess
from dataclasses import replace

import numpy as np
import pytest

from elmerstudio.core.backends.openfoam import dicts
from elmerstudio.core.backends.openfoam.case import FoamPlan
from elmerstudio.core.backends.openfoam.dialect import DEV, dialect_for, identify
from elmerstudio.core.backends.openfoam.install import FoamInstall, _linux_tree, _newest_first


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


def test_steady_sst_is_relaxed_more_than_k_epsilon_with_the_same_tolerances():
    from elmerstudio.core.backends.openfoam.case import FoamPlan, _solution
    from elmerstudio.core.backends.openfoam.dialect import FOUNDATION, OPENCFD

    plan = FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence="k_omega_sst", dialect=OPENCFD)
    external = _solution(plan)
    foundation = _solution(replace(plan, dialect=FOUNDATION))
    assert foundation == external                       # at 0.9 both flip between two states behind an inlet
    assert "omega          0.7;" in external.split("relaxationFactors", 1)[1]
    k_epsilon = _solution(replace(plan, turbulence="k_epsilon"))
    assert "epsilon          0.9;" in k_epsilon.split("relaxationFactors", 1)[1]


# =========================================================================== versions
@pytest.mark.parametrize("folder,bashrc,api,want", [
    ("/usr/lib/openfoam/openfoam2606", "export WM_PROJECT_VERSION=v2606", "api=2606\npatch=0", ("OpenCFD", "v2606")),
    ("/usr/lib/openfoam/openfoam1912", "", "", ("OpenCFD", "v1912")),
    ("/opt/of-main", "export WM_PROJECT_VERSION=com", "api=2612", ("OpenCFD", "v2612")),
    ("/opt/openfoam9", "export WM_PROJECT=OpenFOAM\nexport WM_PROJECT_VERSION=9", "", ("Foundation", "9")),
    ("/opt/openfoam-dev", "export WM_PROJECT=OpenFOAM\nexport WM_PROJECT_VERSION=dev", "", ("Foundation", "dev")),
    ("/home/me/OpenFOAM/OpenFOAM-4.x", "export WM_PROJECT_VERSION=4.x", "", ("Foundation", "4.x")),
    ("/opt/openfoam10", "", "", ("Foundation", "10")),
    ("/opt/foam/foam-extend-5.0", "export WM_PROJECT=foam\nexport WM_FORK=extend\nexport WM_PROJECT_VERSION=5.0", "",
     ("foam-extend", "5.0")),
    ("/opt/foam/foam-extend-4.1", "", "", ("foam-extend", "4.1")),
])
def test_the_family_and_version_of_an_installation(folder, bashrc, api, want):
    assert identify(folder, bashrc, api) == want


@pytest.mark.parametrize("family,version,number", [("OpenCFD", "v2606", 2606), ("Foundation", "4.x", 4),
                                                   ("Foundation", "dev", DEV), ("foam-extend", "4.1", 4.1)])
def test_the_number_of_a_version(family, version, number):
    assert dialect_for(family, version).version == number


def test_an_unknown_newer_version_is_written_as_the_newest_known_one_and_says_so():
    newest, future = dialect_for("Foundation", "14"), dialect_for("Foundation", "15")
    assert "newer" in future.note() and "OpenFOAM 14" in future.note() and future.refusal() is None
    for P in (heat_plan(), flow_plan(), buoyant_plan()):
        a, b = replace(P, dialect=newest), replace(P, dialect=future)
        assert a.dialect.constant(a) == b.dialect.constant(b) and a.dialect.command(a) == b.dialect.command(b)
    assert "newer" in dialect_for("OpenCFD", "v2706").note() and "newer" in dialect_for("Foundation", "dev").note()


def test_a_version_that_is_too_old_is_refused():
    assert "older" in dialect_for("Foundation", "2.3.1").refusal() and "older" in dialect_for("foam-extend", "3.2").refusal()
    assert dialect_for("Foundation", "4.1").refusal() is None and dialect_for("OpenCFD", "v1912").refusal() is None


def test_the_newest_tested_version_is_chosen_first():
    def inst(v, family):
        return FoamInstall("/x/" + v, "bash", "", "linux", v, family)
    order = [i.version for i in _newest_first([inst("9", "Foundation"), inst("dev", "Foundation"), inst("14", "Foundation"),
                                               inst("v2606", "OpenCFD"), inst("99", "Foundation")])]
    assert order[0] == "v2606" and order.index("14") < order.index("9") and order[-1] == "dev"


# ---------------------------------------------------------------------------- what each version is given
def flow_plan(**kw):
    return FoamPlan("spf", "simpleFoam", False, {}, rho=2.0, mu=4e-3, **kw)


def heat_plan(**kw):
    return FoamPlan("ht", "laplacianFoam", False, {}, rho=2.0, k=3.0, cp=5.0, **kw)


def buoyant_plan(**kw):
    P = flow_plan(beta=3e-3, Tref=300.0, g=(0.0, -9.81, 0.0), heat=heat_plan(**kw))
    return replace(P, app="buoyantBoussinesqSimpleFoam")


FOUNDATION_VERSIONS = {v: dialect_for("Foundation", str(v)) for v in range(4, 15)}


@pytest.mark.parametrize("version,transport,momentum,solver,buoyant,source", [
    (4, "transportProperties", "turbulenceProperties", "simpleFoam", "buoyantBoussinesqSimpleFoam", "system/fvOptions"),
    (7, "transportProperties", "turbulenceProperties", "simpleFoam", "buoyantSimpleFoam", "system/fvOptions"),
    (8, "transportProperties", "momentumTransport", "simpleFoam", "buoyantSimpleFoam", "system/fvOptions"),
    (9, "transportProperties", "momentumTransport", "simpleFoam", "buoyantSimpleFoam", "constant/fvModels"),
    (10, "physicalProperties", "momentumTransport", "simpleFoam", "buoyantFoam", "constant/fvModels"),
    (11, "physicalProperties", "momentumTransport", "foamRun", "foamRun", "constant/fvModels")])
def test_the_names_of_each_foundation_version(version, transport, momentum, solver, buoyant, source):
    D = FOUNDATION_VERSIONS[version]
    flow = flow_plan(dialect=D)
    assert set(D.constant(flow)) == {transport, momentum} and D.command(flow) == solver
    hot = replace(buoyant_plan(sources={1: 100.0}), dialect=D)
    assert D.command(hot) == buoyant
    folder, name, text = D.sources(hot)
    assert f"{folder}/{name}" == source and ("injectionRateSuSp" in text) == (version < 8)


def test_a_heat_source_reaches_a_solver_that_reads_it():
    """The laplacianFoam of Foundation 4 has no source term and does not read fvOptions: it would solve without the source
    and say nothing.  foam-extend has no solver for it at all: Studio compiles one."""
    P = heat_plan(sources={1: 100.0})
    assert FOUNDATION_VERSIONS[4].command(P) == "scalarTransportFoam" and FOUNDATION_VERSIONS[4].command(heat_plan()) == "laplacianFoam"
    assert FOUNDATION_VERSIONS[5].command(P) == "laplacianFoam"
    assert [dialect_for("OpenCFD", v).command(P) for v in ("v1606", "v1612")] == ["scalarTransportFoam", "laplacianFoam"]
    coeffs = [v for v in ("v1606", "v1612", "v1712", "v2606") if "SemiImplicitSourceCoeffs" in dialect_for("OpenCFD", v).sources(P)[2]]
    assert coeffs == ["v1606", "v1612"]             # fvOption.C: subDict before v1712, optionalSubDict after
    extend = dialect_for("foam-extend", "5.0")
    assert extend.own_solver(P) and extend.command(P) == "laplacianFoamWithHeatSource" and extend.sources(P) is None
    assert not extend.own_solver(heat_plan()) and extend.command(heat_plan()) == "laplacianFoam"
    assert not FOUNDATION_VERSIONS[14].own_solver(P)


def test_a_symmetric_grading_is_cut_into_blocks_for_foam_extend(openfoam, tmp_path):
    """blockMesh must make the same points from both forms."""
    from elmerstudio.core.backends.openfoam.blocks import analyse, block_mesh_dict, one_grading_per_block
    from test_nonisothermal_flow import cavity
    m, *_ = cavity(n=10, ratio=4)
    L, points = analyse(m), []
    for name, layout in (("sections", L), ("blocks", one_grading_per_block(L))):
        if name == "sections" and openfoam.dialect.extend:
            continue
        text = block_mesh_dict(layout, {})
        assert text.count("hex (") == (1 if name == "sections" else 4)
        case = tmp_path / name
        for place in ("system", "constant/polyMesh"):
            dicts.write(str(case / place / "blockMeshDict"), text)
        dicts.write(str(case / "system" / "controlDict"), dicts.header("dictionary", "controlDict") + "application blockMesh;\n"
                    "startFrom startTime;\nstartTime 0;\nstopAt endTime;\nendTime 1;\ndeltaT 1;\nwriteControl timeStep;\n"
                    "writeInterval 1;\nwriteFormat ascii;\nwritePrecision 12;\n")
        if openfoam.dialect.extend:
            (case / "system" / "blockMeshDict").unlink()
        r = subprocess.run(openfoam.argv("blockMesh", str(case)), cwd=case, env=openfoam.env(), capture_output=True, text=True,
                           errors="replace", timeout=120)
        assert r.returncode == 0, r.stdout[-1500:]
        p = dicts.read_list(str(case / "constant" / "polyMesh" / "points"), 3)
        points.append(p[np.lexsort(np.round(p, 9).T)])
    x = np.unique(np.round(points[-1][:, 0], 9))
    assert len(x) == 11 and np.allclose(x + x[::-1], 0.1) and x[5] - x[4] == pytest.approx(4 * x[1], rel=1e-6)
    assert all(np.allclose(p, points[0], atol=1e-9) for p in points)


def test_the_boussinesq_scaling_keeps_the_equations():
    """Buoyancy beta g and diffusivity k/(rho cp) are those of the model; the density varies S times less."""
    P = replace(buoyant_plan(sources={1: 100.0}), dialect=FOUNDATION_VERSIONS[14])
    S, M = P.dialect.boussinesq_scale(P)
    files = P.dialect.constant(P)

    def number(key, text):
        return float(re.search(rf"\b{key}\s+([-+.\de]+);", text)[1])
    fluid = files["physicalProperties"]
    g = [float(x) for x in re.search(r"value\s+\((.*)\)", files["g"])[1].split()]
    assert S > 1 and M > 1 and number("beta", fluid) == pytest.approx(3e-3 / S)
    assert g[1] * number("beta", fluid) == pytest.approx(-9.81 * 3e-3)
    conductivity = number("Cv", fluid) * number("mu", fluid) / number("Pr", fluid)
    assert conductivity / (number("rho0", fluid) * number("Cv", fluid)) == pytest.approx(3.0 / (2.0 * 5.0))
    rate = float(re.search(r"explicit\s+([-+.\de]+);", P.dialect.sources(P)[2])[1])
    assert rate / (number("rho0", fluid) * number("Cv", fluid)) == pytest.approx(100.0 / (2.0 * 5.0))


def test_the_solver_that_runs_is_the_version_that_was_detected(openfoam, tmp_path):
    """The banner of the program itself against what Studio read from the installation's files."""
    r = subprocess.run(openfoam.argv("blockMesh", str(tmp_path)), cwd=tmp_path, env=openfoam.env(), capture_output=True,
                       text=True, errors="replace", timeout=120)
    banner = re.search(r"(?m)^Build\s*:\s*(.*)$", r.stdout)
    assert banner, r.stdout[-800:] + r.stderr[-800:]
    print("build:", banner[1])
    assert openfoam.version.lstrip("v") in banner[1] or openfoam.version.lstrip("v") in r.stdout[:1200]
    assert "cannot find file" in r.stdout + r.stderr or "blockMeshDict" in r.stdout + r.stderr    # it ran, in this folder
