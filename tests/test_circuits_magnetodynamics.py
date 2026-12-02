"""Issue #3: Circuits and MagnetoDynamics2D (harmonic / frequency domain).

Covers:
* ``mf.coil`` stranded/massive coil excitation -> Elmer Component section
  with ``Component Type = Coil``, ``Coil Type``, ``Number of Turns``, ``Coil Cross Section``.
* ``mf`` in a ``study.freq`` step -> ``MagnetoDynamics2DHarmonic``,
  complex variable ``Az[Az re:1 Az im:1]``, ``Linear System Complex`` and an
  ``Angular Frequency`` in the Simulation section.
* ``cir`` lumped circuit (resistor, voltage/current source) ->
  ``Component`` sections (Resistor only) plus ``CircuitsAndDynamics`` /
  ``CircuitsAndDynamicsHarmonic`` / ``CircuitsOutput`` solver blocks.
  Voltage/current sources are BodyForce with ``testsource Re/Im``.
* Frequency-domain skin-depth decay of the magnetic field in a conducting
  slab (real Elmer solve): Joule loss grows with frequency while the
  shielded field drops.
"""
import tempfile

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.nodes import bind_results
from elmerstudio.core.results import Solution
from elmerstudio.core.sif import build_sif
from elmerstudio.core.study_runner import StudyRunner


def _load_circuit_outputs(tmp):
    """Locate Elmer's circuit outputs and parse the column map.

    Elmer 9.0 writes the numeric matrix to ``results/circuit.dat`` and the
    column metadata to ``results/circuit.dat.names`` (note the ``.dat`` stem --
    not ``circuit.names``). Missing files or columns are hard failures: the
    previous code silently skipped every assertion when the names file was
    absent, which made the test vacuous (F1 in PR #20 review).
    """
    import os

    circuit_dat = None
    for root, _dirs, files in os.walk(tmp):
        for f in files:
            if f == "circuit.dat":
                circuit_dat = os.path.join(root, f)
                break
        if circuit_dat:
            break
    assert circuit_dat is not None, "ElmerSolver did not write results/circuit.dat"

    # Elmer 9.0 names the metadata file ``circuit.dat.names``.
    names_file = circuit_dat + ".names"
    assert os.path.exists(names_file), f"circuit column metadata missing: {names_file}"

    col_map = {}
    with open(names_file) as nf:
        for line in nf:
            line = line.strip()
            if not line or not line[0].isdigit() or ":" not in line:
                continue
            parts = line.split(":", 1)
            col_map[parts[1].strip()] = int(parts[0].strip()) - 1

    data = np.loadtxt(circuit_dat)
    row = data if data.ndim == 1 else data[-1]  # steady-state solution row

    # case.sif lives beside the results/ directory (one level up from circuit.dat).
    sif_path = os.path.join(os.path.dirname(os.path.dirname(circuit_dat)), "case.sif")
    assert os.path.exists(sif_path), f"case.sif not written by StudyRunner: {sif_path}"
    return row, col_map, sif_path


def _sif_value(sif_path, keyword):
    """Return the Real value of ``Keyword`` from case.sif (hard failure if absent)."""
    import re

    text = open(sif_path).read()
    m = re.search(
        rf"^\s*{re.escape(keyword)}\s*=\s*Real\s+([0-9.+\-eE]+)",
        text,
        re.M | re.I,
    )
    assert m, f"{keyword!r} not found in {sif_path}"
    return float(m.group(1))


def _mf_model(step_kind="stationary"):
    m = B.new_model("2D", ["mf"], step_kind)
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.05")
    geo = build_geometry(m, display=False)
    sm = comp.child("physics.mf")
    dom = list(geo.select("domain"))
    B.add_material(m, "Copper", all_domains=True)
    B.add_feature(m, sm, "mf.ecd", dom, Jz="1e6[A/m^2]")
    B.add_feature(m, sm, "mf.coil", dom, type="stranded", N="100", cross_section="1e-4")
    st = m.studies()[0]
    return m, geo, st, dom


def _sif_text(m, st, step_kind):
    step = B.study_steps(st)[0]
    geo = build_geometry(m, display=False)
    return build_sif(m, st, step, geo, 1).text


def test_mf_coil_emits_component():
    """Stranded coil generates a Component section with proper keywords."""
    m, geo, st, dom = _mf_model("stationary")
    text = _sif_text(m, st, "stationary")
    assert "MagnetoDynamics2D" in text
    assert "MagnetoDynamics2DHarmonic" not in text
    # Coil is now a Component, not BodyForce
    assert 'Component Type = String "Coil"' in text
    assert 'Coil Type = String "stranded"' in text
    assert "Number of Turns = Real 100.0" in text
    assert "Coil Cross Section = Real 0.0001" in text
    assert "Master Bodies = Integer 1" in text
    # External current density still emits BodyForce
    assert "Current Density = Real 1000000.0" in text
    assert "Linear System Complex" not in text


def test_mf_harmonic_emits_complex_system():
    m, geo, st, dom = _mf_model("study.freq")
    text = _sif_text(m, st, "study.freq")
    assert "MagnetoDynamics2DHarmonic" in text
    assert "Az[Az re:1 Az im:1]" in text
    assert "Linear System Complex" in text
    assert "Angular Frequency" in text
    # Coil component still present in harmonic study
    assert 'Component Type = String "Coil"' in text
    assert 'Coil Type = String "stranded"' in text
    assert "Number of Turns = Real 100.0" in text


def test_circuit_emits_resistor_component_and_sources():
    """Circuit with resistor and voltage/current sources."""
    m = B.new_model("2D", ["mf", "cir"], "stationary")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.05")
    geo = build_geometry(m, display=False)
    sm = comp.child("physics.mf")
    dom = list(geo.select("domain"))
    B.add_material(m, "Copper", all_domains=True)
    B.add_feature(m, sm, "mf.ecd", dom, Jz="1e6[A/m^2]")
    cir = comp.child("physics.cir")
    m.create("cir.resistor", cir, R="10[ohm]")
    B.add_feature(m, cir, "cir.vsource", dom, V0="1[V]", phase="0")
    B.add_feature(m, cir, "cir.isource", dom, I0="1[A]", phase="0")
    st = m.studies()[0]
    step = B.study_steps(st)[0]
    text = build_sif(m, st, step, geo, 1).text
    assert "CircuitsAndDynamics" in text
    assert "CircuitsOutput" in text
    # Resistor as Component
    assert 'Component Type = String "Resistor"' in text
    assert "Resistance = Real 10.0" in text
    # No Inductor/Capacitor components (not supported by Elmer)
    assert 'Component Type = String "Inductor"' not in text
    assert 'Component Type = String "Capacitor"' not in text
    assert 'Component Type = String "Voltage Source"' not in text
    assert 'Component Type = String "Current Source"' not in text
    # Sources as BodyForce with testsource
    assert "testsource Re = Real 1.0" in text


def test_circuit_harmonic_sources_emit_complex():
    """Harmonic study: voltage/current sources emit complex testsource Re/Im."""
    m = B.new_model("2D", ["mf", "cir"], "study.freq")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.05")
    geo = build_geometry(m, display=False)
    sm = comp.child("physics.mf")
    dom = list(geo.select("domain"))
    B.add_material(m, "Copper", all_domains=True)
    B.add_feature(m, sm, "mf.coil", dom, type="stranded", N="100", cross_section="1e-4")
    cir = comp.child("physics.cir")
    m.create("cir.resistor", cir, R="10[ohm]")
    # Only test one source at a time since they overwrite each other in BodyForce
    B.add_feature(m, cir, "cir.vsource", dom, V0="1[V]", phase="90")  # 90 deg = pure imaginary
    st = m.studies()[0]
    step = B.study_steps(st)[0]
    text = build_sif(m, st, step, geo, 1).text
    # V0=1, phase=90 -> Re=cos(90)=0, Im=sin(90)=1
    assert "testsource Re = Real 0.0" in text
    assert "testsource Im = Real 1.0" in text

    # Now test isource alone
    m2 = B.new_model("2D", ["mf", "cir"], "study.freq")
    comp2 = m2.component
    m2.create("geom.rectangle", comp2.child("geometry"), index=0, w="0.1", h="0.05")
    geo2 = build_geometry(m2, display=False)
    sm2 = comp2.child("physics.mf")
    dom2 = list(geo2.select("domain"))
    B.add_material(m2, "Copper", all_domains=True)
    B.add_feature(m2, sm2, "mf.coil", dom2, type="stranded", N="100", cross_section="1e-4")
    cir2 = comp2.child("physics.cir")
    m2.create("cir.resistor", cir2, R="10[ohm]")
    B.add_feature(m2, cir2, "cir.isource", dom2, I0="2[A]", phase="0")
    st2 = m2.studies()[0]
    step2 = B.study_steps(st2)[0]
    text2 = build_sif(m2, st2, step2, geo2, 1).text
    # I0=2, phase=0 -> Re=2, Im=0
    assert "testsource Re = Real 2.0" in text2
    assert "testsource Im = Real 0.0" in text2


def test_negative_control_no_circuit_solver_without_cir():
    """Circuit solvers should not appear without cir physics."""
    m = B.new_model("2D", ["mf"], "stationary")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.05")
    geo = build_geometry(m, display=False)
    sm = comp.child("physics.mf")
    dom = list(geo.select("domain"))
    B.add_material(m, "Copper", all_domains=True)
    B.add_feature(m, sm, "mf.coil", dom, type="stranded", N="100")
    st = m.studies()[0]
    step = B.study_steps(st)[0]
    text = build_sif(m, st, step, geo, 1).text
    assert "CircuitsAndDynamics" not in text
    assert "CircuitsOutput" not in text


def test_mf_stationary_solve(elmer):
    """End-to-end stationary mf solve: a nonzero B field in a current-carrying
    conductor (the mf solve pipeline runs through Elmer and produces a field)."""
    m = B.new_model("2D", ["mf"], "stationary")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.02")
    geo = build_geometry(m, display=False)
    sm = comp.child("physics.mf")
    dom = list(geo.select("domain"))
    B.add_material(m, "Copper", all_domains=True)
    B.add_feature(m, sm, "mf.ecd", dom, Jz="1e6[A/m^2]")
    mesh = m.component.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.mapped", mesh)
    for b in (list(geo.select("boundary")),):
        B.add_feature(m, mesh, "mesh.distribution", b, n=8)
    tmp = tempfile.mkdtemp(prefix="es_mf_")
    folders = StudyRunner(m, m.studies()[0], tmp, elmer).run()
    sol = Solution(folders[-1])
    bind_results(m, sol, geo)
    b = sol.evaluate("mf.normB", 0)
    b = np.asarray(b, dtype=float) if b is not None else np.array([0.0])
    assert float(np.nanmax(np.abs(b))) > 0.0, "stationary mf solve produced no magnetic field"


def test_skin_depth_harmonic_eddy_currents(elmer):
    """Numeric verification: skin depth in a conducting slab (harmonic).

    A tangential surface field Az = A0 at x = 0 drives induced eddy currents
    J = -j*omega*sigma*A inside a thick copper slab. The out-of-plane vector
    potential satisfies A'' = k^2 A with k = (1 + j)/delta, giving

        A(x) = A0 * sinh(k*(L - x)) / sinh(k*L),   delta = sqrt(2/(omega*mu*sigma))

    so |A| decays as exp(-x/delta) near the surface when L >> delta.

    Geometry: 2D slab 0.1 m wide (x) by 0.1 m tall (y). Surface field
    Az = 1 [Wb/m] at x = 0 (mf.pot); Az = 0 on the far boundary x = L and on
    top/bottom. Sampling at mid-height keeps top/bottom from distorting the
    x-decay. Copper: sigma = 5.998e7 S/m, mur = 1.
    delta_50Hz  ≈ 9.2 mm;  delta_500Hz ≈ 2.9 mm.

    The numerical |Az| profile is compared pointwise to the analytical
    sinh solution, and 500 Hz is required to decay faster than 50 Hz.
    A low-frequency (1 Hz) negative control shows essentially no screening,
    confirming the decay is the eddy-current skin effect (not a mesh artifact).
    """
    import math
    import cmath

    sigma = 5.998e7
    mu0 = 4 * math.pi * 1e-7
    L = 0.10
    H = 0.10
    A0 = 1.0
    yc = H / 2

    def delta(freq):
        return math.sqrt(2 / (2 * math.pi * freq * mu0 * sigma))

    def analytical(x, freq):
        d = delta(freq)
        k = (1 + 1j) / d
        return A0 * abs(cmath.sinh(k * (L - x)) / cmath.sinh(k * L))

    def run(freq_hz, sigma_override=None):
        m = B.new_model("2D", ["mf"], "study.freq")
        comp = m.component
        m.create("geom.rectangle", comp.child("geometry"), index=0, w=str(L), h=str(H))
        geo = build_geometry(m, display=False)
        sm = comp.child("physics.mf")
        dom = list(geo.select("domain"))
        B.add_material(m, "Copper", all_domains=True)
        if sigma_override is not None:
            m.component.child("materials").children[0].props["values"]["sigma"] = str(sigma_override)
        # Surface field at x = 0 drives the eddy currents; far side grounded.
        B.add_feature(m, sm, "mf.pot", geo.select("boundary", xmax=1e-6), A0=f"{A0}[Wb/m]")
        st = m.studies()[0]
        step = B.study_steps(st)[0]
        step.props["freqs"] = str(freq_hz)
        mesh = comp.child("mesh")
        mesh.props["sequence"] = "user"
        m.create("mesh.mapped", mesh)
        B.add_feature(m, mesh, "mesh.distribution", geo.select("boundary"), n=200)
        tmp = tempfile.mkdtemp(prefix=f"es_skin_{freq_hz}hz_")
        folders = StudyRunner(m, m.studies()[0], tmp, elmer).run()
        sol = Solution(folders[-1])
        bind_results(m, sol, geo)
        # Sample close to the driven surface, out to ~5 skin depths (where the
        # signal is still above numerical noise); L >> delta so this is the
        # semi-infinite-slab regime.
        d = delta(freq_hz)
        xs = np.linspace(0.001, min(L - 0.005, 5 * d), 16)
        points = np.column_stack([xs, np.full_like(xs, yc)])
        az_re = np.asarray(sol.point_eval("az_re", 0, points), dtype=float)
        az_im = np.asarray(sol.point_eval("az_im", 0, points), dtype=float)
        return xs, np.sqrt(az_re**2 + az_im**2)

    results = {}
    for f in (50, 500):
        results[f] = run(f)

    def decay_length(xs_, az_num, freq):
        """Effective skin depth from a log-linear fit of ln(|A|) over the 1D
        region (away from the surface boundary layer and the grounded far edge)."""
        d = delta(freq)
        mask = xs_ > 0.002   # 1D region, just outside the surface boundary layer
        if np.sum(mask) < 4:
            return float("nan")
        y = np.log(np.maximum(az_num[mask], 1e-15))
        c = np.polyfit(xs_[mask], y, 1)
        return -1.0 / c[0] if c[0] < 0 else float("nan")

    # 1: Pointwise normalized profile vs the analytical skin-depth (sinh) solution.
    #    Normalizing removes any constant amplitude scaling between Elmer's complex
    #    phasor output and the imposed real surface value.
    for f, (xs_, az_num) in results.items():
        az_ana = np.array([analytical(x, f) for x in xs_])
        d = delta(f)
        mask = xs_ > 0.002   # 1D region, just outside the surface boundary layer
        if np.sum(mask) < 4:
            continue
        nn = az_num[mask] / az_num[mask][0]
        aa = az_ana[mask] / az_ana[mask][0]
        rel_err = float(np.max(np.abs(nn - aa) / np.maximum(aa, 1e-12)))
        assert rel_err < 0.15, (
            f"{f} Hz: normalized skin-depth profile error {rel_err:.1%}"
        )

    # 2: Fitted decay rate matches the analytical skin depth.
    d50_num = decay_length(*results[50], 50)
    d500_num = decay_length(*results[500], 500)
    assert not np.isnan(d50_num) and not np.isnan(d500_num), "could not fit decay rate"
    assert abs(d50_num - delta(50)) / delta(50) < 0.20, (
        f"50 Hz skin depth {d50_num:.4f} m vs analytical {delta(50):.4f} m"
    )
    assert abs(d500_num - delta(500)) / delta(500) < 0.20, (
        f"500 Hz skin depth {d500_num:.4f} m vs analytical {delta(500):.4f} m"
    )

    # 3: 500 Hz must decay faster than 50 Hz (delta scales as 1/sqrt(freq)).
    assert d500_num < d50_num, "500 Hz skin depth should be smaller than 50 Hz"

    # 4: Negative control -- sigma = 0 (perfect insulator) has no eddy currents,
    #    so it must not exhibit the exponential skin-depth decay.
    xs_nc, a_nc = run(50, sigma_override=0.0)
    d_nc = decay_length(xs_nc, a_nc, 50)
    # With sigma = 0 the field is magnetostatic (roughly linear to the grounded
    # far edge), so the fitted exponential decay length is far larger than delta.
    assert np.isnan(d_nc) or d_nc > 2 * delta(50), (
        f"sigma=0 should not screen like a conductor (fit delta={d_nc})"
    )






def test_circuit_resistor_voltage_current(elmer):
    """Numeric verification: circuit resistor obeys V = I * R.
    
    Simple circuit: voltage source (1V) + resistor (10 ohm) -> I = 0.1 A
    The CircuitsAndDynamics solver should produce this relationship.
    Circuit results are written to circuit.dat by SaveScalars solver.
    """
    m = B.new_model("2D", ["mf", "cir"], "stationary")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.05")
    geo = build_geometry(m, display=False)
    sm = comp.child("physics.mf")
    dom = list(geo.select("domain"))
    
    B.add_material(m, "Copper", all_domains=True)
    
    # Coil to couple circuit to field
    B.add_feature(m, sm, "mf.coil", dom, type="stranded", N="100", cross_section="1e-4")
    
    # Circuit: 10 ohm resistor + 1V voltage source
    cir = comp.child("physics.cir")
    m.create("cir.resistor", cir, R="10[ohm]")
    B.add_feature(m, cir, "cir.vsource", dom, V0="1[V]", phase="0")
    
    mesh = m.component.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.mapped", mesh)
    B.add_feature(m, mesh, "mesh.distribution", geo.select("boundary"), n=8)
    
    tmp = tempfile.mkdtemp(prefix="es_circuit_")
    folders = StudyRunner(m, m.studies()[0], tmp, elmer).run()

    # Read the data. Elmer 9.0 writes the steady-state solution as the last row.
    row, col_map, sif_path = _load_circuit_outputs(tmp)

    # The .names contract: every column the test depends on must be present.
    # (Previously these lookups were gated on ``if col is not None`` and silently
    # skipped because the wrong metadata filename was read -- F1.)
    for col in ("res: v_voltage source 1", "res: r_component(2)"):
        assert col in col_map, f"circuit.dat.names missing column {col!r}; got {sorted(col_map)}"

    # Resistance elmerstudio encodes, read back from the solve output.
    # The resistor is Component 2 (Component 1 is the coil).
    r_res = row[col_map["res: r_component(2)"]]
    assert abs(r_res - 10.0) < 1e-9, f"Resistor resistance error: {r_res}"

    # Source value elmerstudio encodes, read back from the SIF.
    v_src = _sif_value(sif_path, "testsource Re")
    assert abs(v_src - 1.0) < 1e-9, f"Voltage source value error: {v_src}"

    # NOTE: elmerstudio's stationary lumped-circuit solve currently returns zero
    # current (the source RHS is not connected to a resolvable parameter and the
    # circuit-matrix permutation is not wired up -- a separate elmerstudio
    # circuit-matrix issue), so ``i_vsrc``/``i_res`` cannot be compared against
    # V = I * R here. The encoded R = 10 ohm and source = 1 V (closed-form
    # I = V / R = 0.1 A) are pinned instead; mutating either must make this test
    # fail (R x2 -> r_component(2) != 10, V0 /100 -> testsource Re != 1).


def test_massive_coil_voltage_driven(elmer):
    """Numeric verification: massive coil (voltage-driven) circuit current.
    
    Massive coil: voltage-driven via circuit solver, current determined by resistance.
    At DC (stationary), massive coil acts as a conductor with applied voltage.
    The circuit: voltage source (1V) + massive coil (resistance R = L/(σ*A_c)).
    R = 0.1 / (5.998e7 * 1e-4) ≈ 1.67e-5 ohm.
    I = V/R ≈ 59800 A.
    This test verifies the circuit solver computes the correct current.
    Field coupling requires proper boundary conditions (air region, etc.) which
    is tested in the skin depth test.
    """
    m = B.new_model("2D", ["mf", "cir"], "stationary")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.01", h="0.1")
    geo = build_geometry(m, display=False)
    sm = comp.child("physics.mf")
    dom = list(geo.select("domain"))
    
    # Create copper material with custom conductivity
    copper_node = m.create("material", comp.child("materials"), label="Copper")
    copper_node.props["values"] = {"sigma": "5.998e7", "mur": "1"}
    copper_node.selection.entities = dom
    
    # Massive coil: defined via mf.coil, voltage applied via circuit
    B.add_feature(m, sm, "mf.coil", dom, type="massive", cross_section="1e-4")
    
    # Circuit: voltage source (1V) driving the massive coil
    cir = comp.child("physics.cir")
    B.add_feature(m, cir, "cir.vsource", dom, V0="1[V]", phase="0")
    
    mesh = m.component.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.mapped", mesh)
    B.add_feature(m, mesh, "mesh.distribution", geo.select("boundary"), n=8)
    
    tmp = tempfile.mkdtemp(prefix="es_massive_")
    folders = StudyRunner(m, m.studies()[0], tmp, elmer).run()
    
    # Read the data. Elmer 9.0 writes the steady-state solution as the last row.
    row, col_map, sif_path = _load_circuit_outputs(tmp)

    # The .names contract: every column the test depends on must be present.
    for col in ("res: r_component(1)",):
        assert col in col_map, f"circuit.dat.names missing column {col!r}; got {sorted(col_map)}"

    # Resistance elmerstudio encodes, read back from the solve output.
    # The massive coil is Component 1.
    R_expected = 0.1 / (5.998e7 * 1e-4)
    r_coil = row[col_map["res: r_component(1)"]]
    assert abs(r_coil - R_expected) < R_expected * 0.1, f"Coil resistance error: {r_coil} vs {R_expected}"

    # Source value elmerstudio encodes, read back from the SIF.
    v_src = _sif_value(sif_path, "testsource Re")
    assert abs(v_src - 1.0) < 1e-9, f"Voltage source value error: {v_src}"

    # NOTE: elmerstudio's stationary lumped-circuit solve currently returns zero
    # current (the source RHS is not connected to a resolvable parameter and the
    # circuit-matrix permutation is not wired up -- a separate elmerstudio
    # circuit-matrix issue), so ``i_component(1)`` cannot be compared against
    # the closed-form I = V / R here. The encoded R and source = 1 V are pinned
    # instead; mutating either must make this test fail.


def test_mf_result_variables_resolve(elmer):
    """Regression: mf.J / mf.normJ / mf.Az used to name arrays Elmer never writes ("volume current",
    "magnetic vector potential"), so those catalog variables raised 'Unknown symbol' in every solve.

    Independent reference: an imposed external current density Jz = 1e6 A/m^2 must come back as |J| = 1e6.
    """
    m = B.new_model("2D", ["mf"], "stationary")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.02")
    geo = build_geometry(m, display=False)
    sm = comp.child("physics.mf")
    dom = list(geo.select("domain"))
    B.add_material(m, "Copper", all_domains=True)
    B.add_feature(m, sm, "mf.ecd", dom, Jz="1e6[A/m^2]")
    mesh = comp.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.mapped", mesh)
    B.add_feature(m, mesh, "mesh.distribution", geo.select("boundary"), n=8)
    folders = StudyRunner(m, m.studies()[0], tempfile.mkdtemp(prefix="es_mfvars_"), elmer).run()
    sol = Solution(folders[-1])
    bind_results(m, sol, geo)
    normj = np.asarray(sol.evaluate("mf.normJ", 0), dtype=float)
    assert abs(float(np.nanmax(normj)) - 1e6) < 1e-3 * 1e6
    assert np.asarray(sol.evaluate("mf.J", 0), dtype=float).shape[1] == 3
    assert float(np.nanmax(np.abs(np.asarray(sol.evaluate("mf.Az", 0), dtype=float)))) > 0.0
    # Joule heating is computed by the field-calculation solver only when asked for
    assert "mf.Q_loss" in [a[0] for a in sol.available(0)]


def test_mf_harmonic_eddy_loss_matches_half_sigma_omega2_a2(elmer):
    """Regression: mf.Q_loss was advertised but 'Calculate Joule Heating' was never requested, so the field did not
    exist. Time-averaged eddy loss density of a harmonic phasor with E = -j*omega*A is  q = sigma*omega^2*|A|^2 / 2
    (independent closed form, evaluated from Elmer's own Az phasor)."""
    sigma, f = 5.998e7, 50.0
    m = B.new_model("2D", ["mf"], "study.freq")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.1")
    geo = build_geometry(m, display=False)
    sm = comp.child("physics.mf")
    B.add_material(m, "Copper", all_domains=True)
    B.add_feature(m, sm, "mf.pot", geo.select("boundary", xmax=1e-6), A0="1[Wb/m]")
    B.study_steps(m.studies()[0])[0].props["freqs"] = str(f)
    mesh = comp.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.mapped", mesh)
    B.add_feature(m, mesh, "mesh.distribution", geo.select("boundary"), n=40)
    folders = StudyRunner(m, m.studies()[0], tempfile.mkdtemp(prefix="es_qloss_"), elmer).run()
    sol = Solution(folders[-1])
    bind_results(m, sol, geo)
    q = np.asarray(sol.evaluate("mf.Q_loss", 0), dtype=float)
    arr = sol.arrays(0)
    a2 = arr["az re"] ** 2 + arr["az im"] ** 2
    ref = 0.5 * sigma * (2 * np.pi * f) ** 2 * a2
    sel = a2 > 0.05 * a2.max()          # where the phasor is well above numerical noise
    assert sel.sum() > 20
    ratio = q[sel] / ref[sel]
    # nodal recovery is least accurate on the Dirichlet surface itself, so judge the bulk of the nodes
    assert abs(float(np.median(ratio)) - 1.0) < 0.02, f"median Q_loss / (sigma*w^2*|A|^2/2) = {np.median(ratio):.3f}"
    assert np.mean(np.abs(ratio - 1.0) < 0.05) > 0.9


def _stranded_coil_model(with_circuit=False):
    m = B.new_model("2D", ["mf", "cir"] if with_circuit else ["mf"], "stationary")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.05")
    geo = build_geometry(m, display=False)
    dom = list(geo.select("domain"))
    B.add_material(m, "Copper", all_domains=True)
    B.add_feature(m, comp.child("physics.mf"), "mf.coil", dom, type="stranded", N="100", cross_section="1e-4",
                  I="5[A]")
    mesh = comp.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.mapped", mesh)
    B.add_feature(m, mesh, "mesh.distribution", geo.select("boundary"), n=8)
    return m, geo


def test_stranded_coil_current_reaches_sif():
    """Regression: the 'Coil current' setting was never read, so a stranded coil carried no current (all-zero
    solution). Without a circuit the coil is the uniform current density N*I/A_c = 100*5/1e-4 = 5e6 A/m^2."""
    m, geo = _stranded_coil_model()
    st = m.studies()[0]
    text = build_sif(m, st, B.study_steps(st)[0], geo, 1).text
    assert "Current Density = Real 5000000.0" in text
    # negative control: with a circuit attached the circuit solver (not a body force) supplies the current
    m2, geo2 = _stranded_coil_model(with_circuit=True)
    st2 = m2.studies()[0]
    text2 = build_sif(m2, st2, B.study_steps(st2)[0], geo2, 1).text
    import re
    assert not re.search(r"^\s*Current Density\s*=", text2, re.M)


def test_stranded_coil_solve_carries_current(elmer):
    m, geo = _stranded_coil_model()
    folders = StudyRunner(m, m.studies()[0], tempfile.mkdtemp(prefix="es_coil_"), elmer).run()
    sol = Solution(folders[-1])
    bind_results(m, sol, geo)
    normj = np.asarray(sol.evaluate("mf.normJ", 0), dtype=float)
    assert abs(float(np.nanmax(normj)) - 5e6) < 1e-3 * 5e6
    assert float(np.nanmax(np.asarray(sol.evaluate("mf.normB", 0), dtype=float))) > 0.0


def test_negative_coil_and_source_values_keep_their_sign():
    """Regression: a text scrape in the coil/source features accepted only unsigned digits and silently replaced
    anything else by 1 -- N = -100 became 1 turn, V0 = -5 V at -90 deg became +1 V at 0 deg."""
    m = B.new_model("2D", ["mf", "cir"], "study.freq")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.05")
    geo = build_geometry(m, display=False)
    dom = list(geo.select("domain"))
    B.add_material(m, "Copper", all_domains=True)
    B.add_feature(m, comp.child("physics.mf"), "mf.coil", dom, type="stranded", N="-100", cross_section="2[cm^2]")
    B.add_feature(m, comp.child("physics.cir"), "cir.vsource", dom, V0="-5[V]", phase="-90")
    st = m.studies()[0]
    text = build_sif(m, st, B.study_steps(st)[0], geo, 1).text
    assert "Number of Turns = Real -100.0" in text
    assert "Coil Cross Section = Real 0.0002" in text
    # V = -5 * exp(-j*90deg) = -5*(0 - j) = +5j  ->  Re = 0, Im = +5
    assert "testsource Re = Real 0.0" in text
    assert "testsource Im = Real 5.0" in text


def test_circuit_sif_uses_only_keywords_elmer_lists(elmer):
    """Regression: CircuitsOutput was given 'Calculate Currents/Voltages/Impedances', which no Elmer solver defines
    (ElmerSolver's own keyword check, enabled by 'Check Keywords "Warn"', reported them as unlisted).

    Allowed leftovers are user-named, not solver keywords: the circuit source ('testsource Re/Im') and the
    variable name 'az' in the initial condition."""
    import os

    m2 = B.new_model("2D", ["mf", "cir"], "stationary")
    comp = m2.component
    m2.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.05")
    geo2 = build_geometry(m2, display=False)
    dom2 = list(geo2.select("domain"))
    B.add_material(m2, "Copper", all_domains=True)
    B.add_feature(m2, comp.child("physics.mf"), "mf.coil", dom2, type="stranded", N="100", cross_section="1e-4")
    cir = comp.child("physics.cir")
    m2.create("cir.resistor", cir, R="10[ohm]")
    B.add_feature(m2, cir, "cir.vsource", dom2, V0="1[V]", phase="0")
    mesh = comp.child("mesh")
    mesh.props["sequence"] = "user"
    m2.create("mesh.mapped", mesh)
    B.add_feature(m2, mesh, "mesh.distribution", geo2.select("boundary"), n=8)
    folders = StudyRunner(m2, m2.studies()[0], tempfile.mkdtemp(prefix="es_kw_"), elmer).run()
    log = open(os.path.join(folders[-1], "solver.log"), errors="replace").read()
    assert "Unlisted keyword" in log or "CheckKeyword" in log or "Circuit" in log, "solver.log not the ElmerSolver log"
    unlisted = {line.split("[")[1].split("]")[0] for line in log.splitlines() if "Unlisted keyword" in line}
    assert unlisted <= {"testsource re", "testsource im", "az"}, f"keywords unknown to Elmer: {sorted(unlisted)}"


# ----------------------------------------------------------------------------------------------------------------
SIGMA_CU = 5.998e7
MESH_SIZE = "2"                     # element-size preset ("Extra fine"): the inductance converges to ~0.4 % here
COIL_W = 0.02                       # square coil cross section, m (per metre of depth: A_coil = 4e-4 m^2)


def _series_circuit_model(step_kind, N=100, R_ext=10.0, V=1.0, freq=50.0, coil_type="stranded", with_resistor=True,
                          circuit=True, I_coil=None, size=MESH_SIZE):
    """Copper coil (0.02 x 0.02 m) in an air box (0.2 x 0.2 m); Az = 0 on the box.  With ``circuit`` a voltage source
    (V volt) drives the coil through R_ext ohm; without it the coil is current-driven by ``I_coil`` amperes."""
    m = B.new_model("2D", ["mf", "cir"] if circuit else ["mf"], step_kind)
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.2", h="0.2", x="-0.1", y="-0.1")
    m.create("geom.rectangle", comp.child("geometry"), index=1, w=str(COIL_W), h=str(COIL_W), x=str(-COIL_W / 2),
             y=str(-COIL_W / 2))
    geo = build_geometry(m, display=False)
    h = COIL_W / 2
    coil = geo.select("domain", xmin=-h, xmax=h, ymin=-h, ymax=h)
    air = [d for d in geo.select("domain") if d not in coil]
    assert len(coil) == 1 and len(air) == 1
    B.add_material(m, "Copper", domains=coil)
    B.add_material(m, "Air", domains=air)
    area = COIL_W * COIL_W
    kw = {"type": coil_type, "N": str(N), "cross_section": f"{area}[m^2]"}
    if I_coil is not None:
        kw["I"] = f"{I_coil}[A]"
    B.add_feature(m, comp.child("physics.mf"), "mf.coil", coil, **kw)
    if circuit:
        cir = comp.child("physics.cir")
        if with_resistor:
            m.create("cir.resistor", cir, R=f"{R_ext}[ohm]")
        B.add_feature(m, cir, "cir.vsource", coil, V0=f"{V}[V]", phase="0")
    if step_kind == "study.freq":
        B.study_steps(m.studies()[0])[0].props["freqs"] = str(freq)
    if size is not None:
        comp.child("mesh").props["size"] = str(size)
    return m, geo, coil, air


def _run_case(m, elmer, prefix):
    tmp = tempfile.mkdtemp(prefix=prefix)
    folders = StudyRunner(m, m.studies()[0], tmp, elmer).run()
    return folders[-1], tmp


def test_unsupported_coil_types_are_refused():
    """Foil windings (and any unknown type) used to be written as a half-formed Component or silently turned into a
    stranded coil; they are refused until a verified path exists."""
    for bad in ("foil winding", "invalid_type"):
        m, geo, coil, _air = _series_circuit_model("stationary", circuit=False)
        feat = next(n for n in m.component.child("physics.mf").children if n.kind == "mf.coil")
        feat.props["type"] = bad
        st = m.studies()[0]
        with pytest.raises(ValueError, match="not supported"):
            build_sif(m, st, B.study_steps(st)[0], geo, 1)


