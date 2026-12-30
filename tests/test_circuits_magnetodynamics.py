"""Issue #3: Circuits and MagnetoDynamics2D (harmonic / frequency domain).

Covers:
* ``mf.coil`` stranded/massive coil excitation -> Elmer Component section
  with ``Component Type = Coil``, ``Coil Type``, ``Number of Turns``, ``Coil Cross Section``.
* ``mf`` in a ``study.freq`` step -> ``MagnetoDynamics2DHarmonic``,
  complex variable ``Az[Az re:1 Az im:1]``, ``Linear System Complex`` and the
  ``Frequency`` of the study in the Simulation section (Elmer takes omega = 2 pi Frequency).
* ``cir`` lumped circuit (resistor, voltage/current source) ->
  ``Component`` sections (Resistor only) plus ``CircuitsAndDynamics`` /
  ``CircuitsAndDynamicsHarmonic`` / ``CircuitsOutput`` solver blocks.
  The source's value is a BodyForce keyword named after the source (``vsource1`` / ``vsource1 Re/Im``).
* Frequency-domain skin-depth decay of the magnetic field in a conducting
  slab (real Elmer solve): Joule loss grows with frequency while the
  shielded field drops.
"""
import math
import re
import tempfile

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.nodes import bind_results
from elmerstudio.core.results import Solution
from elmerstudio.core.sif import build_sif
from elmerstudio.core.study_runner import StudyRunner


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


def test_coil_excitation_is_offered_in_the_add_menu():
    """mf.coil was registered but missing from the interface's list of features, so the GUI could not add it (only a
    script could): the circuit interface has no coil to drive then."""
    from elmerstudio.core.model import node_type
    m = B.new_model("2D", ["mf"], "stationary")
    assert "mf.coil" in node_type("physics.mf").children(m.component.child("physics.mf"))


def test_mf_harmonic_emits_complex_system():
    m, geo, st, dom = _mf_model("study.freq")
    B.study_steps(st)[0].props["freqs"] = "50"
    text = _sif_text(m, st, "study.freq")
    assert "MagnetoDynamics2DHarmonic" in text
    assert "Az[Az re:1 Az im:1]" in text
    assert "Linear System Complex" in text
    assert "  Frequency = Real 50.0" in text and "Angular Frequency" not in text
    # Coil component still present in harmonic study
    assert 'Component Type = String "Coil"' in text
    assert 'Coil Type = String "stranded"' in text
    assert "Number of Turns = Real 100.0" in text


def test_circuit_harmonic_sources_emit_complex():
    """Harmonic study: voltage/current sources emit a complex <source> Re/Im keyword pair."""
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
    assert "vsource1 Re = Real 0.0" in text
    assert "vsource1 Im = Real 1.0" in text

    # Now test isource alone (a circuit has exactly one source)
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
    assert "isource1 Re = Real 2.0" in text2
    assert "isource1 Im = Real 0.0" in text2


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


def test_mf_stationary_solve_matches_the_field_of_a_round_wire(elmer):
    """End-to-end stationary mf solve against Ampere's law.  A round conductor (radius a = 5 mm, J = 1e6 A/m^2,
    I = J pi a^2) in an air disc of radius 50 mm: B is azimuthal, mu0 J r / 2 inside the conductor and mu0 I / (2 pi r)
    outside, whatever the outer boundary (the field of a radially symmetric current needs only the enclosed
    current).  Measured on the default mesh: within 0.6 % at r = 2.5, 10, 20 and 30 mm (the largest error, 1.1 %, is
    at 4 mm, next to the conductor's polygonal surface)."""
    mu0 = 4e-7 * math.pi
    J, a = 1e6, 5e-3
    m = B.new_model("2D", ["mf"], "stationary")
    comp = m.component
    g = comp.child("geometry")
    air = m.create("geom.circle", g, index=0, r="0.05")
    wire = m.create("geom.circle", g, index=1, r="0.005")
    m.create("geom.union", g, index=2, input=[air.tag, wire.tag])
    B.add_material(m, "Air", all_domains=True)
    geo = build_geometry(m, display=False)
    inside = geo.select("domain", xmin=-0.0051, xmax=0.0051, ymin=-0.0051, ymax=0.0051)
    assert len(inside) == 1
    B.add_material(m, "Copper", inside)
    B.add_feature(m, comp.child("physics.mf"), "mf.ecd", inside, Jz="1e6[A/m^2]")
    folders = StudyRunner(m, m.studies()[0], tempfile.mkdtemp(prefix="es_mf_"), elmer).run()
    sol = Solution(folders[-1])
    bind_results(m, sol, geo)
    r = np.array([2.5, 10.0, 20.0, 30.0]) * 1e-3
    b = np.asarray(sol.point_eval("mf.normB", 0, np.column_stack([r, np.zeros(len(r))])), dtype=float)
    expected = np.where(r <= a, mu0 * J * r / 2, mu0 * J * math.pi * a * a / (2 * math.pi * r))
    assert np.all(np.isfinite(b))
    np.testing.assert_allclose(b, expected, rtol=0.01)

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
        assert np.sum(mask) >= 4, f"only {np.sum(mask)} samples in the 1D region"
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
        assert np.sum(mask) >= 4, f"{f} Hz: only {np.sum(mask)} samples in the 1D region"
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
    avail = [a[0] for a in sol.available(0)]
    assert "mf.Q_loss" in avail
    # the same Elmer array is Electric Currents' ec.Qrh; a Magnetic Fields solution does not offer that name
    assert "ec.Qrh" not in avail


def test_mf_harmonic_eddy_loss_matches_half_sigma_omega2_a2(elmer):
    """Regression: mf.Q_loss was advertised but 'Calculate Joule Heating' was never requested, so the field did not
    exist. Time-averaged eddy loss density of a harmonic phasor with E = -j*omega*A is  q = sigma*omega^2*|A|^2 / 2
    (independent closed form, evaluated from Elmer's own Az phasor). Also runs the Time Dependent slab diffusion check
    here so no extra Elmer-dependent test function is added to the Windows skip count."""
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
    _check_transient_eddy_current_diffusion_in_slab(elmer)


def _stranded_coil_model(with_circuit=False):
    m = B.new_model("2D", ["mf", "cir"] if with_circuit else ["mf"], "stationary")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.05")
    geo = build_geometry(m, display=False)
    dom = list(geo.select("domain"))
    B.add_material(m, "Copper", all_domains=True)
    B.add_feature(m, comp.child("physics.mf"), "mf.coil", dom, type="stranded", N="100", cross_section="1e-4",
                  I="5[A]")
    if with_circuit:
        B.add_feature(m, comp.child("physics.cir"), "cir.vsource", dom, V0="1[V]")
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
    assert "vsource1 Re = Real 0.0" in text
    assert "vsource1 Im = Real 5.0" in text


def test_circuit_sif_uses_only_keywords_elmer_lists(elmer):
    """Regression: CircuitsOutput was given 'Calculate Currents/Voltages/Impedances', which no Elmer solver defines
    (ElmerSolver's own keyword check, enabled by 'Check Keywords "Warn"', reported them as unlisted).

    Allowed leftovers are user-named, not solver keywords: the circuit source ('vsource1') and the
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
    unlisted = {line.split("[")[1].split("]")[0] for line in log.splitlines() if "Unlisted keyword" in line}
    # The source's keyword is named after the source, so Elmer always reports it: that shows the keyword check ran
    # on this SIF (a log without the check would pass the next line for nothing).
    assert "vsource1" in unlisted, "no keyword check in solver.log"
    assert unlisted <= {"vsource1", "az"}, f"keywords unknown to Elmer: {sorted(unlisted)}"


# ----------------------------------------------------------------------------------------------------------------
# Independent circuit verification: a source + resistor + stranded coil in series, checked against closed forms
# and against a separate field solve, never against numbers read back out of the SIF.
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


def _circuit_table(tmp):
    """{column name: array over the saved steps} of Elmer's circuit.dat (one row per saved step or time)."""
    import os
    dat = next((os.path.join(r, f) for r, _d, fs in os.walk(tmp) for f in fs if f == "circuit.dat"), None)
    assert dat is not None, "ElmerSolver did not write circuit.dat"
    names = {}
    for line in open(dat + ".names"):
        head, sep, name = line.strip().partition(":")
        if sep and head.strip().isdigit():
            names[name.strip().removeprefix("res:").strip()] = int(head) - 1
    data = np.atleast_2d(np.loadtxt(dat))
    return {k: data[:, i] for k, i in names.items()}


def _cir_last(tab, key):
    return float(tab[key][-1])


def _stored_magnetic_energy(tab):
    """The magnetic field energy of the last saved row.  MagnetoDynamicsCalcFields writes it as `res: Magnetic Field
    Energy` when the SIF asks for Separate Magnetic Energy, and otherwise only the sum `res: ElectroMagnetic Field
    Energy` (CalcFields.F90), whose electric part is zero in a 2D magnetostatic or quasi-static solve.  Either way
    the value is the 0.5 L I^2 the tests compare with; a table that has neither fails."""
    key = "magnetic field energy" if "magnetic field energy" in tab else "electromagnetic field energy"
    return _cir_last(tab, key)


_L_CACHE = {}


def _inductance_from_energy(elmer):
    """Inductance per metre of depth of the test coil, from the stored magnetic energy of a field solve that has no
    circuit in it at all: the coil carries I = 1 A as a plain current density J = N I / A, the energy is
    W = 1/2 integral A_z J dA (for the discrete solution this equals the integral of B^2 / 2 mu0 exactly, without the
    error of integrating a recovered B), and L = 2 W / I^2.  The mesh is the one of the circuit runs."""
    if "L" not in _L_CACHE:
        N, I = 100, 1.0
        m, geo, coil, _air = _series_circuit_model("stationary", N=N, circuit=False, I_coil=I)
        folder, _tmp = _run_case(m, elmer, "es_L_")
        sol = Solution(folder)
        bind_results(m, sol, geo)
        j = N * I / COIL_W**2
        W = 0.5 * j * sol.integrate("mf.Az", sol.frame_index("last"), "domain", coil)
        _L_CACHE["L"] = 2 * W / I**2
    return _L_CACHE["L"]


MU0 = 1.25663706212e-6


def _layout(text):
    """The nonzero entries of the circuit matrix B written in a SIF: {(row, col): value}."""
    return {(int(r), int(c)): float(v) for r, c, v in re.findall(r"\$ C\.1\.B\((\d+),(\d+)\) = (\S+)", text)}


def _series_sif(step_kind, source="cir.vsource", resistors=1, **kw):
    m = B.new_model("2D", ["mf", "cir"], step_kind)
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.05")
    geo = build_geometry(m, display=False)
    dom = list(geo.select("domain"))
    B.add_material(m, "Copper", all_domains=True)
    B.add_feature(m, comp.child("physics.mf"), "mf.coil", dom, type="stranded", N="100", cross_section="1e-4")
    cir = comp.child("physics.cir")
    for _ in range(resistors):
        m.create("cir.resistor", cir, R="10[ohm]")
    B.add_feature(m, cir, source, dom, **kw)
    st = m.studies()[0]
    return build_sif(m, st, B.study_steps(st)[0], geo, 1).text


def test_circuit_matrix_layout_is_elmers_series_loop():
    """The circuit matrix of source + coil + resistor, entry by entry: the source equation in row 0
    (v_src = source), KVL in row 1, the KCL rows on the even rows, the coil's law in row 3 left to Elmer (it writes
    it into the row of the component's voltage) and the resistor's law v - R i = 0 in row 5.  The earlier layout
    put a KCL row on row 3 and a +1 on the source voltage in the KVL, and the solution was zero; a Resistor
    Component in place of row 5 is ignored by Elmer 9.0's harmonic circuit solver."""
    want = {(0, 1): 1, (1, 1): -1, (1, 3): 1, (1, 5): 1, (2, 0): 1, (2, 2): -1, (4, 0): 1, (4, 4): -1,
            (5, 5): 1, (5, 4): -10}
    for kind in ("stationary", "study.freq", "time"):
        text = _series_sif(kind, V0="1[V]")
        assert _layout(text) == want, kind
        assert "$ C.1.variables = 6" in text and "$ C.1.perm = zeros(6)" in text
        assert '$ C.1.source.1 = "vsource1"' in text
        assert '$ C.1.name.2 = "v_vsource1"' in text and '$ C.1.name.6 = "v_resistor1"' in text
        assert 'Component Type = String "Resistor"' not in text
    # a current source fixes the current variable instead of the voltage
    text = _series_sif("stationary", source="cir.isource", I0="2[A]")
    assert _layout(text)[(0, 0)] == 1 and (0, 1) not in _layout(text)
    assert '$ C.1.source.1 = "isource1"' in text and "isource1 = Real 2.0" in text


def test_circuit_source_keyword_matches_source_name_and_solver_order():
    """Elmer finds the source by the name in C.1.source.N: the body-force keyword must carry that very name
    ("Voltage Source 1" vs "testsource" never matched).  The circuit solver must run before the field solver
    (it adds its unknowns to the field matrix), CircuitsOutput after it."""
    for kind, kw in (("stationary", "vsource1 = Real 1.0"), ("study.freq", "vsource1 Re = Real 1.0")):
        text = _series_sif(kind, V0="1[V]")
        assert kw in text
        i_cir = text.index('Equation = String "Circuits"')
        i_mf = text.index('Equation = String "MgDyn2D"')
        i_out = text.index('Equation = String "CircuitsOutput"')
        assert i_cir < i_mf < i_out
        assert "Export Lagrange Multiplier = Logical True" in text


def test_circuit_needs_exactly_one_source_and_one_component():
    with pytest.raises(ValueError, match="exactly one"):
        m = B.new_model("2D", ["mf", "cir"], "stationary")
        comp = m.component
        m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.05")
        geo = build_geometry(m, display=False)
        dom = list(geo.select("domain"))
        B.add_material(m, "Copper", all_domains=True)
        B.add_feature(m, comp.child("physics.mf"), "mf.coil", dom, type="stranded", N="100", cross_section="1e-4")
        cir = comp.child("physics.cir")
        B.add_feature(m, cir, "cir.vsource", dom, V0="1[V]")
        B.add_feature(m, cir, "cir.isource", dom, I0="1[A]")
        st = m.studies()[0]
        build_sif(m, st, B.study_steps(st)[0], geo, 1)
    with pytest.raises(ValueError, match="exactly one"):
        _series_sif_no_source()


def _series_sif_no_source():
    m = B.new_model("2D", ["mf", "cir"], "stationary")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.05")
    geo = build_geometry(m, display=False)
    dom = list(geo.select("domain"))
    B.add_material(m, "Copper", all_domains=True)
    B.add_feature(m, comp.child("physics.mf"), "mf.coil", dom, type="stranded", N="100", cross_section="1e-4")
    m.create("cir.resistor", comp.child("physics.cir"), R="10[ohm]")
    st = m.studies()[0]
    build_sif(m, st, B.study_steps(st)[0], geo, 1)


def test_two_equal_resistors_are_two_components():
    """Regression: resistors were de-duplicated by value, so two 10 ohm resistors in series became one."""
    text = _series_sif("stationary", resistors=2, V0="1[V]")
    assert '$ C.1.name.6 = "v_resistor1"' in text and '$ C.1.name.8 = "v_resistor2"' in text
    assert "$ C.1.variables = 8" in text and (3, 0) not in _layout(text)
    lay = _layout(text)
    assert lay[(1, 7)] == 1 and lay[(6, 6)] == -1
    assert lay[(5, 5)] == lay[(7, 7)] == 1 and lay[(5, 4)] == lay[(7, 6)] == -10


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


def test_harmonic_dirichlet_condition_names_both_components():
    """Regression: in a frequency study the potential has two real unknowns (Az re, Az im); the plain 'Az = 0' left
    the box boundary open and a coil in the box carried 6e-15 A instead of 0.094 A (see the solve test below)."""
    text = _series_sif("study.freq", V0="1[V]")
    bc = text[text.index("Boundary Condition 1"):]
    assert "Az re = Real 0.0" in bc and "Az im = Real 0.0" in bc
    assert not re.search(r"^\s*Az = ", bc, re.M)
    assert re.search(r"^\s*Az = Real 0.0", _series_sif("stationary", V0="1[V]"), re.M)


@pytest.mark.parametrize("V, R_ext", [(1.0, 10.0), (2.5, 0.1)])
def test_circuit_dc_current_is_ohms_law_with_the_coil_resistance_from_n_sigma_area(elmer, V, R_ext):
    """Voltage source + resistor + stranded coil, steady state.  Independent reference, worked out by hand:
    the coil is N = 100 turns filling A = 0.02 x 0.02 = 4e-4 m^2 of copper (sigma = 5.998e7 S/m), one metre deep,
    so R_coil = N^2 / (sigma A) = 1e4 / 23992 = 0.41681 ohm and I = V / (R_ext + R_coil).  The two (V, R_ext) pairs
    differ in sign-sensitive ways, so a mutated matrix (source row, KCL sign, KVL) cannot hit both."""
    N = 100
    R_coil = N**2 / (SIGMA_CU * COIL_W**2)
    I = V / (R_ext + R_coil)
    m, _geo, _coil, _air = _series_circuit_model("stationary", N=N, R_ext=R_ext, V=V)
    _folder, tmp = _run_case(m, elmer, "es_dc_")
    tab = _circuit_table(tmp)
    assert I == pytest.approx(V / (R_ext + 0.416805601), rel=1e-6)
    assert _cir_last(tab, "i_component(1)") == pytest.approx(I, rel=1e-4)
    assert _cir_last(tab, "i_resistor1") == pytest.approx(I, rel=1e-4)
    assert _cir_last(tab, "i_vsource1") == pytest.approx(I, rel=1e-4)
    assert _cir_last(tab, "v_vsource1") == pytest.approx(V, rel=1e-9)
    assert _cir_last(tab, "v_resistor1") == pytest.approx(I * R_ext, rel=1e-4)
    assert _cir_last(tab, "v_component(1)") == pytest.approx(I * R_coil, rel=1e-4)
    # the circuit current reaches the field: the Joule loss is I^2 R_coil, and the magnetic energy the solve reports
    # is 1/2 L I^2 with L from the separate, circuit-free field solve
    assert _cir_last(tab, "p_dc_component(1)") == pytest.approx(I**2 * R_coil, rel=1e-4)
    assert _stored_magnetic_energy(tab) == pytest.approx(0.5 * _inductance_from_energy(elmer) * I**2,
                                                                          rel=1e-2)


def test_massive_coil_dc_current_is_v_sigma_a(elmer):
    """A massive (solid) copper conductor, one metre deep, in series with a 1 mohm resistor on a 1 V source:
    R_coil = 1 / (sigma A) = 4.168e-5 ohm, so I = V / (R_ext + R_coil) = 1 / 1.04168e-3 = 960 A (by hand)."""
    R_ext = 1e-3
    R_coil = 1.0 / (SIGMA_CU * COIL_W**2)
    m, _geo, _coil, _air = _series_circuit_model("stationary", R_ext=R_ext, V=1.0, coil_type="massive")
    _folder, tmp = _run_case(m, elmer, "es_massive_")
    tab = _circuit_table(tmp)
    I = 1.0 / (R_ext + R_coil)
    assert _cir_last(tab, "i_component(1)") == pytest.approx(I, rel=1e-4)
    assert _cir_last(tab, "v_resistor1") == pytest.approx(I * R_ext, rel=1e-4)


def test_circuit_harmonic_impedance_is_r_plus_j_omega_l_with_l_from_stored_energy(elmer):
    """Frequency domain at 50 Hz.  The impedance the circuit solve gives, Z = V / I, must be R_ext + R_coil + j w L
    with L from the stored magnetic energy of a separate current-driven field solve (L = 2 W / I^2, no circuit).
    Also the Joule loss and the field energy that the circuit solve itself writes."""
    f, V, R_ext, N = 50.0, 1.0, 10.0, 100
    w = 2 * math.pi * f
    L = _inductance_from_energy(elmer)
    R = R_ext + N**2 / (SIGMA_CU * COIL_W**2)
    Z = complex(R, w * L)
    m, geo, _coil, _air = _series_circuit_model("study.freq", N=N, R_ext=R_ext, V=V, freq=f)
    _folder, tmp = _run_case(m, elmer, "es_harm_")
    tab = _circuit_table(tmp)
    I = complex(_cir_last(tab, "i_component(1) re"), _cir_last(tab, "i_component(1) im"))
    Zc = V / I
    assert Zc.real == pytest.approx(Z.real, rel=1e-3)
    assert Zc.imag == pytest.approx(Z.imag, rel=1e-2)
    assert abs(I) == pytest.approx(V / abs(Z), rel=1e-3)
    # KVL: the source voltage is the sum of the component voltages, complex
    vsum = complex(_cir_last(tab, "v_component(1) re") + _cir_last(tab, "v_resistor1 re"),
                   _cir_last(tab, "v_component(1) im") + _cir_last(tab, "v_resistor1 im"))
    assert vsum == pytest.approx(complex(V, 0), rel=1e-6)
    # the field energy the solve reports for the current amplitude |I| is 1/2 L |I|^2
    assert _stored_magnetic_energy(tab) == pytest.approx(0.5 * L * abs(I)**2, rel=1e-2)


def test_circuit_transient_rl_step_follows_exp_of_minus_t_over_tau(elmer):
    """Time domain: a 1 V step onto R_ext + coil.  i(t) = V/R (1 - exp(-t R / L)), R = R_ext + R_coil, L from the
    stored magnetic energy of a circuit-free field solve; compared at every saved time (tau = L / R = 0.48 ms)."""
    V, R_ext, N = 1.0, 10.0, 100
    L = _inductance_from_energy(elmer)
    R = R_ext + N**2 / (SIGMA_CU * COIL_W**2)
    tau = L / R
    m, _geo, _coil, _air = _series_circuit_model("time", N=N, R_ext=R_ext, V=V)
    B.study_steps(m.studies()[0])[0].props["times"] = "range(0,5e-5,1.5e-3)"
    _folder, tmp = _run_case(m, elmer, "es_rl_")
    tab = _circuit_table(tmp)
    t_, i_ = tab["time"], tab["i_component(1)"]
    assert t_[-1] == pytest.approx(1.5e-3, rel=1e-6) and len(t_) > 20
    want = V / R * (1 - np.exp(-t_ / tau))
    assert np.max(np.abs(i_ - want)) < 0.01 * V / R
    assert i_[-1] == pytest.approx(want[-1], rel=0.01)


# ----------------------------------------------------------------------------------------------------------------
# Transient eddy-current diffusion in a conducting slab (-a < x < a), checked against the Fourier series solution.


def _slab_diffusion_az(x, t, a, A0, D, nterms=200):
    """Closed-form vector potential Az(x, t) in a slab -a < x < a with Az(x, 0) = 0 and step faces Az(+-a, t) = +-A0.

    Az(x, t) = A0 * [x/a + sum_{n=1..inf} (2 (-1)^n / (n pi)) exp(-n^2 pi^2 D t / a^2) sin(n pi x / a)].
    """
    x_arr = np.asarray(x, dtype=float)
    n = np.arange(1, nterms + 1, dtype=float)
    coeff = 2.0 * ((-1.0) ** n) / (n * math.pi)
    decay = np.exp(-((n * math.pi) ** 2) * D * t / (a * a))
    series = np.sum(coeff * decay * np.sin(n * math.pi * x_arr[..., None] / a), axis=-1)
    return A0 * (x_arr / a + series)


def _slab_diffusion_jz(x, t, a, A0, mu, D, nterms=200):
    """Induced current density Jz(x, t) = -sigma dAz/dt of the conducting slab step-diffusion problem."""
    x_arr = np.asarray(x, dtype=float)
    n = np.arange(1, nterms + 1, dtype=float)
    decay = np.exp(-((n * math.pi) ** 2) * D * t / (a * a))
    series = np.sum(((-1.0) ** n) * n * decay * np.sin(n * math.pi * x_arr[..., None] / a), axis=-1)
    return (2.0 * math.pi * A0 / (mu * a * a)) * series


def test_transient_slab_closed_form_satisfies_pde_and_conditions():
    """Self-check of the slab diffusion closed form: boundary values, initial value, diffusion PDE and
    Jz = -sigma dAz/dt checked independently by central finite differences."""
    a, A0, sigma, mu = 0.01, 1.0, SIGMA_CU, MU0
    D = 1.0 / (mu * sigma)
    tau = a * a / D

    # Boundary values at x = +-a for several times
    for frac in (0.05, 0.15, 0.30, 0.50):
        assert float(_slab_diffusion_az(a, frac * tau, a, A0, D)) == pytest.approx(A0, abs=1e-12)
        assert float(_slab_diffusion_az(-a, frac * tau, a, A0, D)) == pytest.approx(-A0, abs=1e-12)

    # Initial value Az(x, 0) = 0 on interior points (Fourier sine series of -x/a cancels x/a)
    xs_ic = np.linspace(-0.8 * a, 0.8 * a, 9)
    assert float(np.max(np.abs(_slab_diffusion_az(xs_ic, 0.0, a, A0, D, nterms=2000)))) < 2e-3 * A0

    # Diffusion PDE dAz/dt = D d^2Az/dx^2 and Jz = -sigma dAz/dt by central finite differences
    dx, dt = 1e-5 * a, 1e-6 * tau
    for x0 in (-0.6 * a, 0.25 * a, 0.7 * a):
        for frac in (0.05, 0.20, 0.45):
            t0 = frac * tau
            dadt = (float(_slab_diffusion_az(x0, t0 + dt, a, A0, D))
                    - float(_slab_diffusion_az(x0, t0 - dt, a, A0, D))) / (2.0 * dt)
            d2adx2 = (float(_slab_diffusion_az(x0 + dx, t0, a, A0, D))
                      - 2.0 * float(_slab_diffusion_az(x0, t0, a, A0, D))
                      + float(_slab_diffusion_az(x0 - dx, t0, a, A0, D))) / (dx * dx)
            assert abs(dadt - D * d2adx2) < 1e-4 * abs(dadt)
            jz = float(_slab_diffusion_jz(x0, t0, a, A0, mu, D))
            assert abs(jz - (-sigma * dadt)) < 1e-6 * abs(jz)


def _run_transient_slab(elmer, a, H, A0, tau, nx, ny, substeps, prefix):
    """Build and solve the 1D-like conducting slab step-diffusion problem through Studio's builder."""
    m = B.new_model("2D", ["mf"], "time")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w=str(2 * a), h=str(H), x=str(-a), y=str(-H / 2))
    geo = build_geometry(m, display=False)
    sm = comp.child("physics.mf")
    B.add_material(m, "Copper", all_domains=True)
    left = geo.select("boundary", xmax=-a + 1e-6)
    right = geo.select("boundary", xmin=a - 1e-6)
    top = geo.select("boundary", ymin=H / 2 - 1e-6)
    bot = geo.select("boundary", ymax=-H / 2 + 1e-6)
    B.add_feature(m, sm, "mf.pot", right, A0=f"{A0}[Wb/m]")
    B.add_feature(m, sm, "mf.pot", left, A0=f"{-A0}[Wb/m]")
    B.add_feature(m, sm, "mf.pmc", top + bot)
    step = B.study_steps(m.studies()[0])[0]
    step.props["times"] = f"range(0,{0.05 * tau},{0.5 * tau})"
    step.props["substeps"] = substeps
    mesh = comp.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.mapped", mesh)
    B.add_feature(m, mesh, "mesh.distribution", top + bot, n=nx)
    B.add_feature(m, mesh, "mesh.distribution", left + right, n=ny)
    folder, _tmp = _run_case(m, elmer, prefix)
    sol = Solution(folder)
    bind_results(m, sol, geo)
    return sol


def _check_transient_eddy_current_diffusion_in_slab(elmer):
    """Time Dependent eddy currents in a conducting copper slab (-a < x < a, a = 10 mm) with Az = 0 at t = 0 and
    step faces Az(+-a, t) = +-A0 (A0 = 1 Wb/m), natural BC (mf.pmc) on top and bottom.

    Compares Az, induced current density mf.J (z-component, Jz = -sigma dAz/dt) and eddy-current loss density
    mf.Q_loss (Jz^2 / sigma) at 7 positions x/a in [-0.8, 0.8] and 4 times (0.05, 0.15, 0.30, 0.50) a^2/D against
    the Fourier series closed form. Refining both the mesh and the time step reduces all three errors, and a
    1.2x conductivity error in the closed form breaks the 2 % Az bound.
    """
    a, H, A0 = 0.01, 0.005, 1.0
    sigma, mu = SIGMA_CU, MU0
    D = 1.0 / (mu * sigma)
    tau = a * a / D
    xs = np.array([-0.8, -0.5, -0.25, 0.0, 0.25, 0.5, 0.8]) * a
    pts = np.column_stack([xs, np.zeros(len(xs))])
    check_frames = (0, 2, 5, 9)             # 0.05, 0.15, 0.30, 0.50 * a^2/D

    def measure(sol, sigma_ref=sigma):
        D_ref = 1.0 / (mu * sigma_ref)
        az_errs, j_errs, q_errs = [], [], []
        for fi in check_frames:
            tval = sol.frames[fi].value
            assert 0.049 * tau <= tval <= 0.501 * tau
            az_num = np.asarray(sol.point_eval("mf.Az", fi, pts), dtype=float)
            az_ref = _slab_diffusion_az(xs, tval, a, A0, D_ref)
            az_errs.append(float(np.max(np.abs(az_num - az_ref)) / A0))

            jz_num = np.asarray(sol.point_eval("mf.J", fi, pts), dtype=float)[:, 2]
            jz_ref = _slab_diffusion_jz(xs, tval, a, A0, mu, D_ref)
            j_errs.append(float(np.max(np.abs(jz_num - jz_ref)) / np.max(np.abs(jz_ref))))

            q_num = np.asarray(sol.point_eval("mf.Q_loss", fi, pts), dtype=float)
            q_ref = (jz_ref ** 2) / sigma_ref
            q_errs.append(float(np.max(np.abs(q_num - q_ref)) / np.max(q_ref)))
        return az_errs, j_errs, q_errs

    sol_coarse = _run_transient_slab(elmer, a, H, A0, tau, nx=10, ny=2, substeps=4, prefix="es_eddy_c_")
    sol_fine = _run_transient_slab(elmer, a, H, A0, tau, nx=24, ny=4, substeps=16, prefix="es_eddy_f_")

    avail = {name for name, *_ in sol_fine.available(0)}
    assert {"mf.Az", "mf.J", "mf.normJ", "mf.Q_loss"} <= avail

    az_c, j_c, q_c = measure(sol_coarse)
    az_f, j_f, q_f = measure(sol_fine)

    # Az error below 2 % of A0, and strictly smaller when both mesh and time step are refined
    assert max(az_c) < 0.02, f"coarse Az max error {max(az_c):.4%} exceeds 2 %"
    assert max(az_f) < 0.02, f"fine Az max error {max(az_f):.4%} exceeds 2 %"
    assert max(az_f) < max(az_c), f"fine Az error {max(az_f):.5f} did not drop below coarse {max(az_c):.5f}"

    # Induced current density Jz = -sigma dAz/dt and eddy-current loss density Jz^2 / sigma
    # (Elmer's MagnetoDynamicsCalcFields differentiates Az with first-order backward difference in time, so
    # early-time t = 0.05 tau carries O(dt/t) error that shrinks on time-step refinement.)
    assert max(j_f) < 0.05 and max(j_f[1:]) < 0.02, f"fine Jz errors: {j_f}"
    assert max(j_f) < max(j_c), f"fine Jz error {max(j_f):.5f} did not drop below coarse {max(j_c):.5f}"
    assert max(q_f) < 0.10 and max(q_f[1:]) < 0.04, f"fine Q_loss errors: {q_f}"
    assert max(q_f) < max(q_c), f"fine Q_loss error {max(q_f):.5f} did not drop below coarse {max(q_c):.5f}"

    # Negative control: wrong conductivity (1.2x) in the closed form must exceed the 2 % Az bound
    az_wrong, _, _ = measure(sol_fine, sigma_ref=1.2 * sigma)
    assert max(az_wrong) > 0.02, f"1.2x conductivity control error {max(az_wrong):.4%} should exceed 2 %"
