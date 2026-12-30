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
    # Without a circuit, no coil/circuit global results are offered and asking for one fails clearly
    for cname in ("mf.ICoil_1", "mf.VCoil_1", "mf.RCoil_1", "mf.ZCoil_1", "mf.LCoil_1"):
        assert cname not in avail
    from elmerstudio.core.units import ExprError
    with pytest.raises(ExprError, match="Unknown symbol"):
        sol.evaluate("mf.ICoil_1", 0)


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
    _check_m5_axi_harmonic_eddy_currents_bessel(elmer)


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
    differ in sign-sensitive ways, so a mutated matrix (source row, KCL sign, KVL) cannot hit both. Also checks
    Studio global results (Solution, Derived Values with units, negative source + second coil, and zero source)."""
    N = 100
    R_coil = N**2 / (SIGMA_CU * COIL_W**2)
    I = V / (R_ext + R_coil)
    m, geo, _coil, _air = _series_circuit_model("stationary", N=N, R_ext=R_ext, V=V)
    folder, tmp = _run_case(m, elmer, "es_dc_")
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
    # Studio results (Solution, Derived Values, units)
    sol = Solution(folder)
    bind_results(m, sol, geo)
    avail = {a[0]: (a[1], a[2]) for a in sol.available(0)}
    for name, unit in (("mf.ICoil_1", "A"), ("mf.VCoil_1", "V"), ("mf.RCoil_1", "ohm"), ("mf.ZCoil_1", "ohm")):
        assert name in avail and avail[name][1] == unit
        assert sol.describe(name)[1] == unit
    assert "1 m of depth" in sol.describe("mf.VCoil_1")[0]
    assert "1 m of depth" in sol.describe("mf.RCoil_1")[0]
    assert "1 m of depth" in sol.describe("mf.ZCoil_1")[0]
    assert float(sol.evaluate("mf.ICoil_1", 0)[0]) == pytest.approx(I, rel=1e-4)
    assert float(sol.evaluate("mf.VCoil_1", 0)[0]) == pytest.approx(I * R_coil, rel=1e-4)
    assert float(sol.evaluate("mf.RCoil_1", 0)[0]) == pytest.approx(R_coil, rel=1e-4)
    assert float(sol.evaluate("mf.ZCoil_1", 0)[0]) == pytest.approx(R_coil, rel=1e-4)
    assert float(sol.integrate("mf.Q_loss", 0, level="domain", entities=_coil, revolved=False)) == pytest.approx(
        I**2 * R_coil, rel=0.01
    )
    _check_m5_massive_axi_dc_and_harmonic_power(elmer)
    assert float(sol.evaluate("cir.resistor1_v", 0)[0]) == pytest.approx(I * R_ext, rel=1e-4)
    assert float(sol.evaluate("cir.vsource1_v", 0)[0]) == pytest.approx(V, rel=1e-9)
    assert float(sol.integrate("mf.Q_loss", 0, level="domain", entities=_coil, revolved=False)) == pytest.approx(
        I**2 * R_coil, rel=0.01
    )
    from elmerstudio.core.model import Node
    from elmerstudio.ui.plots import evaluate_derived
    ev = Node("eval.global")
    ev.props["exprs"] = [{"expr": "mf.ICoil_1", "unit": "mA", "descr": ""},
                         {"expr": "mf.VCoil_1", "unit": "mV", "descr": ""},
                         {"expr": "mf.RCoil_1", "unit": "mohm", "descr": ""},
                         {"expr": "mf.ZCoil_1", "unit": "ohm", "descr": ""}]
    cols, rows = evaluate_derived(ev, m, sol, [0], None)
    assert len(rows) == 1 and "(mA)" in cols[0] and "(mV)" in cols[1]
    assert rows[0][0] == pytest.approx(I * 1e3, rel=1e-4)
    assert rows[0][1] == pytest.approx(I * R_coil * 1e3, rel=1e-4)
    assert rows[0][2] == pytest.approx(R_coil * 1e3, rel=1e-4)
    assert rows[0][3] == pytest.approx(R_coil, rel=1e-4)
    if V == 1.0:
        _check_dc_negative_two_coils_and_zero_source(elmer)
        _check_rlc_stationary_inductor_wire_and_capacitor_open(elmer)
        _check_m4_series_equivalence_and_two_source_dc(elmer)
        _check_m4b_multi_domain_coil_blank_vs_nodes(elmer)
        _check_m5_axi_stranded_dc_field_and_network(elmer)


def test_massive_coil_dc_current_is_v_sigma_a(elmer):
    """A massive (solid) copper conductor, one metre deep, in series with a 1 mohm resistor on a 1 V source:
    R_coil = 1 / (sigma A) = 4.168e-5 ohm, so I = V / (R_ext + R_coil) = 1 / 1.04168e-3 = 960 A (by hand)."""
    R_ext = 1e-3
    R_coil = 1.0 / (SIGMA_CU * COIL_W**2)
    m, geo, _coil, _air = _series_circuit_model("stationary", R_ext=R_ext, V=1.0, coil_type="massive")
    folder, tmp = _run_case(m, elmer, "es_massive_")
    tab = _circuit_table(tmp)
    I = 1.0 / (R_ext + R_coil)
    assert _cir_last(tab, "i_component(1)") == pytest.approx(I, rel=1e-4)
    assert _cir_last(tab, "v_resistor1") == pytest.approx(I * R_ext, rel=1e-4)
    sol = Solution(folder)
    bind_results(m, sol, geo)
    assert float(sol.evaluate("mf.ICoil_1", 0)[0]) == pytest.approx(I, rel=1e-4)
    assert float(sol.evaluate("mf.VCoil_1", 0)[0]) == pytest.approx(I * R_coil, rel=1e-4)
    assert float(sol.evaluate("mf.RCoil_1", 0)[0]) == pytest.approx(R_coil, rel=1e-4)
    assert float(sol.evaluate("mf.ZCoil_1", 0)[0]) == pytest.approx(R_coil, rel=1e-4)
    assert float(sol.integrate("mf.Q_loss", 0, level="domain", entities=_coil, revolved=False)) == pytest.approx(
        I**2 * R_coil, rel=0.01
    )
    _check_m5_massive_axi_dc_and_harmonic_power(elmer)


def test_circuit_harmonic_impedance_is_r_plus_j_omega_l_with_l_from_stored_energy(elmer):
    """Frequency domain at 50 Hz.  The impedance the circuit solve gives, Z = V / I, must be R_ext + R_coil + j w L
    with L from the stored magnetic energy of a separate current-driven field solve (L = 2 W / I^2, no circuit).
    Also checks Studio global results (real/imag/abs on complex coil values, Derived Values, multi-frequency sweep,
    Global plot, and zero-source NaN handling)."""
    f, V, R_ext, N = 50.0, 1.0, 10.0, 100
    w = 2 * math.pi * f
    L = _inductance_from_energy(elmer)
    R_coil = N**2 / (SIGMA_CU * COIL_W**2)
    R = R_ext + R_coil
    Z = complex(R, w * L)
    m, geo, _coil, _air = _series_circuit_model("study.freq", N=N, R_ext=R_ext, V=V, freq=f)
    folder, tmp = _run_case(m, elmer, "es_harm_")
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
    # Studio results: complex coil current, voltage, impedance and real resistance/inductance
    sol = Solution(folder)
    bind_results(m, sol, geo)
    avail = {a[0]: a[2] for a in sol.available(0)}
    assert avail["mf.ICoil_1"] == "A" and avail["mf.VCoil_1"] == "V"
    assert avail["mf.RCoil_1"] == "ohm" and avail["mf.ZCoil_1"] == "ohm" and avail["mf.LCoil_1"] == "H"
    assert "1 m of depth" in sol.describe("mf.LCoil_1")[0]
    Z_coil = complex(R_coil, w * L)
    assert float(sol.evaluate("real(mf.ICoil_1)", 0)[0]) == pytest.approx((V / Z).real, rel=1e-3)
    assert float(sol.evaluate("imag(mf.ICoil_1)", 0)[0]) == pytest.approx((V / Z).imag, rel=1e-2)
    assert float(sol.evaluate("abs(mf.ICoil_1)", 0)[0]) == pytest.approx(V / abs(Z), rel=1e-3)
    assert float(sol.evaluate("real(mf.ZCoil_1)", 0)[0]) == pytest.approx(Z_coil.real, rel=1e-3)
    assert float(sol.evaluate("imag(mf.ZCoil_1)", 0)[0]) == pytest.approx(Z_coil.imag, rel=1e-2)
    assert float(sol.evaluate("abs(mf.ZCoil_1)", 0)[0]) == pytest.approx(abs(Z_coil), rel=1e-2)
    assert float(sol.evaluate("mf.RCoil_1", 0)[0]) == pytest.approx(R_coil, rel=1e-3)
    assert float(sol.evaluate("mf.LCoil_1", 0)[0]) == pytest.approx(L, rel=1e-2)
    assert float(sol.evaluate("real(mf.VCoil_1 + cir.resistor1_v)", 0)[0]) == pytest.approx(V, rel=1e-6)
    assert float(sol.evaluate("imag(mf.VCoil_1 + cir.resistor1_v)", 0)[0]) == pytest.approx(0.0, abs=1e-6)
    p_cir_h = 0.5 * (complex(sol.scalar("mf.VCoil_1", 0)) * complex(sol.scalar("mf.ICoil_1", 0)).conjugate()).real
    assert float(sol.integrate("mf.Q_loss", 0, level="domain", entities=_coil, revolved=False)) == pytest.approx(
        p_cir_h, rel=0.01
    )
    from elmerstudio.core.model import Node
    from elmerstudio.ui.plots import evaluate_derived
    ev = Node("eval.global")
    ev.props["exprs"] = [{"expr": "abs(mf.ICoil_1)", "unit": "mA", "descr": ""},
                         {"expr": "mf.RCoil_1", "unit": "ohm", "descr": ""},
                         {"expr": "imag(mf.ZCoil_1)", "unit": "ohm", "descr": ""},
                         {"expr": "mf.LCoil_1", "unit": "mH", "descr": ""}]
    cols, rows = evaluate_derived(ev, m, sol, [0], None)
    assert rows[0][0] == pytest.approx(f) and "(mH)" in cols[4]
    assert rows[0][1] == pytest.approx(V / abs(Z) * 1e3, rel=1e-3)
    assert rows[0][2] == pytest.approx(R_coil, rel=1e-3)
    assert rows[0][3] == pytest.approx(w * L, rel=1e-2)
    assert rows[0][4] == pytest.approx(L * 1e3, rel=1e-2)
    _check_harmonic_sweep_and_zero_source(elmer, L)
    _check_rlc_harmonic_resonance_with_coil(elmer, L)
    _check_m4_freq_equivalence_and_current_divider(elmer, L)
    _check_m5_axi_inductance_published_and_convergence(elmer)


def test_circuit_transient_rl_step_follows_exp_of_minus_t_over_tau(elmer):
    """Time domain: a 1 V step onto R_ext + coil.  i(t) = V/R (1 - exp(-t R / L)), R = R_ext + R_coil, L from the
    stored magnetic energy of a circuit-free field solve; compared at every saved time (tau = L / R = 0.48 ms) with
    Solver steps per output step = 3, read through Studio's Derived Values and Global plot."""
    V, R_ext, N = 1.0, 10.0, 100
    L = _inductance_from_energy(elmer)
    R_coil = N**2 / (SIGMA_CU * COIL_W**2)
    R = R_ext + R_coil
    tau = L / R
    m, geo, _coil, _air = _series_circuit_model("time", N=N, R_ext=R_ext, V=V)
    step = B.study_steps(m.studies()[0])[0]
    step.props["times"] = "range(0,1.5e-4,1.5e-3)"
    step.props["substeps"] = 3
    folder, tmp = _run_case(m, elmer, "es_rl_")
    tab = _circuit_table(tmp)
    t_, i_ = tab["time"], tab["i_component(1)"]
    assert t_[-1] == pytest.approx(1.5e-3, rel=1e-6) and len(t_) > 20
    want = V / R * (1 - np.exp(-t_ / tau))
    assert np.max(np.abs(i_ - want)) < 0.01 * V / R
    assert i_[-1] == pytest.approx(want[-1], rel=0.01)
    # Studio results: each of the 10 output frames has its own distinct current and voltage
    sol = Solution(folder)
    bind_results(m, sol, geo)
    assert len(sol.frames) == 10
    avail = {a[0] for a in sol.available(0)}
    assert {"mf.ICoil_1", "mf.VCoil_1", "mf.RCoil_1"} <= avail
    assert "mf.ZCoil_1" not in avail and "mf.LCoil_1" not in avail
    from elmerstudio.core.model import Node
    from elmerstudio.ui.plots import draw_1d, evaluate_derived
    ev = Node("eval.global")
    ev.props["solnum"] = "all"
    ev.props["exprs"] = [{"expr": "mf.ICoil_1", "unit": "", "descr": ""},
                         {"expr": "mf.VCoil_1", "unit": "", "descr": ""},
                         {"expr": "mf.RCoil_1", "unit": "", "descr": ""}]
    cols, rows = evaluate_derived(ev, m, sol, range(len(sol.frames)), None)
    assert len(rows) == 10 and "(A)" in cols[1] and "(V)" in cols[2]
    ts = np.array([r[0] for r in rows])
    is_ = np.array([r[1] for r in rows])
    vs_ = np.array([r[2] for r in rows])
    rs_ = np.array([r[3] for r in rows])
    assert np.all(np.diff(is_) > 0) and np.all(np.diff(vs_) < 0)     # strictly distinct across frames
    want_out = V / R * (1 - np.exp(-ts / tau))
    assert np.max(np.abs(is_ - want_out)) < 0.01 * V / R
    assert np.max(np.abs(vs_ - (V - is_ * R_ext))) < 1e-6 * V
    assert np.allclose(rs_, R_coil, rtol=1e-4)
    # Side-resolved Q_loss at the last frame matches I^2 * R_coil within 1 %
    assert float(sol.integrate("mf.Q_loss", len(sol.frames) - 1, level="domain", entities=_coil,
                               revolved=False)) == pytest.approx((is_[-1] ** 2) * R_coil, rel=0.01)
    # Global plot (plot.globalgraph) draws the same transient current curve
    from matplotlib.figure import Figure
    ds = B.solution_dataset(m, m.studies()[0])
    pg = m.create("pg1d", m.results)
    pg.props["data"] = ds.tag
    gg = m.create("plot.globalgraph", pg)
    gg.props.update({"data": "fromparent", "expr": "mf.ICoil_1", "reduce": "global"})
    fig = Figure()
    draw_1d(fig, pg, m, lambda _d, _s: (sol, 0, sol.scale), "all")
    line = fig.axes[0].lines[0]
    np.testing.assert_allclose(line.get_xdata(), ts, rtol=1e-6)
    np.testing.assert_allclose(line.get_ydata(), is_, rtol=1e-6)
    _check_rlc_transient_underdamped_overdamped_and_convergence(elmer)
    _check_m4_time_equivalence_and_power(elmer)
    _check_m5_axi_rl_step_and_network(elmer)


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


# ----------------------------------------------------------------------------------------------------------------
# Helpers for M2 Studio global circuit results (called inside existing Elmer tests; pure-Python unit tests below).


def _check_dc_negative_two_coils_and_zero_source(elmer):
    """Negative voltage source with two series coils (N1 = 100, N2 = 200 -> Component 1 and Component 2), plus
    zero voltage source (division by I = 0 must give NaN, never crash or invent a value)."""
    # 1. Negative source + two coils
    m = B.new_model("2D", ["mf", "cir"], "stationary")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.2", h="0.2", x="-0.1", y="-0.1")
    m.create("geom.rectangle", comp.child("geometry"), index=1, w=str(COIL_W), h=str(COIL_W), x="-0.03", y="-0.01")
    m.create("geom.rectangle", comp.child("geometry"), index=2, w=str(COIL_W), h=str(COIL_W), x="0.01", y="-0.01")
    geo = build_geometry(m, display=False)
    c1 = geo.select("domain", xmin=-0.031, xmax=-0.009, ymin=-0.011, ymax=0.011)
    c2 = geo.select("domain", xmin=0.009, xmax=0.031, ymin=-0.011, ymax=0.011)
    air = [d for d in geo.select("domain") if d not in c1 + c2]
    assert len(c1) == 1 and len(c2) == 1 and len(air) == 1
    B.add_material(m, "Copper", domains=c1 + c2)
    B.add_material(m, "Air", domains=air)
    area = COIL_W * COIL_W
    B.add_feature(m, comp.child("physics.mf"), "mf.coil", c1, type="stranded", N="100", cross_section=f"{area}[m^2]")
    B.add_feature(m, comp.child("physics.mf"), "mf.coil", c2, type="stranded", N="200", cross_section=f"{area}[m^2]")
    cir = comp.child("physics.cir")
    m.create("cir.resistor", cir, R="10[ohm]")
    B.add_feature(m, cir, "cir.vsource", c1, V0="-2[V]", phase="0")
    folder, _tmp = _run_case(m, elmer, "es_dc2_")
    sol = Solution(folder)
    bind_results(m, sol, geo)
    R1 = 100**2 / (SIGMA_CU * area)
    R2 = 200**2 / (SIGMA_CU * area)
    I = -2.0 / (10.0 + R1 + R2)
    assert I < 0.0
    assert float(sol.evaluate("mf.ICoil_1", 0)[0]) == pytest.approx(I, rel=1e-4)
    assert float(sol.evaluate("mf.ICoil_2", 0)[0]) == pytest.approx(I, rel=1e-4)
    assert float(sol.evaluate("mf.VCoil_1", 0)[0]) == pytest.approx(I * R1, rel=1e-4)
    assert float(sol.evaluate("mf.VCoil_2", 0)[0]) == pytest.approx(I * R2, rel=1e-4)
    assert float(sol.evaluate("mf.RCoil_1", 0)[0]) == pytest.approx(R1, rel=1e-4)
    assert float(sol.evaluate("mf.RCoil_2", 0)[0]) == pytest.approx(R2, rel=1e-4)
    assert float(sol.evaluate("mf.ZCoil_1", 0)[0]) == pytest.approx(R1, rel=1e-4)
    assert float(sol.evaluate("mf.ZCoil_2", 0)[0]) == pytest.approx(R2, rel=1e-4)

    # 2. Zero voltage source: I = 0, V = 0, RCoil finite from Elmer, ZCoil = NaN (no crash, no invented value)
    mz, geoz, _c, _a = _series_circuit_model("stationary", N=100, R_ext=10.0, V=0.0, size="5")
    fz, _tmpz = _run_case(mz, elmer, "es_dc0_")
    solz = Solution(fz)
    bind_results(mz, solz, geoz)
    assert float(solz.evaluate("mf.ICoil_1", 0)[0]) == pytest.approx(0.0, abs=1e-15)
    assert float(solz.evaluate("mf.VCoil_1", 0)[0]) == pytest.approx(0.0, abs=1e-15)
    assert float(solz.evaluate("mf.RCoil_1", 0)[0]) == pytest.approx(R1, rel=1e-4)
    assert math.isnan(float(solz.evaluate("mf.ZCoil_1", 0)[0]))
    from elmerstudio.core.model import Node
    from elmerstudio.ui.plots import evaluate_derived
    ev = Node("eval.global")
    ev.props["exprs"] = [{"expr": "mf.ZCoil_1", "unit": "", "descr": ""}]
    _cols, rows = evaluate_derived(ev, mz, solz, [0], None)
    assert math.isnan(rows[0][0])


def _check_harmonic_sweep_and_zero_source(elmer, L):
    """Multi-frequency sweep (50 and 200 Hz) has distinct per-frame values in Derived Values and Global plot,
    and a zero-voltage Frequency Domain solve gives NaN for Z, R and L without crashing."""
    R_coil = 100**2 / (SIGMA_CU * COIL_W**2)
    m, geo, _c, _a = _series_circuit_model("study.freq", N=100, R_ext=10.0, V=1.0, freq=50.0)
    B.study_steps(m.studies()[0])[0].props["freqs"] = "50, 200"
    folder, _tmp = _run_case(m, elmer, "es_f2_")
    sol = Solution(folder)
    bind_results(m, sol, geo)
    assert len(sol.frames) == 2
    from elmerstudio.core.model import Node
    from elmerstudio.ui.plots import draw_1d, evaluate_derived
    ev = Node("eval.global")
    ev.props["solnum"] = "all"
    ev.props["exprs"] = [{"expr": "abs(mf.ICoil_1)", "unit": "", "descr": ""},
                         {"expr": "imag(mf.ZCoil_1)", "unit": "", "descr": ""},
                         {"expr": "mf.LCoil_1", "unit": "", "descr": ""}]
    _cols, rows = evaluate_derived(ev, m, sol, [0, 1], None)
    assert len(rows) == 2 and rows[0][0] == pytest.approx(50.0) and rows[1][0] == pytest.approx(200.0)
    # 200 Hz has 4x the inductive reactance of 50 Hz and a smaller current amplitude
    assert rows[1][1] < rows[0][1]
    assert rows[0][2] == pytest.approx(2 * math.pi * 50.0 * L, rel=1e-2)
    assert rows[1][2] == pytest.approx(2 * math.pi * 200.0 * L, rel=1e-2)
    assert rows[1][2] / rows[0][2] == pytest.approx(4.0, rel=1e-2)
    assert rows[0][3] == pytest.approx(L, rel=1e-2) and rows[1][3] == pytest.approx(L, rel=1e-2)
    from matplotlib.figure import Figure
    ds = B.solution_dataset(m, m.studies()[0])
    pg = m.create("pg1d", m.results)
    pg.props["data"] = ds.tag
    gg = m.create("plot.globalgraph", pg)
    gg.props.update({"data": "fromparent", "expr": "imag(mf.ZCoil_1)", "reduce": "global"})
    fig = Figure()
    draw_1d(fig, pg, m, lambda _d, _s: (sol, 0, sol.scale), "all")
    line = fig.axes[0].lines[0]
    np.testing.assert_allclose(line.get_xdata(), [50.0, 200.0])
    np.testing.assert_allclose(line.get_ydata(), [rows[0][2], rows[1][2]], rtol=1e-6)

    # Zero-source Frequency Domain: Z, R, L are NaN (no division-by-zero crash, no invented value)
    mz, geoz, _c, _a = _series_circuit_model("study.freq", N=100, R_ext=10.0, V=0.0, freq=50.0, size="5")
    fz, _tmpz = _run_case(mz, elmer, "es_f0_")
    solz = Solution(fz)
    bind_results(mz, solz, geoz)
    assert float(solz.evaluate("abs(mf.ICoil_1)", 0)[0]) == pytest.approx(0.0, abs=1e-15)
    for expr in ("mf.ZCoil_1", "imag(mf.ZCoil_1)", "abs(mf.ZCoil_1)", "mf.RCoil_1", "mf.LCoil_1",
                 "mf.VCoil_1 / mf.ICoil_1"):
        assert math.isnan(float(solz.evaluate(expr, 0)[0])), expr


def _synthetic_solution(tmp_path, kind="study.stationary", meta_extra=None, scalars_cols=None, scalars_rows=None,
                        n_frames=1):
    """Build a minimal saved solution folder on disk without running Elmer (for unit tests)."""
    import json
    import os
    import pyvista as pv

    folder = tmp_path / f"sol_{kind}"
    res = folder / "results"
    res.mkdir(parents=True)
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    tri = np.array([[0, 1, 2]], dtype=np.int64)
    np.savez_compressed(folder / "mesh.npz", nodes=pts, sdim=2, scale=1.0, unit="m", order=1, bulk_1_2_0=tri)
    grid = pv.UnstructuredGrid(np.array([3, 0, 1, 2]), np.array([5], dtype=np.uint8), pts)
    grid.point_data["az"] = np.zeros(3, dtype=float)
    for k in range(1, n_frames + 1):
        grid.save(str(res / f"case_t{k:04d}.vtu"))
    meta = {"kind": kind, "physics": ["mf"], "axi": False}
    if meta_extra:
        meta.update(meta_extra)
    if scalars_cols is not None:
        meta["scalars"] = "scalars.dat"
        (res / "scalars.dat.names").write_text(
            "\n".join(f"  {j}: {name}" for j, name in enumerate(scalars_cols, 1)) + "\n", encoding="utf-8"
        )
        (res / "scalars.dat").write_text(
            "\n".join(" ".join(repr(float(x)) for x in row) for row in scalars_rows) + "\n", encoding="utf-8"
        )
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return Solution(str(folder))


def test_old_saved_solution_without_circuit_scalars_behaves_as_before(tmp_path):
    """An old saved solution (no scalars.dat, or scalars.dat without circuit columns) still loads mf.W_mag where
    present, exposes no mf.ICoil_* / cir.* variables, and raises ExprError on unknown circuit names."""
    from elmerstudio.core.units import ExprError

    sol_no_scalars = _synthetic_solution(tmp_path / "a", "study.stationary")
    avail = {a[0] for a in sol_no_scalars.available(0)}
    assert "mf.ICoil_1" not in avail and "mf.ZCoil_1" not in avail
    with pytest.raises(ExprError, match="Unknown symbol"):
        sol_no_scalars.evaluate("mf.ICoil_1", 0)

    sol_only_wmag = _synthetic_solution(
        tmp_path / "b", "study.stationary",
        scalars_cols=["res: magnetic field energy"], scalars_rows=[[0.0123]],
    )
    avail2 = {a[0] for a in sol_only_wmag.available(0)}
    assert "mf.W_mag" in avail2 and "mf.ICoil_1" not in avail2
    assert float(sol_only_wmag.evaluate("mf.W_mag", 0)[0]) == pytest.approx(0.0123)
    with pytest.raises(ExprError, match="Unknown symbol"):
        sol_only_wmag.evaluate("mf.ICoil_1", 0)


def test_circuit_zero_current_and_complex_operators_unit(tmp_path):
    """Pure-Python unit check of complex real/imag/abs/arg on coil results, zero-current NaN handling (first time
    step and zero frequency-domain current), and strict frame alignment (never repeating the last row)."""
    # Frequency domain: frame 0 has finite phasor, frame 1 has I = 0
    sol_f = _synthetic_solution(
        tmp_path / "freq", "study.freq", meta_extra={"freqs": [50.0, 200.0]}, n_frames=2,
        scalars_cols=["res: i_component(1) re", "res: i_component(1) im",
                      "res: v_component(1) re", "res: v_component(1) im", "res: r_component(1)"],
        scalars_rows=[[0.1, -0.05, 0.5, 0.25, 0.5], [0.0, 0.0, 0.0, 0.0, 0.5]],
    )
    Z0 = complex(0.5, 0.25) / complex(0.1, -0.05)
    assert float(sol_f.evaluate("real(mf.ZCoil_1)", 0)[0]) == pytest.approx(Z0.real)
    assert float(sol_f.evaluate("imag(mf.ZCoil_1)", 0)[0]) == pytest.approx(Z0.imag)
    assert float(sol_f.evaluate("abs(mf.ZCoil_1)", 0)[0]) == pytest.approx(abs(Z0))
    assert float(sol_f.evaluate("arg(mf.ZCoil_1)", 0)[0]) == pytest.approx(math.atan2(Z0.imag, Z0.real))
    assert float(sol_f.evaluate("mf.LCoil_1", 0)[0]) == pytest.approx(Z0.imag / (2 * math.pi * 50.0))
    # Frame 1 has zero current: Z, R, L and explicit V/I all give NaN, never crash
    for expr in ("mf.ZCoil_1", "real(mf.ZCoil_1)", "imag(mf.ZCoil_1)", "abs(mf.ZCoil_1)",
                 "mf.RCoil_1", "mf.LCoil_1", "mf.VCoil_1 / mf.ICoil_1"):
        assert math.isnan(float(sol_f.evaluate(expr, 1)[0])), expr

    # Time domain: frame 0 has I = 0 (first step), frame 1 has I = 0.2 A
    sol_t = _synthetic_solution(
        tmp_path / "time", "study.time", meta_extra={"times": [0.0, 1e-3]}, n_frames=2,
        scalars_cols=["res: i_component(1)", "res: v_component(1)", "res: r_component(1)"],
        scalars_rows=[[0.0, 1.0, 0.5], [0.2, 0.6, 0.5]],
    )
    assert float(sol_t.evaluate("mf.ICoil_1", 0)[0]) == pytest.approx(0.0)
    assert float(sol_t.evaluate("mf.ICoil_1", 1)[0]) == pytest.approx(0.2)
    assert float(sol_t.evaluate("mf.RCoil_1", 0)[0]) == pytest.approx(0.5)
    assert not math.isfinite(float(sol_t.evaluate("mf.VCoil_1 / mf.ICoil_1", 0)[0]))

    # Stationary with V != 0 and I = 0: ZCoil_1 is NaN (no crash, no invented value)
    sol_s0 = _synthetic_solution(
        tmp_path / "stat0", "study.stationary",
        scalars_cols=["res: i_component(1)", "res: v_component(1)", "res: r_component(1)"],
        scalars_rows=[[0.0, 1.0, 0.5]],
    )
    assert math.isnan(float(sol_s0.evaluate("mf.ZCoil_1", 0)[0]))
    assert float(sol_s0.evaluate("mf.RCoil_1", 0)[0]) == pytest.approx(0.5)

    # Mismatched scalars row count (1 row for 2 frames): frame 0 must NOT silently repeat the last row
    sol_bad = _synthetic_solution(
        tmp_path / "mismatch", "study.time", meta_extra={"times": [1e-3, 2e-3]}, n_frames=2,
        scalars_cols=["res: i_component(1)", "res: v_component(1)"],
        scalars_rows=[[0.5, 1.0]],
    )
    assert sol_bad.scalar("mf.ICoil_1", 0) is None
    assert sol_bad.scalar("mf.ICoil_1", 1) == pytest.approx(0.5)

    # Default Derived Values created by cir for stationary, time and freq studies
    for skind, want_expr in (("stationary", "mf.ZCoil_1"), ("time", "mf.ICoil_1"), ("freq", "mf.LCoil_1")):
        m = B.new_model("2D", ["mf", "cir"], "study.freq" if skind == "freq" else skind)
        B.add_feature(m, m.component.child("physics.mf"), "mf.coil", [1], type="stranded", N="10")
        B.default_plots(m, m.studies()[0], skind)
        dvals = m.results.child("results.derived").children
        coil_dv = next((n for n in dvals if n.label == "Coil Results (cir)"), None)
        assert coil_dv is not None, skind
        assert want_expr in [r["expr"] for r in coil_dv.props["exprs"]]


def test_reduce_and_eval_global_preserve_infinity_and_handle_all_nan():
    """_reduce (Global plot) and evaluate_derived (eval.global) must keep inf visible (not filter it out via
    isfinite), ignore single NaNs as nanmax/nanmin/nanmean do, and return NaN cleanly when all entries are NaN."""
    from types import SimpleNamespace
    from elmerstudio.core.model import Node
    from elmerstudio.ui.plots import _reduce, evaluate_derived

    cases = {
        "with_inf": (np.array([1.0, 2.0, np.inf]), {"max": np.inf, "min": 1.0, "avg": np.inf, "global": np.inf}),
        "with_nan": (np.array([1.0, 2.0, np.nan]), {"max": 2.0, "min": 1.0, "avg": 1.5, "global": 1.5}),
        "all_nan": (np.array([np.nan, np.nan]), {"max": np.nan, "min": np.nan, "avg": np.nan, "global": np.nan}),
    }

    def fake_sol(arr):
        return SimpleNamespace(
            kind="study.stationary", sdim=2, scale=1.0, meta={}, frames=[SimpleNamespace(value=0.0, label="")],
            evaluate=lambda _e, _fi: arr, describe=lambda e: (e, ""),
        )

    for tag, (arr, expected) in cases.items():
        sol = fake_sol(arr)
        for how, want in expected.items():
            f = Node("plot.globalgraph")
            f.props["reduce"] = how
            got = _reduce(f, sol, "x", 0, None)
            if math.isnan(want):
                assert math.isnan(got), f"{tag} reduce={how}: got {got}"
            elif math.isinf(want):
                assert math.isinf(got) and got > 0, f"{tag} reduce={how}: got {got}"
            else:
                assert got == pytest.approx(want), f"{tag} reduce={how}: got {got}"
        ev = Node("eval.global")
        ev.props["exprs"] = [{"expr": "x", "unit": "", "descr": ""}]
        _cols, rows = evaluate_derived(ev, None, sol, [0], None)
        got_ev = rows[0][0]
        want_ev = expected["global"]
        if math.isnan(want_ev):
            assert math.isnan(got_ev), f"{tag} eval.global: got {got_ev}"
        elif math.isinf(want_ev):
            assert math.isinf(got_ev) and got_ev > 0, f"{tag} eval.global: got {got_ev}"
        else:
            assert got_ev == pytest.approx(want_ev), f"{tag} eval.global: got {got_ev}"


def test_disabled_first_coil_puts_second_coil_label_in_meta_and_available(tmp_path):
    """When the first of two coils is disabled, Elmer numbers the remaining enabled coil as Component 1 (mf.ICoil_1);
    its node label ('Coil excitation 2') must appear in SIF metadata and in Solution.available() descriptions, while
    older solutions without coil_labels keep the fallback text."""
    m = B.new_model("2D", ["mf", "cir"], "stationary")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.2", h="0.2", x="-0.1", y="-0.1")
    m.create("geom.rectangle", comp.child("geometry"), index=1, w="0.02", h="0.02", x="-0.03", y="-0.01")
    m.create("geom.rectangle", comp.child("geometry"), index=2, w="0.02", h="0.02", x="0.01", y="-0.01")
    geo = build_geometry(m, display=False)
    c1 = geo.select("domain", xmin=-0.031, xmax=-0.009, ymin=-0.011, ymax=0.011)
    c2 = geo.select("domain", xmin=0.009, xmax=0.031, ymin=-0.011, ymax=0.011)
    B.add_material(m, "Copper", all_domains=True)
    mf = comp.child("physics.mf")
    coil1 = B.add_feature(m, mf, "mf.coil", c1, type="stranded", N="100", cross_section="4e-4[m^2]")
    coil2 = B.add_feature(m, mf, "mf.coil", c2, type="stranded", N="200", cross_section="4e-4[m^2]")
    coil1.enabled = False
    cir = comp.child("physics.cir")
    m.create("cir.resistor", cir, R="10[ohm]")
    B.add_feature(m, cir, "cir.vsource", c2, V0="1[V]")
    st = m.studies()[0]
    sif = build_sif(m, st, B.study_steps(st)[0], geo, 1)
    assert "__label__" not in sif.text
    assert sif.meta.get("coil_labels") == {"1": coil2.label}
    assert coil2.label == "Coil excitation 2"

    sol = _synthetic_solution(
        tmp_path / "labeled", "study.stationary", meta_extra={"coil_labels": sif.meta["coil_labels"]},
        scalars_cols=["res: i_component(1)", "res: v_component(1)", "res: r_component(1)"],
        scalars_rows=[[0.1, 0.2, 2.0]],
    )
    avail = {name: label for name, label, _u, _k in sol.available(0)}
    assert avail["mf.ICoil_1"] == "Coil 1 (Coil excitation 2) current"
    assert avail["mf.VCoil_1"] == "Coil 1 (Coil excitation 2) voltage (for 1 m of depth)"
    assert avail["mf.RCoil_1"] == "Coil 1 (Coil excitation 2) resistance (for 1 m of depth)"
    assert avail["mf.ZCoil_1"] == "Coil 1 (Coil excitation 2) impedance (for 1 m of depth)"
    assert sol.describe("mf.ICoil_1") == ("Coil 1 (Coil excitation 2) current", "A")

    # Older solution without coil_labels falls back to "Coil 1 ..."
    sol_old = _synthetic_solution(
        tmp_path / "legacy", "study.stationary",
        scalars_cols=["res: i_component(1)", "res: v_component(1)", "res: r_component(1)"],
        scalars_rows=[[0.1, 0.2, 2.0]],
    )
    avail_old = {name: label for name, label, _u, _k in sol_old.available(0)}
    assert avail_old["mf.ICoil_1"] == "Coil 1 current"
    assert avail_old["mf.VCoil_1"] == "Coil 1 voltage (for 1 m of depth)"


# ----------------------------------------------------------------------------------------------------------------
# Inductor and Capacitor in Electrical Circuit (series loop): closed forms, validation, SIF and Elmer checks.


def _rlc_closed_form(t, R, L, C, Vsrc, V0, I0):
    """Exact solution (vC(t), i(t)) of a series RLC loop driven by step voltage Vsrc with vC(0) = V0 and i(0) = I0.

    ODE: L C vC'' + R C vC' + vC = Vsrc, i = C vC'. Supports underdamped (alpha < w0) and overdamped (alpha > w0).
    """
    t_arr = np.asarray(t, dtype=float)
    alpha = R / (2.0 * L)
    w0_sq = 1.0 / (L * C)
    disc = alpha * alpha - w0_sq
    if disc < 0.0:
        wd = math.sqrt(-disc)
        A = V0 - Vsrc
        B = (I0 / C + alpha * A) / wd
        e = np.exp(-alpha * t_arr)
        vc = Vsrc + e * (A * np.cos(wd * t_arr) + B * np.sin(wd * t_arr))
        ic = C * e * ((-alpha * A + wd * B) * np.cos(wd * t_arr) - (alpha * B + wd * A) * np.sin(wd * t_arr))
        return vc, ic
    root = math.sqrt(disc)
    s1, s2 = -alpha + root, -alpha - root
    A = V0 - Vsrc
    c1 = (I0 / C - s2 * A) / (s1 - s2)
    c2 = A - c1
    e1, e2 = np.exp(s1 * t_arr), np.exp(s2 * t_arr)
    vc = Vsrc + c1 * e1 + c2 * e2
    ic = C * (c1 * s1 * e1 + c2 * s2 * e2)
    return vc, ic


def test_rlc_closed_form_satisfies_ode_and_ics():
    """Self-check of the underdamped and overdamped series RLC closed forms against the ODE and initial conditions."""
    cases = [
        (4.0, 0.01, 1e-4, 1.0, 2.0, 0.5),
        (30.0, 0.01, 1e-4, 5.0, -1.0, 0.2),
    ]
    dt = 1e-7
    for R, L, C, Vsrc, V0, I0 in cases:
        vc0, i0 = _rlc_closed_form(0.0, R, L, C, Vsrc, V0, I0)
        assert float(vc0) == pytest.approx(V0, abs=1e-12)
        assert float(i0) == pytest.approx(I0, abs=1e-12)
        for t0 in (3e-4, 1.5e-3, 4e-3):
            vc_m, _ = _rlc_closed_form(t0 - dt, R, L, C, Vsrc, V0, I0)
            vc_0, i_0 = _rlc_closed_form(t0, R, L, C, Vsrc, V0, I0)
            vc_p, _ = _rlc_closed_form(t0 + dt, R, L, C, Vsrc, V0, I0)
            dvc = float(vc_p - vc_m) / (2.0 * dt)
            d2vc = float(vc_p - 2.0 * vc_0 + vc_m) / (dt * dt)
            assert float(i_0) == pytest.approx(C * dvc, rel=1e-5)
            lhs = L * C * d2vc + R * C * dvc + float(vc_0)
            assert lhs == pytest.approx(Vsrc, abs=1e-3 * max(1.0, abs(Vsrc), abs(V0)))


def _layout_A(text):
    """Nonzero entries of the circuit matrix A written in a SIF: {(row, col): value}."""
    return {(int(r), int(c)): float(v) for r, c, v in re.findall(r"\$ C\.1\.A\((\d+),(\d+)\) = (\S+)", text)}


def test_circuit_inductor_and_capacitor_features_menu_icons_and_sif():
    """cir.inductor and cir.capacitor are offered in the add menu, use existing icons, emit C.1.A / C.1.B with
    Elmer's sign convention (A*dx/dt + B*x = f), shift V0 and I0 in Time Dependent only, and skip disabled elements."""
    from elmerstudio.core.model import REGISTRY, node_type
    from elmerstudio.ui.icons import SVG

    m0 = B.new_model("2D", ["mf", "cir"], "time")
    kids = node_type("physics.cir").children(m0.component.child("physics.cir"))
    assert "cir.inductor" in kids and "cir.capacitor" in kids
    for kind in ("cir.inductor", "cir.capacitor"):
        assert REGISTRY[kind].icon in SVG

    def build_rlc_sif(study_kind, v0_1="2[V]", v0_2="0[V]", i0="0.5[A]", second_cap=False, disable_extra=False):
        m = B.new_model("2D", ["mf", "cir"], study_kind)
        comp = m.component
        m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.05")
        geo = build_geometry(m, display=False)
        dom = list(geo.select("domain"))
        B.add_material(m, "Copper", all_domains=True)
        B.add_feature(m, comp.child("physics.mf"), "mf.coil", dom, type="stranded", N="10", cross_section="1e-4")
        cir = comp.child("physics.cir")
        m.create("cir.resistor", cir, R="4[ohm]")
        m.create("cir.inductor", cir, L="10[mH]", I0=i0)
        m.create("cir.capacitor", cir, C="100[uF]", V0=v0_1)
        if second_cap:
            m.create("cir.capacitor", cir, C="200[uF]", V0=v0_2)
        if disable_extra:
            d_ind = m.create("cir.inductor", cir, L="50[mH]", I0="9[A]")
            d_ind.enabled = False
            d_cap = m.create("cir.capacitor", cir, C="50[uF]", V0="9[V]")
            d_cap.enabled = False
        B.add_feature(m, cir, "cir.vsource", dom, V0="1[V]")
        st = m.studies()[0]
        step = B.study_steps(st)[0]
        if study_kind == "time":
            step.props["times"] = "range(0,1e-4,1e-3)"
        elif study_kind == "study.freq":
            step.props["freqs"] = "100"
        return build_sif(m, st, step, geo, 10)

    # Time Dependent: A(7,6)=L, B(7,7)=-1; A(9,9)=C, B(9,8)=-1; KVL shift + inductor I0 shift + meta offsets
    sif_t = build_rlc_sif("time", disable_extra=True)
    lay_a = _layout_A(sif_t.text)
    lay_b = _layout(sif_t.text)
    assert lay_a == {(7, 6): pytest.approx(0.01), (9, 9): pytest.approx(1e-4)}
    assert lay_b[(7, 7)] == -1.0 and lay_b[(9, 8)] == -1.0
    assert "$ C.1.variables = 10" in sif_t.text
    assert '$ C.1.source.2 = "cir_kvl_shift"' in sif_t.text
    assert "cir_kvl_shift = Real -2.0" in sif_t.text
    assert '$ C.1.source.7 = "cir_i0_inductor1"' in sif_t.text
    assert "cir_i0_inductor1 = Real 0.5" in sif_t.text
    assert sif_t.meta.get("circuit_offsets") == {"i_inductor1": 0.5, "v_capacitor1": 2.0}

    # Two capacitors with opposite V0 (+2 V and -2 V): sum is 0 so no KVL shift, but both individual offsets kept
    sif_opp = build_rlc_sif("time", v0_1="2[V]", v0_2="-2[V]", i0="0[A]", second_cap=True)
    assert "cir_kvl_shift" not in sif_opp.text
    assert sif_opp.meta.get("circuit_offsets") == {"v_capacitor1": 2.0, "v_capacitor2": -2.0}

    # Stationary and Frequency Domain ignore V0/I0 shifts and emit no circuit_offsets
    for kind in ("stationary", "study.freq"):
        sif = build_rlc_sif(kind)
        assert "cir_kvl_shift" not in sif.text and "cir_i0_" not in sif.text
        assert "circuit_offsets" not in sif.meta


def test_circuit_validation_refuses_invalid_elements_and_configurations():
    """Refuse circuits Elmer cannot run or that have no physical meaning: no coil, L<=0, C<=0, R<0, current source
    with capacitor in Stationary, two capacitors in series in Stationary, and unequal I0 on series inductors."""
    def make(study_kind, with_coil=True, with_mf=True, source="cir.vsource", elems=()):
        m = B.new_model("2D", ["mf", "cir"] if with_mf else ["cir"], study_kind)
        comp = m.component
        m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.05")
        geo = build_geometry(m, display=False)
        dom = list(geo.select("domain"))
        if with_mf:
            B.add_material(m, "Copper", all_domains=True)
            if with_coil:
                B.add_feature(m, comp.child("physics.mf"), "mf.coil", dom, type="stranded", N="10",
                              cross_section="1e-4")
        cir = comp.child("physics.cir")
        for kind, kw in elems:
            m.create(kind, cir, **kw)
        if source == "cir.vsource":
            B.add_feature(m, cir, "cir.vsource", dom, V0="1[V]")
        elif source == "cir.isource":
            B.add_feature(m, cir, "cir.isource", dom, I0="1[A]")
        st = m.studies()[0]
        step = B.study_steps(st)[0]
        if study_kind == "time":
            step.props["times"] = "range(0,1e-4,1e-3)"
        return build_sif(m, st, step, geo, 10)

    # No coil (with mf and without mf)
    with pytest.raises(ValueError, match="(?i)coil"):
        make("time", with_coil=False, with_mf=True, elems=[("cir.resistor", {"R": "10"})])
    with pytest.raises(ValueError, match="(?i)coil"):
        make("time", with_coil=False, with_mf=False, elems=[("cir.resistor", {"R": "10"})])

    # Zero or negative L, C; negative R (R == 0 is allowed as an ideal short)
    for bad in ("0", "-1[mH]"):
        with pytest.raises(ValueError, match="(?i)inductance"):
            make("time", elems=[("cir.inductor", {"L": bad})])
    for bad in ("0", "-1[uF]"):
        with pytest.raises(ValueError, match="(?i)capacitance"):
            make("time", elems=[("cir.capacitor", {"C": bad})])
    with pytest.raises(ValueError, match="(?i)resistance"):
        make("stationary", elems=[("cir.resistor", {"R": "-5[ohm]"})])
    assert "$ C.1.B(5,4) = -0.0" in make("stationary", elems=[("cir.resistor", {"R": "0[ohm]"})]).text

    # Stationary: current source + capacitor refused; two capacitors in series refused
    with pytest.raises(ValueError, match="(?i)stationary|open circuit|current source"):
        make("stationary", source="cir.isource", elems=[("cir.capacitor", {"C": "1[uF]"})])
    with pytest.raises(ValueError, match="(?i)capacitor|stationary|voltage split"):
        make("stationary", elems=[("cir.capacitor", {"C": "1[uF]"}), ("cir.capacitor", {"C": "2[uF]"})])

    # Time Dependent: two inductors in series with different I0 refused; same I0 accepted
    with pytest.raises(ValueError, match="(?i)initial current"):
        make("time", elems=[("cir.inductor", {"L": "1[mH]", "I0": "0.5[A]"}),
                            ("cir.inductor", {"L": "2[mH]", "I0": "0.2[A]"})])
    sif_same = make("time", elems=[("cir.inductor", {"L": "1[mH]", "I0": "0.5[A]"}),
                                   ("cir.inductor", {"L": "2[mH]", "I0": "0.5[A]"})])
    assert sif_same.meta.get("circuit_offsets") == {"i_inductor1": 0.5, "i_inductor2": 0.5}


def test_circuit_offsets_applied_in_solution_and_kirchhoff_sum(tmp_path):
    """Solution._circuit_scalars applies meta['circuit_offsets'] in Time Dependent so shifted capacitor voltages
    and inductor currents report physical values and satisfy Kirchhoff's sum at every frame."""
    sol = _synthetic_solution(
        tmp_path / "t_off", "study.time",
        meta_extra={"times": [1e-4, 2e-4], "circuit_offsets": {"v_capacitor1": 2.0, "i_inductor1": 0.5}},
        n_frames=2,
        scalars_cols=["res: v_vsource1", "res: i_vsource1", "res: v_resistor1", "res: i_resistor1",
                      "res: v_inductor1", "res: i_inductor1", "res: v_capacitor1", "res: i_capacitor1"],
        scalars_rows=[[1.0, 0.45, 1.8, 0.45, -3.2, -0.05, 0.4, 0.45],
                      [1.0, 0.35, 1.4, 0.35, -3.1, -0.15, 0.7, 0.35]],
    )
    assert float(sol.evaluate("cir.capacitor1_v", 0)[0]) == pytest.approx(2.4)
    assert float(sol.evaluate("cir.capacitor1_v", 1)[0]) == pytest.approx(2.7)
    assert float(sol.evaluate("cir.inductor1_i", 0)[0]) == pytest.approx(0.45)
    assert float(sol.evaluate("cir.inductor1_i", 1)[0]) == pytest.approx(0.35)
    for fi in (0, 1):
        kvl = float(sol.evaluate(
            "-cir.vsource1_v + cir.resistor1_v + cir.inductor1_v + cir.capacitor1_v", fi
        )[0])
        assert kvl == pytest.approx(0.0, abs=1e-12)


def _check_rlc_stationary_inductor_wire_and_capacitor_open(elmer):
    """Stationary: two inductors in series act as wires (V_L = 0, I = V/(R_ext + R_coil)); a capacitor acts as an
    open circuit (I = 0, V_C = V_src, V_R = 0, V_coil = 0)."""
    N, R_ext, V = 100, 10.0, 2.0
    R_coil = N**2 / (SIGMA_CU * COIL_W**2)

    # 1. Two inductors in series: wire behavior
    m_l, geo_l, _c, _a = _series_circuit_model("stationary", N=N, R_ext=R_ext, V=V, size="5")
    cir_l = m_l.component.child("physics.cir")
    m_l.create("cir.inductor", cir_l, L="5[mH]", I0="1[A]")
    m_l.create("cir.inductor", cir_l, L="15[mH]", I0="0[A]")
    f_l, _t = _run_case(m_l, elmer, "es_stat_l_")
    sol_l = Solution(f_l)
    bind_results(m_l, sol_l, geo_l)
    I_want = V / (R_ext + R_coil)
    assert float(sol_l.evaluate("mf.ICoil_1", 0)[0]) == pytest.approx(I_want, rel=1e-4)
    assert float(sol_l.evaluate("cir.inductor1_i", 0)[0]) == pytest.approx(I_want, rel=1e-4)
    assert float(sol_l.evaluate("cir.inductor2_i", 0)[0]) == pytest.approx(I_want, rel=1e-4)
    assert float(sol_l.evaluate("cir.inductor1_v", 0)[0]) == pytest.approx(0.0, abs=1e-12)
    assert float(sol_l.evaluate("cir.inductor2_v", 0)[0]) == pytest.approx(0.0, abs=1e-12)
    kvl_l = float(sol_l.evaluate(
        "-cir.vsource1_v + mf.VCoil_1 + cir.resistor1_v + cir.inductor1_v + cir.inductor2_v", 0
    )[0])
    assert kvl_l == pytest.approx(0.0, abs=1e-10)

    # 2. Capacitor in series: open circuit (I = 0, V_C = V_src)
    m_c, geo_c, _c, _a = _series_circuit_model("stationary", N=N, R_ext=R_ext, V=V, size="5")
    m_c.create("cir.capacitor", m_c.component.child("physics.cir"), C="10[uF]", V0="0.5[V]")
    f_c, _t = _run_case(m_c, elmer, "es_stat_c_")
    sol_c = Solution(f_c)
    bind_results(m_c, sol_c, geo_c)
    assert float(sol_c.evaluate("mf.ICoil_1", 0)[0]) == pytest.approx(0.0, abs=1e-12)
    assert float(sol_c.evaluate("cir.capacitor1_i", 0)[0]) == pytest.approx(0.0, abs=1e-12)
    assert float(sol_c.evaluate("cir.capacitor1_v", 0)[0]) == pytest.approx(V, rel=1e-9)
    assert float(sol_c.evaluate("cir.resistor1_v", 0)[0]) == pytest.approx(0.0, abs=1e-12)
    assert float(sol_c.evaluate("mf.VCoil_1", 0)[0]) == pytest.approx(0.0, abs=1e-12)
    kvl_c = float(sol_c.evaluate(
        "-cir.vsource1_v + mf.VCoil_1 + cir.resistor1_v + cir.capacitor1_v", 0
    )[0])
    assert kvl_c == pytest.approx(0.0, abs=1e-10)


def _check_rlc_harmonic_resonance_with_coil(elmer, L_coil):
    """Frequency Domain series RLC resonance with a real 100-turn coil in the loop so L_coil (~4.6 mH) contributes
    almost half of L_tot = L_ext + L_coil (~9.6 mH). Checks impedance below, at and above resonance f0 =
    1/(2*pi*sqrt(L_tot*C)), KVL at every frequency, disabled elements ignored, and two-L/two-C in scrambled order."""
    N, R_ext, V = 100, 5.0, 1.0
    L_ext, C = 5e-3, 10e-6
    R_coil = N**2 / (SIGMA_CU * COIL_W**2)
    R_tot = R_ext + R_coil
    L_tot = L_ext + L_coil
    f0 = 1.0 / (2.0 * math.pi * math.sqrt(L_tot * C))
    freqs = [0.7 * f0, f0, 1.4 * f0]

    m, geo, _c, _a = _series_circuit_model("study.freq", N=N, R_ext=R_ext, V=V, freq=f0)
    cir = m.component.child("physics.cir")
    m.create("cir.inductor", cir, L=f"{L_ext}[H]")
    m.create("cir.capacitor", cir, C=f"{C}[F]")
    d_l = m.create("cir.inductor", cir, L="50[mH]")
    d_l.enabled = False
    d_c = m.create("cir.capacitor", cir, C="1[uF]")
    d_c.enabled = False
    B.study_steps(m.studies()[0])[0].props["freqs"] = ", ".join(f"{f:.6f}" for f in freqs)
    folder, _tmp = _run_case(m, elmer, "es_rlc_res_")
    sol = Solution(folder)
    bind_results(m, sol, geo)
    assert len(sol.frames) == 3

    mags = []
    for fi, f in enumerate(freqs):
        w = 2.0 * math.pi * f
        Z_want = complex(R_tot, w * L_tot - 1.0 / (w * C))
        I_want = V / Z_want
        i_re = float(sol.evaluate("real(cir.vsource1_i)", fi)[0])
        i_im = float(sol.evaluate("imag(cir.vsource1_i)", fi)[0])
        I_got = complex(i_re, i_im)
        Z_got = V / I_got
        mags.append(abs(I_got))
        assert Z_got.real == pytest.approx(Z_want.real, rel=1e-3)
        assert abs(Z_got.imag - Z_want.imag) < 0.015 * w * L_tot
        assert abs(I_got) == pytest.approx(abs(I_want), rel=1.5e-2)
        # KVL complex sum
        kvl_expr = "-cir.vsource1_v + mf.VCoil_1 + cir.resistor1_v + cir.inductor1_v + cir.capacitor1_v"
        assert float(sol.evaluate(f"real({kvl_expr})", fi)[0]) == pytest.approx(0.0, abs=1e-9)
        assert float(sol.evaluate(f"imag({kvl_expr})", fi)[0]) == pytest.approx(0.0, abs=1e-9)

    # Current peaks at resonance and total reactance flips sign from capacitive (<0) to inductive (>0)
    assert mags[1] > mags[0] and mags[1] > mags[2]
    z_lo = V / complex(float(sol.evaluate("real(cir.vsource1_i)", 0)[0]),
                       float(sol.evaluate("imag(cir.vsource1_i)", 0)[0]))
    z_hi = V / complex(float(sol.evaluate("real(cir.vsource1_i)", 2)[0]),
                       float(sol.evaluate("imag(cir.vsource1_i)", 2)[0]))
    assert z_lo.imag < 0.0 and z_hi.imag > 0.0

    # Two inductors (2 mH + 3 mH = 5 mH) and two capacitors (20 uF + 20 uF in series = 10 uF) in scrambled order
    m2, geo2, coil2, _a2 = _series_circuit_model("study.freq", N=N, R_ext=R_ext, V=V, freq=f0, with_resistor=False)
    cir2 = m2.component.child("physics.cir")
    cir2.children.clear()
    m2.create("cir.capacitor", cir2, C="20[uF]")
    m2.create("cir.inductor", cir2, L="3[mH]")
    m2.create("cir.resistor", cir2, R=f"{R_ext}[ohm]")
    m2.create("cir.capacitor", cir2, C="20[uF]")
    B.add_feature(m2, cir2, "cir.vsource", coil2, V0=f"{V}[V]", phase="0")
    m2.create("cir.inductor", cir2, L="2[mH]")
    f2, _t2 = _run_case(m2, elmer, "es_rlc_res2_")
    sol2 = Solution(f2)
    bind_results(m2, sol2, geo2)
    assert float(sol2.evaluate("abs(cir.vsource1_i)", 0)[0]) == pytest.approx(mags[1], rel=1e-4)


def _check_rlc_transient_underdamped_overdamped_and_convergence(elmer):
    """Time Dependent series RLC with nonzero initial capacitor voltage V0 and inductor current I0:
    1. Underdamped step response at two step sizes chosen from period T_d (first-order Backward Euler error drops ~2x
       on step halving, first saved time already matches closed form, and KVL holds at every saved time).
    2. Overdamped step response with negative V0 and nonzero I0.
    3. Two inductors and two capacitors in series in scrambled order plus a disabled element."""
    def run_rlc(R, L_list, C_list, Vsrc, times_str, substeps, prefix, scramble=False):
        # 1-turn coil on coarse mesh: R_coil = 4.17e-5 ohm, L_coil ~ 5e-7 H (< 5e-5 of R and L)
        m, geo, coil, _air = _series_circuit_model("time", N=1, R_ext=R, V=Vsrc, with_resistor=not scramble, size="9")
        cir = m.component.child("physics.cir")
        if scramble:
            cir.children.clear()
            m.create("cir.capacitor", cir, C=f"{C_list[1][0]}[F]", V0=f"{C_list[1][1]}[V]")
            m.create("cir.inductor", cir, L=f"{L_list[1][0]}[H]", I0=f"{L_list[1][1]}[A]")
            m.create("cir.resistor", cir, R=f"{R}[ohm]")
            d_c = m.create("cir.capacitor", cir, C="1[uF]", V0="99[V]")
            d_c.enabled = False
            m.create("cir.capacitor", cir, C=f"{C_list[0][0]}[F]", V0=f"{C_list[0][1]}[V]")
            B.add_feature(m, cir, "cir.vsource", coil, V0=f"{Vsrc}[V]", phase="0")
            m.create("cir.inductor", cir, L=f"{L_list[0][0]}[H]", I0=f"{L_list[0][1]}[A]")
        else:
            for lval, i0 in L_list:
                m.create("cir.inductor", cir, L=f"{lval}[H]", I0=f"{i0}[A]")
            for cval, v0 in C_list:
                m.create("cir.capacitor", cir, C=f"{cval}[F]", V0=f"{v0}[V]")
        step = B.study_steps(m.studies()[0])[0]
        step.props["times"] = times_str
        step.props["substeps"] = substeps
        step.props["bdf"] = "2"
        folder, _tmp = _run_case(m, elmer, prefix)
        sol = Solution(folder)
        bind_results(m, sol, geo)
        return sol

    # 1. Underdamped: R=4, L=10 mH, C=100 uF, Vsrc=1 V, V0=2 V, I0=0.5 A.
    #    Elmer's CircuitsAndDynamics integrates C.1.A * dx/dt at first order (Backward Euler) even when Simulation
    #    sets BDF Order = 2, so the step size is chosen from the damped period Td (Td/192 and Td/384) and halving dt
    #    cuts the error by ~2x (first-order convergence).
    R, L, C, Vsrc, V0, I0 = 4.0, 0.01, 1e-4, 1.0, 2.0, 0.5
    alpha = R / (2.0 * L)
    wd = math.sqrt(1.0 / (L * C) - alpha * alpha)
    Td = 2.0 * math.pi / wd
    t_str = f"range(0,{Td / 16:.12g},{Td:.12g})"

    sol_c = run_rlc(R, [(L, I0)], [(C, V0)], Vsrc, t_str, substeps=12, prefix="es_rlc_uc_")
    sol_f = run_rlc(R, [(L, I0)], [(C, V0)], Vsrc, t_str, substeps=24, prefix="es_rlc_uf_")
    assert len(sol_c.frames) == 16 and len(sol_f.frames) == 16

    def measure_series(sol):
        ts = np.array([fr.value for fr in sol.frames])
        vc_ex, i_ex = _rlc_closed_form(ts, R, L, C, Vsrc, V0, I0)
        vc_got = np.array([float(sol.evaluate("cir.capacitor1_v", k)[0]) for k in range(len(ts))])
        i_got = np.array([float(sol.evaluate("cir.inductor1_i", k)[0]) for k in range(len(ts))])
        kvl_expr = "-cir.vsource1_v + mf.VCoil_1 + cir.resistor1_v + cir.inductor1_v + cir.capacitor1_v"
        kvl = np.array([float(sol.evaluate(kvl_expr, k)[0]) for k in range(len(ts))])
        isrc = np.array([float(sol.evaluate("cir.vsource1_i", k)[0]) for k in range(len(ts))])
        return ts, vc_got, i_got, vc_ex, i_ex, kvl, isrc

    _tc, vcc, ic, vce, ie, kvlc, isrcc = measure_series(sol_c)
    _tf, vcf, if_, vfe, ife, kvlf, isrcf = measure_series(sol_f)
    v_scale = float(np.max(np.abs(vfe)))
    i_scale = float(np.max(np.abs(ife)))
    ev_c, ev_f = float(np.max(np.abs(vcc - vce))) / v_scale, float(np.max(np.abs(vcf - vfe))) / v_scale
    ei_c, ei_f = float(np.max(np.abs(ic - ie))) / i_scale, float(np.max(np.abs(if_ - ife))) / i_scale

    # First saved time matches closed form; fine error < 2.5 %; halving dt cuts error by at least first-order (> 1.85x;
    # Elmer 9.0/26.2.1 integrate circuits at 1st order ~2x, newer development builds at 2nd order ~3.5-4x)
    assert abs(vcf[0] - vfe[0]) / v_scale < 0.005
    assert abs(if_[0] - ife[0]) / i_scale < 0.005
    assert ev_f < 0.02 and ei_f < 0.025
    assert ev_c / ev_f > 1.85 and ei_c / ei_f > 1.85
    # KVL and KCL hold at every saved time (including frame 0)
    assert float(np.max(np.abs(kvlc))) < 1e-9 and float(np.max(np.abs(kvlf))) < 1e-9
    assert float(np.max(np.abs(isrcc - ic))) < 1e-9 and float(np.max(np.abs(isrcf - if_))) < 1e-9

    # 2. Overdamped: R=30, L=10 mH, C=100 uF, Vsrc=5 V, V0=-1 V, I0=0.2 A
    Ro, Lo, Co, Vo_s, Vo_0, Io_0 = 30.0, 0.01, 1e-4, 5.0, -1.0, 0.2
    sol_o = run_rlc(Ro, [(Lo, Io_0)], [(Co, Vo_0)], Vo_s, "range(0,2.5e-4,2.5e-3)", substeps=8, prefix="es_rlc_od_")
    to = np.array([fr.value for fr in sol_o.frames])
    vco_ex, io_ex = _rlc_closed_form(to, Ro, Lo, Co, Vo_s, Vo_0, Io_0)
    vco_got = np.array([float(sol_o.evaluate("cir.capacitor1_v", k)[0]) for k in range(len(to))])
    io_got = np.array([float(sol_o.evaluate("cir.inductor1_i", k)[0]) for k in range(len(to))])
    kvl_o = np.array([
        float(sol_o.evaluate(
            "-cir.vsource1_v + mf.VCoil_1 + cir.resistor1_v + cir.inductor1_v + cir.capacitor1_v", k
        )[0])
        for k in range(len(to))
    ])
    assert abs(vco_got[0] - vco_ex[0]) / np.max(np.abs(vco_ex)) < 0.01
    assert abs(io_got[0] - io_ex[0]) / np.max(np.abs(io_ex)) < 0.01
    assert float(np.max(np.abs(vco_got - vco_ex))) / np.max(np.abs(vco_ex)) < 0.01
    assert float(np.max(np.abs(io_got - io_ex))) / np.max(np.abs(io_ex)) < 0.01
    assert float(np.max(np.abs(kvl_o))) < 1e-9

    # 3. Two inductors (4 mH + 6 mH = 10 mH, both I0=0.5 A) and two capacitors (200 uF + 200 uF -> 100 uF,
    #    V0_1=1.5 V, V0_2=0.5 V) in scrambled order plus a disabled capacitor (capacitor2) -> identical total current
    #    and sum vC (enabled capacitors are capacitor1 and capacitor3)
    sol_2 = run_rlc(R, [(0.004, I0), (0.006, I0)], [(2e-4, 1.5), (2e-4, 0.5)],
                    Vsrc, t_str, substeps=12, prefix="es_rlc_u2_", scramble=True)
    avail2 = {a[0] for a in sol_2.available(0)}
    assert "cir.capacitor2_v" not in avail2 and {"cir.capacitor1_v", "cir.capacitor3_v"} <= avail2
    for k in range(len(sol_2.frames)):
        assert float(sol_2.evaluate("cir.vsource1_i", k)[0]) == pytest.approx(ic[k], rel=1e-5, abs=1e-6)
        vc_sum = float(sol_2.evaluate("cir.capacitor1_v + cir.capacitor3_v", k)[0])
        assert vc_sum == pytest.approx(vcc[k], rel=1e-5, abs=1e-6)
        kvl2 = float(sol_2.evaluate(
            "-cir.vsource1_v + mf.VCoil_1 + cir.resistor1_v + cir.inductor1_v + cir.inductor2_v"
            " + cir.capacitor1_v + cir.capacitor3_v", k
        )[0])
        assert kvl2 == pytest.approx(0.0, abs=1e-9)


# ----------------------------------------------------------------------------------------------------------------
# M3 correction (I0 with Current Source / Voltage Source warning) and M4 (parallel branches, multiple sources).


def test_m3_correction_i0_with_isource_refused_and_vsource_warns():
    """Time Dependent series loop: I0 != I_src with a Current Source is refused with both values in the message;
    nonzero I0 with a Voltage Source and a coil proceeds with a warning in ctx.warnings / meta['warnings']."""
    def build(source, src_val, i0_val):
        m = B.new_model("2D", ["mf", "cir"], "time")
        comp = m.component
        m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.05")
        geo = build_geometry(m, display=False)
        dom = list(geo.select("domain"))
        B.add_material(m, "Copper", all_domains=True)
        B.add_feature(m, comp.child("physics.mf"), "mf.coil", dom, type="stranded", N="10", cross_section="1e-4")
        cir = comp.child("physics.cir")
        m.create("cir.inductor", cir, L="5[mH]", I0=i0_val)
        if source == "cir.isource":
            B.add_feature(m, cir, "cir.isource", dom, I0=src_val)
        else:
            B.add_feature(m, cir, "cir.vsource", dom, V0=src_val)
        st = m.studies()[0]
        step = B.study_steps(st)[0]
        step.props["times"] = "range(0,1e-4,5e-4)"
        return build_sif(m, st, step, geo, 10)

    # Current source 2 A vs inductor I0 = 0.5 A -> refused with both values in the message
    with pytest.raises(ValueError) as exc_info:
        build("cir.isource", "2[A]", "0.5[A]")
    msg = str(exc_info.value)
    assert "0.5" in msg and "2" in msg

    # Matching current source 2 A and inductor I0 = 2 A -> accepted
    sif_match = build("cir.isource", "2[A]", "2[A]")
    assert sif_match.meta.get("circuit_offsets") == {"i_inductor1": 2.0}

    # Voltage source + nonzero I0 + coil -> runs with a clear warning about Az = 0 and coil inductance share
    sif_warn = build("cir.vsource", "1[V]", "0.5[A]")
    warns = sif_warn.meta.get("warnings") or []
    assert any("0.5" in w and "coil" in w.lower() and "inductance" in w.lower() for w in warns), warns

    # Negative control: Voltage source + I0 = 0 -> no coil-I0 warning
    sif_ok = build("cir.vsource", "1[V]", "0[A]")
    warns_ok = sif_ok.meta.get("warnings") or []
    assert not any("initial current" in w.lower() for w in warns_ok), warns_ok


def test_network_nodes_settings_partial_refusal_and_old_saved_model():
    """Node p and Node n live in section 'Electrical Circuit' on mf.coil and every cir.* element; mixing blank and
    filled nodes refuses and names the blank elements; an old saved model without p/n opens with identical SIF."""
    from elmerstudio.core.model import REGISTRY, Model

    for kind in ("mf.coil", "cir.resistor", "cir.inductor", "cir.capacitor", "cir.vsource", "cir.isource"):
        props = {p.key: p for p in REGISTRY[kind].props}
        assert "p" in props and "n" in props, kind
        assert props["p"].label == "Node p:" and props["n"].label == "Node n:"
        assert props["p"].section == "Electrical Circuit" and props["n"].section == "Electrical Circuit"
        assert props["p"].default == "" and props["n"].default == ""
    for src_kind in ("cir.vsource", "cir.isource"):
        desc = (REGISTRY[src_kind].description or "").lower()
        assert "leaves" in desc and "node p" in desc, src_kind

    # Partial nodes filled -> refuse and name the blank elements
    m = B.new_model("2D", ["mf", "cir"], "stationary")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h="0.05")
    geo = build_geometry(m, display=False)
    dom = list(geo.select("domain"))
    B.add_material(m, "Copper", all_domains=True)
    coil = B.add_feature(m, comp.child("physics.mf"), "mf.coil", dom, type="stranded", N="10", cross_section="1e-4")
    cir = comp.child("physics.cir")
    res = m.create("cir.resistor", cir, R="10[ohm]")
    B.add_feature(m, cir, "cir.vsource", dom, V0="1[V]", p="1", n="0")
    st = m.studies()[0]
    with pytest.raises(ValueError) as exc_info:
        build_sif(m, st, B.study_steps(st)[0], geo, 10)
    err = str(exc_info.value)
    assert coil.label in err and res.label in err, err

    # Old saved model (no p/n keys in props) opens and gives the exact same SIF byte-for-byte across all study types
    for kind in ("stationary", "time", "study.freq"):
        m_new = B.new_model("2D", ["mf", "cir"], kind)
        c = m_new.component
        m_new.create("geom.rectangle", c.child("geometry"), index=0, w="0.1", h="0.05")
        g = build_geometry(m_new, display=False)
        d = list(g.select("domain"))
        B.add_material(m_new, "Copper", all_domains=True)
        B.add_feature(m_new, c.child("physics.mf"), "mf.coil", d, type="stranded", N="100", cross_section="1e-4")
        cir_n = c.child("physics.cir")
        m_new.create("cir.resistor", cir_n, R="10[ohm]")
        B.add_feature(m_new, cir_n, "cir.vsource", d, V0="1[V]")
        step_n = B.study_steps(m_new.studies()[0])[0]
        if kind == "time":
            step_n.props["times"] = "range(0,1e-4,1e-3)"
        elif kind == "study.freq":
            step_n.props["freqs"] = "50"
        sif_new = build_sif(m_new, m_new.studies()[0], step_n, g, 10).text

        raw = m_new.to_dict()
        def _strip_pn(node_dict):
            pr = node_dict.get("props")
            if isinstance(pr, dict):
                pr.pop("p", None)
                pr.pop("n", None)
            for ch in node_dict.get("children", []):
                _strip_pn(ch)
        _strip_pn(raw["root"])
        m_old = Model.from_dict(raw)
        g_old = build_geometry(m_old, display=False)
        st_old = m_old.studies()[0]
        sif_old = build_sif(m_old, st_old, B.study_steps(st_old)[0], g_old, 10).text
        assert sif_old == sif_new, kind


def test_network_topology_and_initial_value_refusals():
    """Refuse every ill-posed network before running: equal nodes, no ground, 1-connection node, ungrounded part,
    V-source loop, DC V-source/inductor loop, I-source cut, DC I-source/capacitor cut, and conflicting V0/I0."""
    def build_net(study_kind, coils_pn, elems):
        m = B.new_model("2D", ["mf", "cir"], study_kind)
        comp = m.component
        m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.2", h="0.2", x="-0.1", y="-0.1")
        for idx in range(len(coils_pn)):
            m.create("geom.rectangle", comp.child("geometry"), index=idx + 1,
                     w="0.02", h="0.02", x=str(-0.04 + 0.05 * idx), y="-0.01")
        geo = build_geometry(m, display=False)
        doms = list(geo.select("domain"))
        B.add_material(m, "Copper", all_domains=True)
        for idx, (cp, cn) in enumerate(coils_pn):
            B.add_feature(m, comp.child("physics.mf"), "mf.coil", [doms[idx]],
                          type="stranded", N="10", cross_section="4e-4", p=cp, n=cn)
        cir = comp.child("physics.cir")
        for kind, kw in elems:
            if kind in ("cir.vsource", "cir.isource"):
                B.add_feature(m, cir, kind, [doms[0]], **kw)
            else:
                m.create(kind, cir, **kw)
        st = m.studies()[0]
        step = B.study_steps(st)[0]
        if study_kind == "time":
            step.props["times"] = "range(0,1e-4,5e-4)"
        elif study_kind == "study.freq":
            step.props["freqs"] = "100"
        return build_sif(m, st, step, geo, 10)

    # 1. Both nodes equal
    with pytest.raises(ValueError, match="(?i)same|distinct"):
        build_net("stationary", [("1", "0")], [
            ("cir.vsource", {"V0": "1", "p": "1", "n": "0"}),
            ("cir.resistor", {"R": "10", "p": "1", "n": "1"}),
        ])
    # 2. No ground node '0'
    with pytest.raises(ValueError, match="(?i)ground"):
        build_net("stationary", [("1", "2")], [
            ("cir.vsource", {"V0": "1", "p": "1", "n": "2"}),
        ])
    # 3. Node with one connection
    with pytest.raises(ValueError, match="(?i)one connection"):
        build_net("stationary", [("1", "0")], [
            ("cir.vsource", {"V0": "1", "p": "1", "n": "0"}),
            ("cir.resistor", {"R": "10", "p": "1", "n": "dangling"}),
        ])
    # 4. Disconnected part without connection to ground
    with pytest.raises(ValueError, match="(?i)not connected to ground"):
        build_net("stationary", [("1", "0")], [
            ("cir.vsource", {"V0": "1", "p": "1", "n": "0"}),
            ("cir.resistor", {"R": "10", "p": "a", "n": "b"}),
            ("cir.resistor", {"R": "20", "p": "a", "n": "b"}),
        ])
    # 5. Loop of voltage sources (parallel V sources and 3-V loop) across all study types
    for kind in ("stationary", "time", "study.freq"):
        with pytest.raises(ValueError, match="(?i)voltage source"):
            build_net(kind, [("1", "0")], [
                ("cir.vsource", {"V0": "1", "p": "1", "n": "0"}),
                ("cir.vsource", {"V0": "2", "p": "1", "n": "0"}),
            ])
    with pytest.raises(ValueError, match="(?i)voltage source"):
        build_net("time", [("2", "0")], [
            ("cir.vsource", {"V0": "1", "p": "1", "n": "0"}),
            ("cir.vsource", {"V0": "2", "p": "2", "n": "1"}),
            ("cir.vsource", {"V0": "3", "p": "2", "n": "0"}),
        ])
    # 6. DC loop of voltage source and inductor (refused in stationary; allowed in time and freq)
    with pytest.raises(ValueError, match="(?i)inductor|voltage source|loop"):
        build_net("stationary", [("1", "0")], [
            ("cir.vsource", {"V0": "1", "p": "1", "n": "0"}),
            ("cir.inductor", {"L": "1[mH]", "p": "1", "n": "0"}),
        ])
    assert build_net("time", [("1", "0")], [
        ("cir.vsource", {"V0": "1", "p": "1", "n": "0"}),
        ("cir.inductor", {"L": "1[mH]", "p": "1", "n": "0"}),
    ]).text
    # 7. Cut of current sources (two in series) across all study types
    for kind in ("stationary", "time", "study.freq"):
        with pytest.raises(ValueError, match="(?i)current source|cut"):
            build_net(kind, [("2", "0")], [
                ("cir.isource", {"I0": "1", "p": "1", "n": "0"}),
                ("cir.isource", {"I0": "2", "p": "2", "n": "1"}),
            ])
    # 8. DC cut of current source and capacitor (refused in stationary; allowed in time and freq)
    with pytest.raises(ValueError, match="(?i)capacitor|current source|cut"):
        build_net("stationary", [("2", "0")], [
            ("cir.isource", {"I0": "1", "p": "1", "n": "0"}),
            ("cir.capacitor", {"C": "1[uF]", "p": "1", "n": "2"}),
        ])
    assert build_net("study.freq", [("2", "0")], [
        ("cir.isource", {"I0": "1", "p": "1", "n": "0"}),
        ("cir.capacitor", {"C": "1[uF]", "p": "1", "n": "2"}),
    ]).text
    # 9. Time Dependent initial-value contradictions:
    # (a) Inductors sharing a node with only inductors and/or current sources
    with pytest.raises(ValueError, match="(?i)initial current|kirchhoff"):
        build_net("time", [("2", "0")], [
            ("cir.vsource", {"V0": "1", "p": "1", "n": "0"}),
            ("cir.inductor", {"L": "1[mH]", "I0": "0.5", "p": "1", "n": "a"}),
            ("cir.inductor", {"L": "2[mH]", "I0": "0.2", "p": "a", "n": "2"}),
        ])
    with pytest.raises(ValueError, match="(?i)initial current|kirchhoff"):
        build_net("time", [("2", "0")], [
            ("cir.isource", {"I0": "2", "p": "1", "n": "0"}),
            ("cir.inductor", {"L": "1[mH]", "I0": "0.5", "p": "1", "n": "2"}),
        ])
    # Consistent 3-inductor node (1.0 in, 0.4 + 0.6 out) -> accepted
    assert build_net("time", [("3", "0")], [
        ("cir.vsource", {"V0": "1", "p": "1", "n": "0"}),
        ("cir.inductor", {"L": "1[mH]", "I0": "1.0", "p": "1", "n": "a"}),
        ("cir.inductor", {"L": "2[mH]", "I0": "0.4", "p": "a", "n": "3"}),
        ("cir.inductor", {"L": "3[mH]", "I0": "0.6", "p": "a", "n": "0"}),
    ]).text
    # (b) Capacitors in a loop with voltage sources (or other capacitors) with contradicting V0
    with pytest.raises(ValueError, match="(?i)initial voltage|kirchhoff"):
        build_net("time", [("1", "0")], [
            ("cir.vsource", {"V0": "5", "p": "1", "n": "0"}),
            ("cir.capacitor", {"C": "1[uF]", "V0": "2", "p": "1", "n": "0"}),
        ])
    with pytest.raises(ValueError, match="(?i)initial voltage|kirchhoff"):
        build_net("time", [("1", "0")], [
            ("cir.vsource", {"V0": "5", "p": "1", "n": "0"}),
            ("cir.capacitor", {"C": "1[uF]", "V0": "2", "p": "1", "n": "2"}),
            ("cir.capacitor", {"C": "2[uF]", "V0": "1", "p": "2", "n": "0"}),
        ])
    # Consistent loop V0_1 + V0_2 == Vsrc (2 + 3 == 5) -> accepted
    assert build_net("time", [("1", "0")], [
        ("cir.vsource", {"V0": "5", "p": "1", "n": "0"}),
        ("cir.capacitor", {"C": "1[uF]", "V0": "2", "p": "1", "n": "2"}),
        ("cir.capacitor", {"C": "2[uF]", "V0": "3", "p": "2", "n": "0"}),
    ]).text


def test_network_node_voltages_in_solution_unit(tmp_path):
    """Solution._circuit_scalars exposes cir.v_<node> (plus cir.v_0 = 0 V) from meta['circuit_nodes'] in real and
    complex studies without leaking internal vn_* stems."""
    sol_s = _synthetic_solution(
        tmp_path / "net_s", "study.stationary",
        meta_extra={"circuit_nodes": {"vn_1": "1", "vn_out": "out"}},
        scalars_cols=["res: vn_1", "res: vn_out", "res: i_resistor1", "res: v_resistor1"],
        scalars_rows=[[10.0, 3.5, 0.65, 6.5]],
    )
    avail = {a[0]: a[2] for a in sol_s.available(0)}
    assert avail["cir.v_1"] == "V" and avail["cir.v_out"] == "V" and avail["cir.v_0"] == "V"
    assert "cir.vn_1" not in avail and "cir.1_v" not in avail
    assert float(sol_s.evaluate("cir.v_1", 0)[0]) == pytest.approx(10.0)
    assert float(sol_s.evaluate("cir.v_out", 0)[0]) == pytest.approx(3.5)
    assert float(sol_s.evaluate("cir.v_0", 0)[0]) == pytest.approx(0.0)

    sol_f = _synthetic_solution(
        tmp_path / "net_f", "study.freq",
        meta_extra={"freqs": [100.0], "circuit_nodes": {"vn_a": "a"}},
        scalars_cols=["res: vn_a re", "res: vn_a im"],
        scalars_rows=[[2.5, -1.25]],
    )
    assert float(sol_f.evaluate("real(cir.v_a)", 0)[0]) == pytest.approx(2.5)
    assert float(sol_f.evaluate("imag(cir.v_a)", 0)[0]) == pytest.approx(-1.25)
    assert float(sol_f.evaluate("abs(cir.v_0)", 0)[0]) == pytest.approx(0.0)


def _check_m4_series_equivalence_and_two_source_dc(elmer):
    """Stationary M4 checks:
    1. Same series loop with blank nodes vs explicit nodes (1, 2, 0) gives identical results.
    2. Multi-source (2 voltage sources + 1 current source) network with 2 coils in parallel, checked against an
       independent numpy nodal solver and verified for exact power conservation."""
    # 1. Series loop equivalence (Stationary)
    N, R_ext, V = 100, 10.0, 2.0
    m_b, geo_b, _cb, _ab = _series_circuit_model("stationary", N=N, R_ext=R_ext, V=V, size="5")
    fb, _ = _run_case(m_b, elmer, "es_m4_eqb_")
    sol_b = Solution(fb)
    bind_results(m_b, sol_b, geo_b)

    m_n, geo_n, _cn, _an = _series_circuit_model("stationary", N=N, R_ext=R_ext, V=V, size="5")
    coil_n = next(c for c in m_n.component.child("physics.mf").children if c.kind == "mf.coil")
    coil_n.props.update({"p": "2", "n": "0"})
    for ch in m_n.component.child("physics.cir").children:
        if ch.kind == "cir.vsource":
            ch.props.update({"p": "1", "n": "0"})
        elif ch.kind == "cir.resistor":
            ch.props.update({"p": "1", "n": "2"})
    fn, _ = _run_case(m_n, elmer, "es_m4_eqn_")
    sol_n = Solution(fn)
    bind_results(m_n, sol_n, geo_n)
    for var in ("mf.ICoil_1", "mf.VCoil_1", "cir.vsource1_i", "cir.vsource1_v", "cir.resistor1_i", "cir.resistor1_v"):
        assert float(sol_n.evaluate(var, 0)[0]) == pytest.approx(float(sol_b.evaluate(var, 0)[0]), rel=1e-6), var
    assert float(sol_n.evaluate("cir.v_1", 0)[0]) == pytest.approx(V, rel=1e-9)
    assert float(sol_n.evaluate("cir.v_2", 0)[0]) == pytest.approx(float(sol_b.evaluate("mf.VCoil_1", 0)[0]), rel=1e-6)
    assert float(sol_n.evaluate("cir.v_0", 0)[0]) == pytest.approx(0.0, abs=1e-12)

    # 2. Multi-source (V1=10 V, V2=4 V, I3=0.5 A) + 2 coils in parallel (N1=100, N2=200)
    m = B.new_model("2D", ["mf", "cir"], "stationary")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.2", h="0.2", x="-0.1", y="-0.1")
    m.create("geom.rectangle", comp.child("geometry"), index=1, w=str(COIL_W), h=str(COIL_W), x="-0.04", y="-0.01")
    m.create("geom.rectangle", comp.child("geometry"), index=2, w=str(COIL_W), h=str(COIL_W), x="0.02", y="-0.01")
    geo = build_geometry(m, display=False)
    c1 = geo.select("domain", xmin=-0.041, xmax=-0.019, ymin=-0.011, ymax=0.011)
    c2 = geo.select("domain", xmin=0.019, xmax=0.041, ymin=-0.011, ymax=0.011)
    air = [d for d in geo.select("domain") if d not in c1 + c2]
    B.add_material(m, "Copper", domains=c1 + c2)
    B.add_material(m, "Air", domains=air)
    area = COIL_W * COIL_W
    B.add_feature(m, comp.child("physics.mf"), "mf.coil", c1, type="stranded", N="100",
                  cross_section=f"{area}[m^2]", p="mid", n="0")
    B.add_feature(m, comp.child("physics.mf"), "mf.coil", c2, type="stranded", N="200",
                  cross_section=f"{area}[m^2]", p="mid", n="0")
    cir = comp.child("physics.cir")
    B.add_feature(m, cir, "cir.vsource", c1, V0="10[V]", p="in1", n="0")
    m.create("cir.vsource", cir, V0="4[V]", p="in2", n="0")
    m.create("cir.isource", cir, I0="0.5[A]", p="mid", n="0")
    m.create("cir.resistor", cir, R="5[ohm]", p="in1", n="mid")
    m.create("cir.resistor", cir, R="8[ohm]", p="in2", n="mid")
    comp.child("mesh").props["size"] = "5"
    f_net, _ = _run_case(m, elmer, "es_m4_2src_")
    sol = Solution(f_net)
    bind_results(m, sol, geo)

    # Independent small nodal solver (pure conductance matrix + fixed-node elimination, separate from product code)
    R1, R2 = 5.0, 8.0
    Rc1 = 100**2 / (SIGMA_CU * area)
    Rc2 = 200**2 / (SIGMA_CU * area)
    V1, V2, I3 = 10.0, 4.0, 0.5
    # Nodes [in1, in2, mid]: in1=V1, in2=V2 fixed; solve G_mid * V_mid = V1/R1 + V2/R2 + I3
    G_mat = np.array([[1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0],
                      [-1.0 / R1, -1.0 / R2, 1.0 / R1 + 1.0 / R2 + 1.0 / Rc1 + 1.0 / Rc2]])
    rhs = np.array([V1, V2, I3])
    v_in1, v_in2, v_mid = np.linalg.solve(G_mat, rhs)
    i_r1 = (v_in1 - v_mid) / R1
    i_r2 = (v_in2 - v_mid) / R2
    i_c1 = v_mid / Rc1
    i_c2 = v_mid / Rc2

    assert float(sol.evaluate("cir.v_in1", 0)[0]) == pytest.approx(v_in1, rel=1e-6)
    assert float(sol.evaluate("cir.v_in2", 0)[0]) == pytest.approx(v_in2, rel=1e-6)
    assert float(sol.evaluate("cir.v_mid", 0)[0]) == pytest.approx(v_mid, rel=1e-4)
    assert float(sol.evaluate("cir.vsource1_i", 0)[0]) == pytest.approx(i_r1, rel=1e-4)
    assert float(sol.evaluate("cir.vsource2_i", 0)[0]) == pytest.approx(i_r2, rel=1e-4)
    assert float(sol.evaluate("cir.isource1_i", 0)[0]) == pytest.approx(I3, rel=1e-9)
    assert float(sol.evaluate("mf.ICoil_1", 0)[0]) == pytest.approx(i_c1, rel=1e-4)
    assert float(sol.evaluate("mf.ICoil_2", 0)[0]) == pytest.approx(i_c2, rel=1e-4)
    # Power conservation: sources deliver exactly what resistors and coils absorb
    p_src = float(sol.evaluate(
        "cir.vsource1_v*cir.vsource1_i + cir.vsource2_v*cir.vsource2_i + cir.isource1_v*cir.isource1_i", 0
    )[0])
    p_abs = float(sol.evaluate(
        "cir.resistor1_v*cir.resistor1_i + cir.resistor2_v*cir.resistor2_i"
        " + mf.VCoil_1*mf.ICoil_1 + mf.VCoil_2*mf.ICoil_2", 0
    )[0])
    assert p_src == pytest.approx(p_abs, rel=1e-8) and p_src > 0.0


def _check_m4_freq_equivalence_and_current_divider(elmer, L_coil):
    """Frequency Domain M4 checks:
    1. Same series loop with blank nodes vs explicit nodes at 50 Hz gives identical complex results.
    2. Current divider driven by a 2 A current source at 200 Hz with a real coil in branch 1 and R2 + C in branch 2,
       checked against independent complex arithmetic in numpy and active-power balance."""
    # 1. Series loop equivalence (Frequency Domain)
    m_b, geo_b, _cb, _ab = _series_circuit_model("study.freq", N=100, R_ext=10.0, V=1.0, freq=50.0, size="5")
    fb, _ = _run_case(m_b, elmer, "es_m4_fb_")
    sol_b = Solution(fb)
    bind_results(m_b, sol_b, geo_b)

    m_n, geo_n, _cn, _an = _series_circuit_model("study.freq", N=100, R_ext=10.0, V=1.0, freq=50.0, size="5")
    coil_n = next(c for c in m_n.component.child("physics.mf").children if c.kind == "mf.coil")
    coil_n.props.update({"p": "2", "n": "0"})
    for ch in m_n.component.child("physics.cir").children:
        if ch.kind == "cir.vsource":
            ch.props.update({"p": "1", "n": "0"})
        elif ch.kind == "cir.resistor":
            ch.props.update({"p": "1", "n": "2"})
    fn, _ = _run_case(m_n, elmer, "es_m4_fn_")
    sol_n = Solution(fn)
    bind_results(m_n, sol_n, geo_n)
    for fn_op in ("real", "imag"):
        for var in ("mf.ICoil_1", "mf.VCoil_1", "cir.resistor1_v"):
            assert float(sol_n.evaluate(f"{fn_op}({var})", 0)[0]) == pytest.approx(
                float(sol_b.evaluate(f"{fn_op}({var})", 0)[0]), rel=1e-6, abs=1e-9
            )

    # 2. Current divider at f = 200 Hz: I_s = 2 A into node 'a'; branch 1 = R1(5) + coil(N=100),
    #    branch 2 = R2(12) + C(50 uF)
    f, Is, R1, R2, Cval = 200.0, 2.0, 5.0, 12.0, 50e-6
    w = 2.0 * math.pi * f
    R_coil = 100**2 / (SIGMA_CU * COIL_W**2)
    Z_coil = complex(R_coil, w * L_coil)
    Z1 = R1 + Z_coil
    Z2 = complex(R2, -1.0 / (w * Cval))
    I1_want = Is * Z2 / (Z1 + Z2)
    I2_want = Is * Z1 / (Z1 + Z2)
    Va_want = Is * (Z1 * Z2) / (Z1 + Z2)
    Vb_want = I1_want * Z_coil
    Vc_want = I2_want * complex(0.0, -1.0 / (w * Cval))

    m, geo, coil, _air = _series_circuit_model("study.freq", N=100, R_ext=R1, V=1.0, freq=f, with_resistor=False)
    next(c for c in m.component.child("physics.mf").children if c.kind == "mf.coil").props.update({"p": "b", "n": "0"})
    cir = m.component.child("physics.cir")
    cir.children.clear()
    B.add_feature(m, cir, "cir.isource", coil, I0=f"{Is}[A]", phase="0", p="a", n="0")
    m.create("cir.resistor", cir, R=f"{R1}[ohm]", p="a", n="b")
    m.create("cir.resistor", cir, R=f"{R2}[ohm]", p="a", n="c")
    m.create("cir.capacitor", cir, C=f"{Cval}[F]", p="c", n="0")
    f_div, _ = _run_case(m, elmer, "es_m4_div_")
    sol = Solution(f_div)
    bind_results(m, sol, geo)

    def cpx(expr):
        return complex(float(sol.evaluate(f"real({expr})", 0)[0]), float(sol.evaluate(f"imag({expr})", 0)[0]))

    I1_got, I2_got = cpx("mf.ICoil_1"), cpx("cir.capacitor1_i")
    Va_got, Vb_got, Vc_got = cpx("cir.v_a"), cpx("cir.v_b"), cpx("cir.v_c")
    assert abs(I1_got - I1_want) / abs(I1_want) < 0.015
    assert abs(I2_got - I2_want) / abs(I2_want) < 0.015
    assert abs(Va_got - Va_want) / abs(Va_want) < 0.015
    assert abs(Vb_got - Vb_want) / abs(Vb_want) < 0.015
    assert abs(Vc_got - Vc_want) / abs(Vc_want) < 0.015
    assert abs(I1_got + I2_got - Is) < 1e-9
    # Active power conservation: 0.5 Re(V_src I_src*) == sum 0.5 Re(V_k I_k*)
    p_src = 0.5 * (cpx("cir.isource1_v") * cpx("cir.isource1_i").conjugate()).real
    p_abs = 0.5 * sum(
        (cpx(v) * cpx(i).conjugate()).real
        for v, i in (("cir.resistor1_v", "cir.resistor1_i"), ("cir.resistor2_v", "cir.resistor2_i"),
                     ("mf.VCoil_1", "mf.ICoil_1"), ("cir.capacitor1_v", "cir.capacitor1_i"))
    )
    assert p_src == pytest.approx(p_abs, rel=1e-7) and p_src > 0.0


def _check_m4_time_equivalence_and_power(elmer):
    """Time Dependent M4 check: same series RLC loop (with nonzero V0 and I0) once with blank nodes and once with
    explicit nodes gives identical currents and voltages at every saved time, exact node voltage differences, and
    exact instantaneous power balance."""
    def make_case(with_nodes):
        m, geo, _c, _a = _series_circuit_model("time", N=1, R_ext=4.0, V=1.0, size="9")
        cir = m.component.child("physics.cir")
        m.create("cir.inductor", cir, L="10[mH]", I0="0.5[A]")
        m.create("cir.capacitor", cir, C="100[uF]", V0="2[V]")
        if with_nodes:
            next(c for c in m.component.child("physics.mf").children if c.kind == "mf.coil").props.update(
                {"p": "1", "n": "2"}
            )
            for ch in cir.children:
                if ch.kind == "cir.vsource":
                    ch.props.update({"p": "1", "n": "0"})
                elif ch.kind == "cir.resistor":
                    ch.props.update({"p": "2", "n": "3"})
                elif ch.kind == "cir.inductor":
                    ch.props.update({"p": "3", "n": "4"})
                elif ch.kind == "cir.capacitor":
                    ch.props.update({"p": "4", "n": "0"})
        st = B.study_steps(m.studies()[0])[0]
        st.props["times"] = "range(0,2e-4,1.2e-3)"
        st.props["substeps"] = 4
        folder, _ = _run_case(m, elmer, "es_m4_tn_" if with_nodes else "es_m4_tb_")
        sol = Solution(folder)
        bind_results(m, sol, geo)
        return sol

    sol_b = make_case(False)
    sol_n = make_case(True)
    assert len(sol_b.frames) == len(sol_n.frames) == 6
    for k in range(len(sol_n.frames)):
        for var in ("mf.ICoil_1", "mf.VCoil_1", "cir.vsource1_i", "cir.resistor1_v",
                    "cir.inductor1_i", "cir.inductor1_v", "cir.capacitor1_v"):
            assert float(sol_n.evaluate(var, k)[0]) == pytest.approx(
                float(sol_b.evaluate(var, k)[0]), rel=1e-5, abs=1e-7
            ), (k, var)
        assert float(sol_n.evaluate("cir.v_4 - cir.v_0 - cir.capacitor1_v", k)[0]) == pytest.approx(0.0, abs=1e-9)
        assert float(sol_n.evaluate("cir.v_2 - cir.v_3 - cir.resistor1_v", k)[0]) == pytest.approx(0.0, abs=1e-9)
        p_src = float(sol_n.evaluate("cir.vsource1_v * cir.vsource1_i", k)[0])
        p_abs = float(sol_n.evaluate(
            "mf.VCoil_1*mf.ICoil_1 + cir.resistor1_v*cir.resistor1_i"
            " + cir.inductor1_v*cir.inductor1_i + cir.capacitor1_v*cir.capacitor1_i", k
        )[0])
        assert p_src == pytest.approx(p_abs, abs=1e-8)


# ----------------------------------------------------------------------------------------------------------------
# M4b corrections: multi-domain coil series chain, R=0 wire checks, freq=0 checks, actionable messages.


def test_m4b_multi_domain_coil_series_chain_in_sif():
    """One mf.coil feature spanning two domains must chain its Component sections in series between Node p and
    Node n via an internal node that cannot collide with user node names and never appears in circuit_nodes."""
    from elmerstudio.core.model import REGISTRY

    coil_nt = REGISTRY["mf.coil"]
    p_prop = next(p for p in coil_nt.props if p.key == "p")
    assert "parallel" in (p_prop.tip or "").lower()
    assert "parallel" in (coil_nt.description or "").lower()

    for kind in ("stationary", "time", "study.freq"):
        m = B.new_model("2D", ["mf", "cir"], kind)
        comp = m.component
        m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.2", h="0.2", x="-0.1", y="-0.1")
        m.create("geom.rectangle", comp.child("geometry"), index=1, w="0.02", h="0.02", x="-0.04", y="-0.01")
        m.create("geom.rectangle", comp.child("geometry"), index=2, w="0.02", h="0.02", x="0.02", y="-0.01")
        geo = build_geometry(m, display=False)
        c1 = geo.select("domain", xmin=-0.041, xmax=-0.019, ymin=-0.011, ymax=0.011)
        c2 = geo.select("domain", xmin=0.019, xmax=0.041, ymin=-0.011, ymax=0.011)
        B.add_material(m, "Copper", all_domains=True)
        # Name the user node "intn_1" as well to prove internal nodes cannot collide with user node names
        B.add_feature(m, comp.child("physics.mf"), "mf.coil", c1 + c2, type="stranded", N="100",
                      cross_section="4e-4[m^2]", p="intn_1", n="0")
        cir = comp.child("physics.cir")
        B.add_feature(m, cir, "cir.vsource", c1, V0="1[V]", p="1", n="0")
        m.create("cir.resistor", cir, R="1[ohm]", p="1", n="intn_1")
        st = m.studies()[0]
        step = B.study_steps(st)[0]
        if kind == "time":
            step.props["times"] = "range(0,1e-4,5e-4)"
        elif kind == "study.freq":
            step.props["freqs"] = "100"
        sif = build_sif(m, st, step, geo, 10)
        # User nodes only in circuit_nodes (no internal node leaked as a result)
        assert set((sif.meta.get("circuit_nodes") or {}).values()) == {"1", "intn_1"}, kind
        names = {int(k) - 1: v for k, v in re.findall(r'\$ C\.1\.name\.(\d+) = "([^"]+)"', sif.text)}
        col = {v: k for k, v in names.items()}
        assert "vn_intn_1" in col and "vn_1" in col
        int_cols = [c for nm, c in col.items() if nm not in ("vn_1", "vn_intn_1")
                    and not nm.startswith(("i_", "v_"))]
        assert len(int_cols) == 1, (kind, names)
        ic = int_cols[0]
        lay = _layout(sif.text)
        # Component 1: v_component(1) - V(intn_1) + V(internal) = 0 (row 0)
        assert lay[(0, col["v_component(1)"])] == 1.0
        assert lay[(0, col["vn_intn_1"])] == -1.0 and lay[(0, ic)] == 1.0
        # Component 2: v_component(2) - V(internal) = 0 (row 2; ground 0 omitted)
        assert lay[(2, col["v_component(2)"])] == 1.0 and lay[(2, ic)] == -1.0
        # KCL at internal node (row ic): -i_component(1) + i_component(2) = 0
        assert lay[(ic, col["i_component(1)"])] == -1.0 and lay[(ic, col["i_component(2)"])] == 1.0


def test_m4b_zero_ohm_resistor_and_zero_freq_and_messages():
    """R = 0 resistor is treated as a wire in loop and initial-value checks; freq = 0 Hz obeys DC rules;
    initial-value refusal messages state the value to set; network I0 warning says 'can differ from I0'."""
    def build_net(study_kind, elems, coil_pn=("1", "0"), freq="100"):
        m = B.new_model("2D", ["mf", "cir"], study_kind)
        comp = m.component
        m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.2", h="0.2", x="-0.1", y="-0.1")
        m.create("geom.rectangle", comp.child("geometry"), index=1, w="0.02", h="0.02", x="-0.01", y="-0.01")
        geo = build_geometry(m, display=False)
        dom = list(geo.select("domain"))[:1]
        B.add_material(m, "Copper", all_domains=True)
        B.add_feature(m, comp.child("physics.mf"), "mf.coil", dom, type="stranded", N="10",
                      cross_section="4e-4", p=coil_pn[0], n=coil_pn[1])
        cir = comp.child("physics.cir")
        for kind, kw in elems:
            if kind in ("cir.vsource", "cir.isource"):
                B.add_feature(m, cir, kind, dom, **kw)
            else:
                m.create(kind, cir, **kw)
        st = m.studies()[0]
        step = B.study_steps(st)[0]
        if study_kind == "time":
            step.props["times"] = "range(0,1e-4,5e-4)"
        elif study_kind == "study.freq":
            step.props["freqs"] = str(freq)
        return build_sif(m, st, step, geo, 10)

    # 1. R = 0 across voltage source: refused in all 3 study types, naming the resistor
    for kind in ("stationary", "time", "study.freq"):
        with pytest.raises(ValueError) as exc:
            build_net(kind, [
                ("cir.vsource", {"V0": "1", "p": "1", "n": "0"}),
                ("cir.resistor", {"R": "0", "p": "1", "n": "0"}),
            ])
        assert "Resistor 1" in str(exc.value), (kind, str(exc.value))

    # 2. Two R = 0 wires in parallel: refused in all 3 study types, naming a resistor
    for kind in ("stationary", "time", "study.freq"):
        with pytest.raises(ValueError) as exc:
            build_net(kind, [
                ("cir.vsource", {"V0": "1", "p": "1", "n": "0"}),
                ("cir.resistor", {"R": "10", "p": "1", "n": "2"}),
                ("cir.resistor", {"R": "0", "p": "2", "n": "0"}),
                ("cir.resistor", {"R": "0", "p": "2", "n": "0"}),
            ], coil_pn=("1", "0"))
        assert "Resistor" in str(exc.value), (kind, str(exc.value))

    # 3. R = 0 in parallel with an inductor: refused in Stationary and at freq=0 Hz, allowed in Time & 100 Hz
    with pytest.raises(ValueError, match="Resistor"):
        build_net("stationary", [
            ("cir.vsource", {"V0": "1", "p": "1", "n": "0"}),
            ("cir.resistor", {"R": "10", "p": "1", "n": "2"}),
            ("cir.resistor", {"R": "0", "p": "2", "n": "0"}),
            ("cir.inductor", {"L": "1[mH]", "p": "2", "n": "0"}),
        ], coil_pn=("1", "0"))
    with pytest.raises(ValueError, match="(?i)inductor|resistor|loop"):
        build_net("study.freq", [
            ("cir.vsource", {"V0": "1", "p": "1", "n": "0"}),
            ("cir.inductor", {"L": "1[mH]", "p": "1", "n": "0"}),
        ], freq="0")
    with pytest.raises(ValueError, match="(?i)capacitor|current source|cut"):
        build_net("study.freq", [
            ("cir.isource", {"I0": "1", "p": "1", "n": "0"}),
            ("cir.capacitor", {"C": "1[uF]", "p": "1", "n": "2"}),
        ], coil_pn=("2", "0"), freq="0")
    # Wire closing no loop stays allowed in all 3 study types
    for kind in ("stationary", "time", "study.freq"):
        assert build_net(kind, [
            ("cir.vsource", {"V0": "1", "p": "1", "n": "0"}),
            ("cir.resistor", {"R": "0", "p": "1", "n": "2"}),
        ], coil_pn=("2", "0")).text

    # 4. Initial-value check with R = 0 wire: C(V0=2) || R(0) refused with hint to set 0 V; C(V0=0) || R(0) allowed
    with pytest.raises(ValueError) as exc:
        build_net("time", [
            ("cir.vsource", {"V0": "1", "p": "1", "n": "0"}),
            ("cir.resistor", {"R": "10", "p": "1", "n": "2"}),
            ("cir.resistor", {"R": "0", "p": "2", "n": "0"}),
            ("cir.capacitor", {"C": "10[uF]", "V0": "2", "p": "2", "n": "0"}),
        ], coil_pn=("1", "0"))
    assert "0 V" in str(exc.value) and "set" in str(exc.value).lower(), str(exc.value)
    assert build_net("time", [
        ("cir.vsource", {"V0": "1", "p": "1", "n": "0"}),
        ("cir.resistor", {"R": "10", "p": "1", "n": "2"}),
        ("cir.resistor", {"R": "0", "p": "2", "n": "0"}),
        ("cir.capacitor", {"C": "10[uF]", "V0": "0", "p": "2", "n": "0"}),
    ], coil_pn=("1", "0")).text

    # 5. Actionable messages: I0 against Current Source (series + network) and V0 against Voltage Source
    with pytest.raises(ValueError) as exc_s:
        build_net("time", [
            ("cir.isource", {"I0": "2[A]"}),
            ("cir.inductor", {"L": "1[mH]", "I0": "0[A]"}),
        ], coil_pn=("", ""))
    assert "set" in str(exc_s.value).lower() and "2 A" in str(exc_s.value), str(exc_s.value)

    with pytest.raises(ValueError) as exc_ni:
        build_net("time", [
            ("cir.isource", {"I0": "2[A]", "p": "1", "n": "0"}),
            ("cir.inductor", {"L": "1[mH]", "I0": "0[A]", "p": "1", "n": "2"}),
        ], coil_pn=("2", "0"))
    assert "set" in str(exc_ni.value).lower() and "2 A" in str(exc_ni.value), str(exc_ni.value)

    with pytest.raises(ValueError) as exc_nv:
        build_net("time", [
            ("cir.vsource", {"V0": "5[V]", "p": "1", "n": "0"}),
            ("cir.capacitor", {"C": "1[uF]", "V0": "0[V]", "p": "1", "n": "0"}),
        ])
    assert "set" in str(exc_nv.value).lower() and "5 V" in str(exc_nv.value), str(exc_nv.value)

    # 6. Warning wording: series loop says "is lower than I0", network says "can differ from I0"
    sif_ser = build_net("time", [
        ("cir.vsource", {"V0": "1[V]"}),
        ("cir.inductor", {"L": "1[mH]", "I0": "0.5[A]"}),
    ], coil_pn=("", ""))
    assert any("is lower than i0" in w.lower() for w in sif_ser.meta.get("warnings") or [])
    sif_net = build_net("time", [
        ("cir.vsource", {"V0": "1[V]", "p": "1", "n": "0"}),
        ("cir.inductor", {"L": "1[mH]", "I0": "0.5[A]", "p": "1", "n": "0"}),
    ])
    assert any("can differ from i0" in w.lower() for w in sif_net.meta.get("warnings") or [])


def _check_m4b_multi_domain_coil_blank_vs_nodes(elmer):
    """One mf.coil on two domains, 1 V source, 1 ohm resistor, Stationary: blank nodes and explicit nodes (2, 0)
    must agree (both put the two domains in series, I = 1 / (1 + 2 * R_coil) = 0.545372 A), and no internal node
    appears in Solution.available()."""
    area = COIL_W * COIL_W
    R_coil = 100**2 / (SIGMA_CU * area)
    I_want = 1.0 / (1.0 + 2.0 * R_coil)

    def run_one(with_nodes):
        m = B.new_model("2D", ["mf", "cir"], "stationary")
        comp = m.component
        m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.2", h="0.2", x="-0.1", y="-0.1")
        m.create("geom.rectangle", comp.child("geometry"), index=1, w=str(COIL_W), h=str(COIL_W), x="-0.04", y="-0.01")
        m.create("geom.rectangle", comp.child("geometry"), index=2, w=str(COIL_W), h=str(COIL_W), x="0.02", y="-0.01")
        geo = build_geometry(m, display=False)
        c1 = geo.select("domain", xmin=-0.041, xmax=-0.019, ymin=-0.011, ymax=0.011)
        c2 = geo.select("domain", xmin=0.019, xmax=0.041, ymin=-0.011, ymax=0.011)
        air = [d for d in geo.select("domain") if d not in c1 + c2]
        B.add_material(m, "Copper", domains=c1 + c2)
        B.add_material(m, "Air", domains=air)
        coil_kw = {"p": "2", "n": "0"} if with_nodes else {}
        B.add_feature(m, comp.child("physics.mf"), "mf.coil", c1 + c2, type="stranded", N="100",
                      cross_section=f"{area}[m^2]", **coil_kw)
        cir = comp.child("physics.cir")
        if with_nodes:
            B.add_feature(m, cir, "cir.vsource", c1, V0="1[V]", p="1", n="0")
            m.create("cir.resistor", cir, R="1[ohm]", p="1", n="2")
        else:
            B.add_feature(m, cir, "cir.vsource", c1, V0="1[V]")
            m.create("cir.resistor", cir, R="1[ohm]")
        comp.child("mesh").props["size"] = "5"
        folder, _ = _run_case(m, elmer, "es_m4b_n_" if with_nodes else "es_m4b_b_")
        sol = Solution(folder)
        bind_results(m, sol, geo)
        return sol

    sol_b = run_one(False)
    sol_n = run_one(True)
    for var in ("cir.vsource1_i", "mf.ICoil_1", "mf.ICoil_2", "mf.VCoil_1", "mf.VCoil_2"):
        vb = float(sol_b.evaluate(var, 0)[0])
        vn = float(sol_n.evaluate(var, 0)[0])
        assert vn == pytest.approx(vb, rel=1e-6), (var, vb, vn)
    assert float(sol_n.evaluate("cir.vsource1_i", 0)[0]) == pytest.approx(I_want, rel=1e-4)
    assert float(sol_n.evaluate("cir.v_1", 0)[0]) == pytest.approx(1.0, rel=1e-9)
    assert float(sol_n.evaluate("cir.v_2", 0)[0]) == pytest.approx(2.0 * I_want * R_coil, rel=1e-4)
    # Only user nodes (0, 1, 2) appear as cir.v_* results; no internal coil node leaks out
    v_nodes = {a[0] for a in sol_n.available(0) if a[0].startswith("cir.v_")}
    assert v_nodes == {"cir.v_0", "cir.v_1", "cir.v_2"}, v_nodes


# ----------------------------------------------------------------------------------------------------------------
# M5: 2D axisymmetric circuits (stranded & massive, series & network, DC/harmonic/transient) and axi eddy currents.


def _weinstein_square_coil_inductance(a: float, c: float, N: int) -> float:
    """Self-inductance of a circular coil of square cross-section (b = c) and mean radius a,
    Weinstein (1884) / Rosa & Grover (1912), Bull. Bur. Stand. 8(1), Eq. (88), p. 136:
        L = mu0 * N^2 * a * ((1 + c^2 / (24 a^2)) * ln(8a / c) + 0.03657 * (c / a)^2 - 1.194914)
    Stated accuracy: better than 0.01 % for c / a <= 0.5 (verified below to 0.0002 % against Neumann quadrature)."""
    return MU0 * (N ** 2) * a * ((1.0 + (c ** 2) / (24.0 * a * a)) * math.log(8.0 * a / c)
                                 + 0.03657 * ((c / a) ** 2) - 1.194914)


def _biot_savart_rect_axis_bz(r1: float, r2: float, h: float, z_eval: float, j_phi: float, nr=40, nz=40) -> float:
    """Numerical Biot-Savart integral of circular current rings over [r1, r2] x [-h/2, h/2] on the axis r = 0."""
    rs = np.linspace(r1, r2, nr + 1)
    rc = 0.5 * (rs[:-1] + rs[1:])
    dr = (r2 - r1) / nr
    zs = np.linspace(-h / 2.0, h / 2.0, nz + 1)
    zc = 0.5 * (zs[:-1] + zs[1:])
    dz = h / nz
    R, Z = np.meshgrid(rc, zc, indexing="ij")
    return 0.5 * MU0 * j_phi * float(np.sum((R ** 2) / ((R ** 2 + (z_eval - Z) ** 2) ** 1.5)) * dr * dz)


def _ellipke_agm(m):
    """Complete elliptic integrals K(m), E(m) for parameter m = k^2 in [0, 1) via AGM."""
    m = np.asarray(m, dtype=float)
    a = np.ones_like(m)
    b = np.sqrt(np.maximum(1.0 - m, 1e-300))
    c_sum = 0.5 * m
    p = 0.5
    for _ in range(14):
        an = 0.5 * (a + b)
        bn = np.sqrt(a * b)
        cn = 0.5 * (a - b)
        p *= 2.0
        c_sum = c_sum + p * cn * cn
        a, b = an, bn
    K = 0.5 * math.pi / a
    return K, K * (1.0 - c_sum)


def _bessel_i1(z: complex, terms: int = 40) -> complex:
    """Modified Bessel function I_1(z) for complex z via its convergent power series."""
    s = 0j
    hz = 0.5 * z
    term = hz
    for k in range(terms):
        s += term
        term *= (hz * hz) / ((k + 1) * (k + 2))
        if abs(term) < 1e-16 * (abs(s) + 1e-30):
            break
    return s


def _make_axi_coil_model(study, with_circuit=True, coil_type="stranded", r1=0.01, r2=0.03, h=0.02,
                         N=100, V=1.0, R_ext=1.0, freq=100.0, R_air=0.3, H_air=0.6,
                         size="6", I_alone=1.0, coil_n=None, axis_n=None):
    """Build a 2D axisymmetric single-coil model (with or without Electrical Circuit) through Studio's builder."""
    m = B.new_model("2Daxi", ["mf", "cir"] if with_circuit else ["mf"], study)
    comp = m.component
    g = comp.child("geometry")
    air_g = m.create("geom.rectangle", g, index=0, w=str(R_air), h=str(H_air), x="0", y=str(-H_air / 2.0))
    coil_g = m.create("geom.rectangle", g, index=1, w=str(r2 - r1), h=str(h), x=str(r1), y=str(-h / 2.0))
    m.create("geom.union", g, index=2, input=[air_g.tag, coil_g.tag])
    geo = build_geometry(m, display=False)
    coil_d = geo.select("domain", xmin=r1 - 1e-5, xmax=r2 + 1e-5, ymin=-h / 2.0 - 1e-5, ymax=h / 2.0 + 1e-5)
    air_d = [d for d in geo.select("domain") if d not in coil_d]
    assert len(coil_d) == 1 and len(air_d) == 1
    B.add_material(m, "Copper", domains=coil_d)
    B.add_material(m, "Air", domains=air_d)
    area = (r2 - r1) * h
    kw = {"type": coil_type, "N": str(N), "cross_section": f"{area}[m^2]"}
    if not with_circuit:
        kw["I"] = f"{I_alone}[A]"
    B.add_feature(m, comp.child("physics.mf"), "mf.coil", coil_d, **kw)
    if with_circuit:
        cir = comp.child("physics.cir")
        B.add_feature(m, cir, "cir.vsource", coil_d, V0=f"{V}[V]")
        m.create("cir.resistor", cir, R=f"{R_ext}[ohm]")
    step = B.study_steps(m.studies()[0])[0]
    if study == "study.freq":
        step.props["freqs"] = str(freq)
    mesh = comp.child("mesh")
    mesh.props["size"] = str(size)
    if coil_n is not None or axis_n is not None:
        mesh.props["sequence"] = "user"
        if coil_n is not None:
            B.add_feature(m, mesh, "mesh.distribution", list(geo.adj_down["domain"][coil_d[0]]), n=coil_n)
        if axis_n is not None:
            B.add_feature(m, mesh, "mesh.distribution", geo.select("boundary", xmax=1e-6), n=axis_n)
    return m, geo, coil_d, air_d


def test_m5_axi_circuit_registry_sif_and_results(tmp_path):
    """Pure-Python checks for M5: cir offers 2Daxi, docs/descriptions reflect 2Daxi and harmonic massive coils,
    2Daxi SIFs emit Axi Symmetric + circuit MATC in all 3 studies (series & network, stranded & massive),
    axi Solution results report full-turn units without '1 m of depth', and Weinstein/Biot-Savart references
    self-check against direct numerical quadrature."""
    from elmerstudio.core.physics import PHYSICS

    cir_def = PHYSICS["cir"]
    assert "2D" in cir_def.dims and "2Daxi" in cir_def.dims
    desc_l = cir_def.description.lower()
    assert "2d cartesian models only" not in desc_l
    assert "not checked: massive coils in the frequency domain" not in desc_l
    assert "axisymmetric" in desc_l

    # SIF generation in 2Daxi for all 3 study types (stranded series, massive series, and stranded network)
    for sk in ("stationary", "time", "study.freq"):
        m, geo, _cd, _ad = _make_axi_coil_model(sk, coil_type="stranded", freq=100.0)
        st = m.studies()[0]
        step = B.study_steps(st)[0]
        if sk == "time":
            step.props["times"] = "range(0,1e-4,5e-4)"
        sif = build_sif(m, st, step, geo, 10)
        assert 'Coordinate System = String "Axi Symmetric"' in sif.text
        assert 'Component Type = String "Coil"' in sif.text
        assert 'Coil Type = String "stranded"' in sif.text
        assert "$ Circuits = 1" in sif.text
        assert sif.meta["axi"] is True
        if sk == "study.freq":
            assert "CircuitsAndDynamicsHarmonic" in sif.text
        else:
            assert "CircuitsAndDynamics" in sif.text

    m_mas, geo_mas, _cd, _ad = _make_axi_coil_model("study.freq", coil_type="massive", freq=500.0)
    sif_mas = build_sif(m_mas, m_mas.studies()[0], B.study_steps(m_mas.studies()[0])[0], geo_mas, 10)
    assert 'Coil Type = String "massive"' in sif_mas.text
    assert 'Coordinate System = String "Axi Symmetric"' in sif_mas.text

    # Synthetic axi vs planar Solution: full-turn labels (no '1 m of depth'), units A/V/ohm/H/J, 2*pi on W_mag
    cols = ["res: magnetic field energy", "res: i_component(1) re", "res: i_component(1) im",
            "res: v_component(1) re", "res: v_component(1) im"]
    rows = [[0.01, 2.0, 0.0, 1.0, 2.0 * math.pi * 100.0 * 0.005 * 2.0]]
    sol_axi = _synthetic_solution(tmp_path / "axi", "study.freq",
                                  meta_extra={"axi": True, "freqs": [100.0], "coil_labels": {"1": "Coil 1"}},
                                  scalars_cols=cols, scalars_rows=rows)
    assert sol_axi.describe("mf.W_mag")[1] == "J"
    assert float(sol_axi.scalar("mf.W_mag", 0)) == pytest.approx(2.0 * math.pi * 0.01, rel=1e-12)
    for nm, unit in (("mf.ICoil_1", "A"), ("mf.VCoil_1", "V"), ("mf.RCoil_1", "ohm"),
                     ("mf.ZCoil_1", "ohm"), ("mf.LCoil_1", "H")):
        lbl, u = sol_axi.describe(nm)
        assert u == unit and "1 m of depth" not in lbl, (nm, lbl, u)
    assert float(sol_axi.scalar("mf.LCoil_1", 0)) == pytest.approx(0.005, rel=1e-12)

    # Independent self-check of Weinstein (1884) Eq. (88) against direct AGM Neumann filament quadrature
    r1, r2, h, N = 0.04, 0.06, 0.02, 100
    rc = 0.5 * (np.linspace(r1, r2, 17)[:-1] + np.linspace(r1, r2, 17)[1:])
    zc = 0.5 * (np.linspace(-h / 2, h / 2, 17)[:-1] + np.linspace(-h / 2, h / 2, 17)[1:])
    dr, dz = (r2 - r1) / 16.0, h / 16.0
    R, Z = np.meshgrid(rc, zc, indexing="ij")
    R, Z = R.ravel(), Z.ravel()
    m_k = 4.0 * R[:, None] * R[None, :] / ((R[:, None] + R[None, :]) ** 2 + (Z[:, None] - Z[None, :]) ** 2)
    diag = np.eye(len(R), dtype=bool)
    m_safe = np.where(diag, 0.5, m_k)
    K, E = _ellipke_agm(m_safe)
    k = np.sqrt(m_safe)
    M = MU0 * np.sqrt(R[:, None] * R[None, :]) * ((2.0 / k - k) * K - (2.0 / k) * E)
    M = np.where(diag, (MU0 * R * (np.log(8.0 * R / (0.223525 * (dr + dz))) - 2.0))[:, None], M)
    L_neumann = float((N / len(R)) ** 2 * np.sum(M))
    L_weinstein = _weinstein_square_coil_inductance(0.05, 0.02, N)
    assert L_weinstein == pytest.approx(L_neumann, rel=1e-4)

    # Independent self-check of Biot-Savart quadrature against thin-ring limit Bz(0, 0) = mu0 I / (2 r)
    eps = 1e-4
    bz_thin = _biot_savart_rect_axis_bz(0.05 - eps, 0.05 + eps, 2 * eps, 0.0, 1.0 / (4 * eps * eps), nr=8, nz=8)
    assert bz_thin == pytest.approx(MU0 / (2.0 * 0.05), rel=1e-4)


def _check_m5_axi_harmonic_eddy_currents_bessel(elmer):
    """2D axisymmetric Frequency Domain eddy currents in a solid copper cylinder (r in [0, a], a = 10 mm, f = 500 Hz,
    Az(a) = A0 = 1 Wb/m, natural BC on top/bottom) against the Bessel closed form:
        A_phi(r) = A0 * I_1(gamma * r) / I_1(gamma * a),   gamma = sqrt(j * omega * mu0 * sigma),
        Q_loss(r) = 0.5 * sigma * omega^2 * |A_phi(r)|^2."""
    import cmath

    a, H, A0, f = 0.01, 0.005, 1.0, 500.0
    w = 2.0 * math.pi * f
    gamma = cmath.sqrt(1j * w * MU0 * SIGMA_CU)
    m = B.new_model("2Daxi", ["mf"], "study.freq")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w=str(a), h=str(H), x="0", y=str(-H / 2.0))
    geo = build_geometry(m, display=False)
    B.add_material(m, "Copper", all_domains=True)
    mf = comp.child("physics.mf")
    outer = geo.select("boundary", xmin=a - 1e-6)
    tb = geo.select("boundary", ymin=H / 2.0 - 1e-6) + geo.select("boundary", ymax=-H / 2.0 + 1e-6)
    B.add_feature(m, mf, "mf.pot", outer, A0=f"{A0}[Wb/m]")
    B.add_feature(m, mf, "mf.pmc", tb)
    B.study_steps(m.studies()[0])[0].props["freqs"] = str(f)
    mesh = comp.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.mapped", mesh)
    B.add_feature(m, mesh, "mesh.distribution", tb, n=40)
    B.add_feature(m, mesh, "mesh.distribution", outer + geo.select("boundary", xmax=1e-6), n=4)
    folder, _ = _run_case(m, elmer, "es_m5_cyl_")
    sol = Solution(folder)
    bind_results(m, sol, geo)
    rs = np.array([0.002, 0.004, 0.006, 0.008, 0.009])
    pts = np.column_stack([rs, np.zeros(len(rs))])
    az_num = (np.asarray(sol.point_eval("az_re", 0, pts), float)
              + 1j * np.asarray(sol.point_eval("az_im", 0, pts), float))
    az_ref = np.array([A0 * _bessel_i1(gamma * r) / _bessel_i1(gamma * a) for r in rs])
    assert float(np.max(np.abs(az_num - az_ref)) / A0) < 1e-3
    q_num = np.asarray(sol.point_eval("mf.Q_loss", 0, pts), float)
    q_ref = 0.5 * SIGMA_CU * (w ** 2) * (np.abs(az_ref) ** 2)
    assert float(np.max(np.abs(q_num - q_ref)) / np.max(q_ref)) < 1e-3


def _check_m5_axi_stranded_dc_field_and_network(elmer):
    """2D axisymmetric stranded coil DC:
    1) R_dc = 2*pi*r_mean*N^2 / (sigma * A_c) and full-turn results (no '1 m of depth');
    2) Axis field Bz(0, z) matches numerical Biot-Savart integral of circular rings over the coil cross section,
       with the same positive sign as mf.coil alone, and default Magnetic Insulation keeps Az = 0 on r = 0;
    3) mf.W_mag (full turn, J) matches 2*W/I^2 of mf.coil alone;
    4) Axisymmetric DC network (2 parallel coils + resistor + source) satisfies KCL and Ohm's law."""
    r1, r2, h, N, R_ext, V = 0.04, 0.06, 0.02, 100, 1.0, 1.0
    area = (r2 - r1) * h
    r_mean = 0.5 * (r1 + r2)
    R_want = 2.0 * math.pi * r_mean * (N ** 2) / (SIGMA_CU * area)
    I_want = V / (R_ext + R_want)

    def _build_axis_case(with_circuit):
        m = B.new_model("2Daxi", ["mf", "cir"] if with_circuit else ["mf"], "stationary")
        comp = m.component
        g = comp.child("geometry")
        ag = m.create("geom.rectangle", g, index=0, w="0.4", h="0.8", x="0", y="-0.4")
        ig = m.create("geom.rectangle", g, index=1, w="0.10", h="0.20", x="0", y="-0.10")
        cg = m.create("geom.rectangle", g, index=2, w=str(r2 - r1), h=str(h), x=str(r1), y=str(-h / 2.0))
        m.create("geom.union", g, index=3, input=[ag.tag, ig.tag, cg.tag])
        geo = build_geometry(m, display=False)
        cd = geo.select("domain", xmin=r1 - 1e-5, xmax=r2 + 1e-5, ymin=-h / 2.0 - 1e-5, ymax=h / 2.0 + 1e-5)
        ad = [d for d in geo.select("domain") if d not in cd]
        B.add_material(m, "Copper", domains=cd)
        B.add_material(m, "Air", domains=ad)
        kw = {"type": "stranded", "N": str(N), "cross_section": f"{area}[m^2]"}
        if not with_circuit:
            kw["I"] = "1[A]"
        B.add_feature(m, comp.child("physics.mf"), "mf.coil", cd, **kw)
        if with_circuit:
            cir = comp.child("physics.cir")
            B.add_feature(m, cir, "cir.vsource", cd, V0=f"{V}[V]")
            m.create("cir.resistor", cir, R=f"{R_ext}[ohm]")
        mesh = comp.child("mesh")
        mesh.props["sequence"] = "user"
        mesh.props["size"] = "6"
        in_b = geo.select("boundary", xmin=-1e-5, xmax=0.101, ymin=-0.101, ymax=0.101)
        B.add_feature(m, mesh, "mesh.distribution", in_b, n=24)
        return m, geo, cd

    m, geo, cd_ax = _build_axis_case(True)
    folder, _ = _run_case(m, elmer, "es_m5_adc_")
    sol = Solution(folder)
    bind_results(m, sol, geo)
    ic = float(sol.scalar("mf.ICoil_1", 0))
    vc = float(sol.scalar("mf.VCoil_1", 0))
    rc = float(sol.scalar("mf.RCoil_1", 0))
    wmag = float(sol.scalar("mf.W_mag", 0))
    assert ic == pytest.approx(I_want, rel=1e-4)
    assert rc == pytest.approx(R_want, rel=1e-4)
    assert vc == pytest.approx(I_want * R_want, rel=1e-4)
    assert float(sol.integrate("mf.Q_loss", 0, level="domain", entities=cd_ax, revolved=True)) == pytest.approx(
        vc * ic, rel=0.01
    )
    assert "1 m of depth" not in sol.describe("mf.VCoil_1")[0]
    assert sol.describe("mf.W_mag")[1] == "J"

    # Field on the axis r = 0 vs numerical Biot-Savart ring integral, and Az(r=0) = 0
    zs = np.array([-0.06, -0.03, 0.0, 0.03, 0.06])
    pts = np.column_stack([np.zeros(len(zs)), zs])
    az_ax = np.asarray(sol.point_eval("mf.Az", 0, pts), float)
    bz_ax = np.asarray(sol.point_eval("mf.By", 0, pts), float)
    bz_ref = np.array([_biot_savart_rect_axis_bz(r1, r2, h, z, N * ic / area) for z in zs])
    assert float(np.max(np.abs(az_ax))) < 1e-12
    assert np.all(bz_ax > 0.0) and np.all(bz_ref > 0.0)
    assert float(np.max(np.abs(bz_ax - bz_ref)) / np.max(np.abs(bz_ref))) < 0.05

    # Same sign and same L = 2*W_mag/I^2 as standalone mf.coil (no circuit)
    m0, geo0, _cd0 = _build_axis_case(False)
    f0, _ = _run_case(m0, elmer, "es_m5_a0_")
    sol0 = Solution(f0)
    bind_results(m0, sol0, geo0)
    bz0 = float(sol0.point_eval("mf.By", 0, np.array([[0.0, 0.0]]))[0])
    assert bz0 > 0.0 and bz0 == pytest.approx(bz_ax[2] / ic, rel=1e-4)
    L_cir = 2.0 * wmag / (ic ** 2)
    L_alone = 2.0 * float(sol0.scalar("mf.W_mag", 0)) / (1.0 ** 2)
    assert L_cir == pytest.approx(L_alone, rel=1e-4)

    # Axisymmetric DC network: 2 parallel coils (N1=100, N2=200) fed through R_ext = 1 ohm from V = 2 V
    mn = B.new_model("2Daxi", ["mf", "cir"], "stationary")
    comp = mn.component
    g = comp.child("geometry")
    ag = mn.create("geom.rectangle", g, index=0, w="0.2", h="0.4", x="0", y="-0.2")
    g1 = mn.create("geom.rectangle", g, index=1, w="0.02", h="0.02", x="0.02", y="0.02")
    g2 = mn.create("geom.rectangle", g, index=2, w="0.02", h="0.02", x="0.02", y="-0.04")
    mn.create("geom.union", g, index=3, input=[ag.tag, g1.tag, g2.tag])
    geon = build_geometry(mn, display=False)
    c1 = geon.select("domain", xmin=0.019, xmax=0.041, ymin=0.019, ymax=0.041)
    c2 = geon.select("domain", xmin=0.019, xmax=0.041, ymin=-0.041, ymax=-0.019)
    ad = [d for d in geon.select("domain") if d not in c1 + c2]
    B.add_material(mn, "Copper", domains=c1 + c2)
    B.add_material(mn, "Air", domains=ad)
    mf = comp.child("physics.mf")
    B.add_feature(mn, mf, "mf.coil", c1, type="stranded", N="100", cross_section="4e-4[m^2]", p="2", n="0")
    B.add_feature(mn, mf, "mf.coil", c2, type="stranded", N="200", cross_section="4e-4[m^2]", p="2", n="0")
    cir = comp.child("physics.cir")
    B.add_feature(mn, cir, "cir.vsource", c1, V0="2[V]", p="1", n="0")
    mn.create("cir.resistor", cir, R="1[ohm]", p="1", n="2")
    comp.child("mesh").props["size"] = "7"
    fn, _ = _run_case(mn, elmer, "es_m5_anet_")
    soln = Solution(fn)
    bind_results(mn, soln, geon)
    R1 = 2.0 * math.pi * 0.03 * (100 ** 2) / (SIGMA_CU * 4e-4)
    R2 = 2.0 * math.pi * 0.03 * (200 ** 2) / (SIGMA_CU * 4e-4)
    Rpar = (R1 * R2) / (R1 + R2)
    Is_ref = 2.0 / (1.0 + Rpar)
    V2_ref = Is_ref * Rpar
    assert float(soln.scalar("cir.vsource1_i", 0)) == pytest.approx(Is_ref, rel=1e-4)
    assert float(soln.scalar("cir.v_2", 0)) == pytest.approx(V2_ref, rel=1e-4)
    assert float(soln.scalar("mf.ICoil_1", 0)) == pytest.approx(V2_ref / R1, rel=1e-4)
    assert float(soln.scalar("mf.ICoil_2", 0)) == pytest.approx(V2_ref / R2, rel=1e-4)


def _check_m5_massive_axi_dc_and_harmonic_power(elmer):
    """Massive coil checks:
    1) 2D axisymmetric DC resistance = 2*pi / (sigma * h * ln(r2/r1)) for r1 = 0.01, r2 = 0.03 (differs by 9.86 % > 5 %
       from the naive 2*pi*r_mean / (sigma * A));
    2) Low-frequency (0.1 Hz) massive coil resistance matches DC resistance in both 2D Cartesian and 2D axisymmetric;
    3) High-frequency (500 Hz, skin depth delta = 2.91 mm < 20 mm coil width) massive coil in both 2D Cartesian and
       2D axisymmetric: circuit power Re(V conj(I))/2 matches Elmer's eddy-current power scalar and the volume integral
       of mf.Q_loss over the coil (and Re(Z) > 2 * R_dc due to skin effect)."""
    r1, r2, h = 0.01, 0.03, 0.02
    area = (r2 - r1) * h
    r_mean = 0.5 * (r1 + r2)
    R_axi_dc = 2.0 * math.pi / (SIGMA_CU * h * math.log(r2 / r1))
    R_axi_naive = 2.0 * math.pi * r_mean / (SIGMA_CU * area)
    assert abs(R_axi_naive - R_axi_dc) / R_axi_dc > 0.05      # 9.86 % apart
    R_2d_dc = 1.0 / (SIGMA_CU * area)

    # 1. Axisymmetric massive DC
    m_dc, geo_dc, cd_dc, _ad = _make_axi_coil_model("stationary", with_circuit=True, coil_type="massive",
                                                    r1=r1, r2=r2, h=h, V=1.0, R_ext=1e-3, R_air=0.2, H_air=0.3,
                                                    size="6", coil_n=12)
    f_dc, _ = _run_case(m_dc, elmer, "es_m5_mdc_")
    sol_dc = Solution(f_dc)
    bind_results(m_dc, sol_dc, geo_dc)
    rc_dc = float(sol_dc.scalar("mf.RCoil_1", 0))
    ic_dc = float(sol_dc.scalar("mf.ICoil_1", 0))
    vc_dc = float(sol_dc.scalar("mf.VCoil_1", 0))
    assert rc_dc == pytest.approx(R_axi_dc, rel=1e-3)
    assert abs(rc_dc - R_axi_naive) / R_axi_dc > 0.08
    assert float(sol_dc.integrate("mf.Q_loss", 0, level="domain", entities=cd_dc, revolved=True)) == pytest.approx(
        vc_dc * ic_dc, rel=0.01
    )

    # 2 & 3. Frequency Domain massive coils (2D Cartesian & 2D axisymmetric) at 0.1 Hz (DC limit) and 500 Hz (skin)
    delta_500 = math.sqrt(2.0 / (2.0 * math.pi * 500.0 * MU0 * SIGMA_CU))
    assert delta_500 < 0.2 * (r2 - r1)                        # delta = 2.91 mm << 20 mm coil width

    for dim, r_dc_ref in (("2D", R_2d_dc), ("2Daxi", R_axi_dc)):
        for freq, coil_n in ((0.1, 12), (500.0, 40)):
            if dim == "2D":
                m = B.new_model("2D", ["mf", "cir"], "study.freq")
                comp = m.component
                g = comp.child("geometry")
                ag = m.create("geom.rectangle", g, index=0, w="0.2", h="0.2", x="-0.1", y="-0.1")
                cg = m.create("geom.rectangle", g, index=1, w="0.02", h="0.02", x="-0.01", y="-0.01")
                m.create("geom.union", g, index=2, input=[ag.tag, cg.tag])
                geo = build_geometry(m, display=False)
                cd = geo.select("domain", xmin=-0.011, xmax=0.011, ymin=-0.011, ymax=0.011)
                ad = [d for d in geo.select("domain") if d not in cd]
                B.add_material(m, "Copper", domains=cd)
                B.add_material(m, "Air", domains=ad)
                B.add_feature(m, comp.child("physics.mf"), "mf.coil", cd, type="massive", cross_section="4e-4[m^2]")
                cir = comp.child("physics.cir")
                B.add_feature(m, cir, "cir.vsource", cd, V0="1[V]")
                m.create("cir.resistor", cir, R="1e-3[ohm]")
                B.study_steps(m.studies()[0])[0].props["freqs"] = str(freq)
                mesh = comp.child("mesh")
                mesh.props["sequence"] = "user"
                mesh.props["size"] = "6"
                B.add_feature(m, mesh, "mesh.distribution", list(geo.adj_down["domain"][cd[0]]), n=coil_n)
            else:
                m, geo, cd, _ad = _make_axi_coil_model("study.freq", with_circuit=True, coil_type="massive",
                                                       r1=r1, r2=r2, h=h, V=1.0, R_ext=1e-3, freq=freq,
                                                       R_air=0.2, H_air=0.3, size="6", coil_n=coil_n)
            folder, _ = _run_case(m, elmer, f"es_m5_m_{dim}_{int(freq)}_")
            sol = Solution(folder)
            bind_results(m, sol, geo)
            ic = complex(sol.scalar("mf.ICoil_1", 0))
            vc = complex(sol.scalar("mf.VCoil_1", 0))
            zc = complex(sol.scalar("mf.ZCoil_1", 0))
            if freq < 1.0:
                assert zc.real == pytest.approx(r_dc_ref, rel=1e-3), (dim, zc.real, r_dc_ref)
            else:
                assert zc.real > 2.0 * r_dc_ref, (dim, zc.real, r_dc_ref)
                p_cir = 0.5 * (vc * ic.conjugate()).real
                rev = (dim == "2Daxi")
                p_elmer = float(sol.scalars()["res: eddy current power"][-1]) * (2.0 * math.pi if rev else 1.0)
                p_qloss = float(sol.integrate("mf.Q_loss", 0, level="domain", entities=cd, revolved=rev))
                assert p_elmer == pytest.approx(p_cir, rel=1e-4), (dim, p_elmer, p_cir)
                # Side-resolved mf.Q_loss ("joule heating e") matches circuit power Re(V conj(I))/2 within 1 %
                assert p_qloss == pytest.approx(p_cir, rel=0.01), (dim, p_qloss, p_cir)


def _check_m5_axi_inductance_published_and_convergence(elmer):
    """2D axisymmetric coil inductance vs Weinstein (1884) / Rosa & Grover (1912) Eq. (88):
    1) Mesh convergence on an even mesh at fixed R_air = 0.30 m (h = 20, 10, 6 mm -> mesh change < 0.1 %);
    2) Domain-truncation convergence at fixed even inner mesh (h = 6 mm, R_air = 0.15, 0.30, 0.60 m -> remaining
       error < 0.2 % at R_air = 0.60 m);
    3) 2*W_mag/|I|^2 agrees with Im(Z)/omega (mf.LCoil_1) and harmonic stranded Q_loss agrees with Re(V conj(I))/2
       within 1 %; plus axisymmetric harmonic network."""
    r1, r2, h, N = 0.04, 0.06, 0.02, 100
    a = 0.5 * (r1 + r2)
    L_ref = _weinstein_square_coil_inductance(a, h, N)

    def _run_even_ind(R_air, h_in, h_out, tag):
        m = B.new_model("2Daxi", ["mf", "cir"], "study.freq")
        comp = m.component
        g = comp.child("geometry")
        ag = m.create("geom.rectangle", g, index=0, w=str(R_air), h=str(2.0 * R_air), x="0", y=str(-R_air))
        cg = m.create("geom.rectangle", g, index=1, w=str(r2 - r1), h=str(h), x=str(r1), y=str(-h / 2.0))
        if R_air > 0.16:
            ig = m.create("geom.rectangle", g, index=2, w="0.15", h="0.30", x="0", y="-0.15")
            m.create("geom.union", g, index=3, input=[ag.tag, ig.tag, cg.tag])
        else:
            m.create("geom.union", g, index=2, input=[ag.tag, cg.tag])
        geo = build_geometry(m, display=False)
        cd = geo.select("domain", xmin=r1 - 1e-5, xmax=r2 + 1e-5, ymin=-h / 2.0 - 1e-5, ymax=h / 2.0 + 1e-5)
        ad = [d for d in geo.select("domain") if d not in cd]
        B.add_material(m, "Copper", domains=cd)
        B.add_material(m, "Air", domains=ad)
        B.add_feature(m, comp.child("physics.mf"), "mf.coil", cd, type="stranded", N=str(N),
                      cross_section=f"{(r2 - r1) * h}[m^2]")
        cir = comp.child("physics.cir")
        B.add_feature(m, cir, "cir.vsource", cd, V0="1[V]")
        m.create("cir.resistor", cir, R="1[ohm]")
        B.study_steps(m.studies()[0])[0].props["freqs"] = "100"
        mesh = comp.child("mesh")
        mesh.props["sequence"] = "user"
        m.create("mesh.size", mesh, scope="entire", mode="custom", hmax=str(h_out), hmin=str(h_in * 0.5))
        inner_d = geo.select("domain", xmin=-1e-5, xmax=0.151, ymin=-0.151, ymax=0.151)
        B.add_feature(m, mesh, "mesh.size", inner_d, scope="domain", mode="custom",
                      hmax=str(h_in), hmin=str(h_in * 0.5))
        folder, _ = _run_case(m, elmer, f"es_m5_{tag}_")
        sol = Solution(folder)
        bind_results(m, sol, geo)
        L_z = float(sol.scalar("mf.LCoil_1", 0))
        I_f = complex(sol.scalar("mf.ICoil_1", 0))
        V_f = complex(sol.scalar("mf.VCoil_1", 0))
        L_w = 2.0 * float(sol.scalar("mf.W_mag", 0)) / (abs(I_f) ** 2)
        assert L_w == pytest.approx(L_z, rel=1e-3), (tag, L_w, L_z)
        return L_z, sol, cd, I_f, V_f

    # 1. Mesh convergence at fixed R_air = 0.30 m: coarse (20 mm) -> medium (10 mm) -> fine (6 mm)
    L_m20, _, _, _, _ = _run_even_ind(0.30, 0.020, 0.025, "m20")
    L_m10, _, _, _, _ = _run_even_ind(0.30, 0.010, 0.025, "m10")
    L_m06, sol_30, cd_30, I_30, V_30 = _run_even_ind(0.30, 0.006, 0.025, "m06")
    assert abs(L_m06 - L_m10) < abs(L_m10 - L_m20)
    assert abs(L_m06 - L_m10) / L_m06 < 0.0015
    # Stranded harmonic side-resolved Q_loss matches Re(V conj(I))/2 within 1 %
    p_cir_30 = 0.5 * (V_30 * I_30.conjugate()).real
    p_ql_30 = float(sol_30.integrate("mf.Q_loss", 0, level="domain", entities=cd_30, revolved=True))
    assert p_ql_30 == pytest.approx(p_cir_30, rel=0.01)

    # 2. Domain-truncation convergence at fixed even inner mesh (h = 6 mm): R_air = 0.15, 0.30, 0.60 m
    L_d15, _, _, _, _ = _run_even_ind(0.15, 0.006, 0.010, "d15")
    L_d60, _, _, _, _ = _run_even_ind(0.60, 0.006, 0.050, "d60")
    errs = [abs(L_v - L_ref) / L_ref for L_v in (L_d15, L_m06, L_d60)]
    assert errs[2] < errs[1] < errs[0], f"truncation errors did not decrease monotonically: {errs}"
    assert errs[2] < 0.002, f"largest-domain inductance error {errs[2]:.4%} exceeds 0.2 %"

    # Axisymmetric harmonic network: 2 parallel coils (N1=100, N2=200)
    mn = B.new_model("2Daxi", ["mf", "cir"], "study.freq")
    comp = mn.component
    g = comp.child("geometry")
    ag = mn.create("geom.rectangle", g, index=0, w="0.2", h="0.4", x="0", y="-0.2")
    g1 = mn.create("geom.rectangle", g, index=1, w="0.02", h="0.02", x="0.02", y="0.02")
    g2 = mn.create("geom.rectangle", g, index=2, w="0.02", h="0.02", x="0.02", y="-0.04")
    mn.create("geom.union", g, index=3, input=[ag.tag, g1.tag, g2.tag])
    geon = build_geometry(mn, display=False)
    c1 = geon.select("domain", xmin=0.019, xmax=0.041, ymin=0.019, ymax=0.041)
    c2 = geon.select("domain", xmin=0.019, xmax=0.041, ymin=-0.041, ymax=-0.019)
    ad = [d for d in geon.select("domain") if d not in c1 + c2]
    B.add_material(mn, "Copper", domains=c1 + c2)
    B.add_material(mn, "Air", domains=ad)
    mf = comp.child("physics.mf")
    B.add_feature(mn, mf, "mf.coil", c1, type="stranded", N="100", cross_section="4e-4[m^2]", p="2", n="0")
    B.add_feature(mn, mf, "mf.coil", c2, type="stranded", N="200", cross_section="4e-4[m^2]", p="2", n="0")
    cir = comp.child("physics.cir")
    B.add_feature(mn, cir, "cir.vsource", c1, V0="2[V]", p="1", n="0")
    mn.create("cir.resistor", cir, R="1[ohm]", p="1", n="2")
    B.study_steps(mn.studies()[0])[0].props["freqs"] = "100"
    comp.child("mesh").props["size"] = "7"
    fn, _ = _run_case(mn, elmer, "es_m5_fnet_")
    soln = Solution(fn)
    bind_results(mn, soln, geon)
    isrc = complex(soln.scalar("cir.vsource1_i", 0))
    i1 = complex(soln.scalar("mf.ICoil_1", 0))
    i2 = complex(soln.scalar("mf.ICoil_2", 0))
    v2 = complex(soln.scalar("cir.v_2", 0))
    assert abs(isrc - (i1 + i2)) < 1e-9
    assert abs(v2 - complex(soln.scalar("mf.VCoil_1", 0))) < 1e-9
    assert abs(v2 - complex(soln.scalar("mf.VCoil_2", 0))) < 1e-9


def _check_m5_axi_rl_step_and_network(elmer):
    """2D axisymmetric Time Dependent R-L step: follows (V/R)*(1 - exp(-t*(R_ext+R)/L)) with error shrinking on
    time-step refinement (measured ~6.8 %, 2.8 %, 0.9 % for substeps 1, 2, 4: faster than first order because the
    coil's magnetic flux follows the BDF-2 time integration of the study), plus late-time side-resolved Q_loss within
    1 % of I^2 R and an axisymmetric transient network (2 parallel coils, KCL)."""
    r1, r2, h, N, R_ext, V = 0.02, 0.04, 0.02, 100, 1.0, 1.0
    area = (r2 - r1) * h
    R_coil = 2.0 * math.pi * 0.5 * (r1 + r2) * (N ** 2) / (SIGMA_CU * area)
    R_tot = R_ext + R_coil

    m_dc, geo_dc, _cd, _ad = _make_axi_coil_model("stationary", with_circuit=True, coil_type="stranded",
                                                  r1=r1, r2=r2, h=h, N=N, V=V, R_ext=R_ext,
                                                  R_air=0.2, H_air=0.4, size="6")
    f_dc, _ = _run_case(m_dc, elmer, "es_m5_rldc_")
    sol_dc = Solution(f_dc)
    bind_results(m_dc, sol_dc, geo_dc)
    i_dc = float(sol_dc.scalar("mf.ICoil_1", 0))
    L_axi = 2.0 * float(sol_dc.scalar("mf.W_mag", 0)) / (i_dc ** 2)
    tau = L_axi / R_tot

    errs = []
    sol_t_last, cd_t_last = None, None
    for sub in (1, 2, 4):
        mt, geot, cd_t, _ad = _make_axi_coil_model("time", with_circuit=True, coil_type="stranded",
                                                   r1=r1, r2=r2, h=h, N=N, V=V, R_ext=R_ext,
                                                   R_air=0.2, H_air=0.4, size="6")
        step = B.study_steps(mt.studies()[0])[0]
        step.props["times"] = "range(0,2e-4,2e-3)"
        step.props["substeps"] = sub
        ft, _ = _run_case(mt, elmer, f"es_m5_rlt{sub}_")
        sol_t = Solution(ft)
        bind_results(mt, sol_t, geot)
        ts = np.array([fr.value for fr in sol_t.frames])
        is_ = np.array([float(sol_t.scalar("mf.ICoil_1", k)) for k in range(len(sol_t.frames))])
        want = (V / R_tot) * (1.0 - np.exp(-ts / tau))
        errs.append(float(np.max(np.abs(is_ - want)) / (V / R_tot)))
        sol_t_last, cd_t_last = sol_t, cd_t
    assert errs[2] < 0.015, f"fine axi R-L error {errs[2]:.4%} exceeds 1.5 %"
    assert errs[0] > 1.7 * errs[1] and errs[1] > 1.7 * errs[2], f"error did not shrink as expected with dt: {errs}"
    # Side-resolved Q_loss at the last step matches I^2 * R_coil within 1 %
    k_last = len(sol_t_last.frames) - 1
    i_last = float(sol_t_last.scalar("mf.ICoil_1", k_last))
    p_ql_t = float(sol_t_last.integrate("mf.Q_loss", k_last, level="domain", entities=cd_t_last, revolved=True))
    assert p_ql_t == pytest.approx((i_last ** 2) * R_coil, rel=0.01)

    # Axisymmetric transient network: 2 parallel coils
    mn = B.new_model("2Daxi", ["mf", "cir"], "time")
    comp = mn.component
    g = comp.child("geometry")
    ag = mn.create("geom.rectangle", g, index=0, w="0.2", h="0.4", x="0", y="-0.2")
    g1 = mn.create("geom.rectangle", g, index=1, w="0.02", h="0.02", x="0.02", y="0.02")
    g2 = mn.create("geom.rectangle", g, index=2, w="0.02", h="0.02", x="0.02", y="-0.04")
    mn.create("geom.union", g, index=3, input=[ag.tag, g1.tag, g2.tag])
    geon = build_geometry(mn, display=False)
    c1 = geon.select("domain", xmin=0.019, xmax=0.041, ymin=0.019, ymax=0.041)
    c2 = geon.select("domain", xmin=0.019, xmax=0.041, ymin=-0.041, ymax=-0.019)
    ad = [d for d in geon.select("domain") if d not in c1 + c2]
    B.add_material(mn, "Copper", domains=c1 + c2)
    B.add_material(mn, "Air", domains=ad)
    mf = comp.child("physics.mf")
    B.add_feature(mn, mf, "mf.coil", c1, type="stranded", N="100", cross_section="4e-4[m^2]", p="2", n="0")
    B.add_feature(mn, mf, "mf.coil", c2, type="stranded", N="200", cross_section="4e-4[m^2]", p="2", n="0")
    cir = comp.child("physics.cir")
    B.add_feature(mn, cir, "cir.vsource", c1, V0="2[V]", p="1", n="0")
    mn.create("cir.resistor", cir, R="1[ohm]", p="1", n="2")
    step = B.study_steps(mn.studies()[0])[0]
    step.props["times"] = "range(0,2e-4,1e-3)"
    step.props["substeps"] = 2
    comp.child("mesh").props["size"] = "7"
    fn, _ = _run_case(mn, elmer, "es_m5_tnet_")
    soln = Solution(fn)
    bind_results(mn, soln, geon)
    k = len(soln.frames) - 1
    isrc = float(soln.scalar("cir.vsource1_i", k))
    i1 = float(soln.scalar("mf.ICoil_1", k))
    i2 = float(soln.scalar("mf.ICoil_2", k))
    assert isrc > 0.0 and i1 > 0.0 and i2 > 0.0
    assert abs(isrc - (i1 + i2)) < 1e-9
    assert float(soln.scalar("cir.v_2", k)) == pytest.approx(float(soln.scalar("mf.VCoil_1", k)), rel=1e-9)


def test_m5b_massive_axis_refusal_and_joule_heating_side_field(tmp_path):
    """Pure-Python checks for M5b:
    1) 2D axisymmetric massive coil touching r = 0 is refused before running (singular J = sigma*V/(2*pi*r)), while
       an axisymmetric stranded coil touching r = 0 and a 2D Cartesian massive coil touching x = 0 stay allowed;
    2) mf SIF emits 'Scalar Field 1 = String \"joule heating e\"' in Result Output Sides across all 3 study types
       and lists 'joule heating e' in meta['side_fields'], while ec (ec.Qrh) does not;
    3) An older saved mf solution without 'joule heating e' in sides still opens and integrates mf.Q_loss."""
    # 1. Axisymmetric massive coil touching r = 0: refused
    m_bad, geo_bad, _cd, _ad = _make_axi_coil_model("stationary", with_circuit=True, coil_type="massive",
                                                    r1=0.0, r2=0.02, h=0.02, R_air=0.2, H_air=0.3)
    with pytest.raises(ValueError, match=r"(?i)r\s*=\s*0|symmetry axis"):
        build_sif(m_bad, m_bad.studies()[0], B.study_steps(m_bad.studies()[0])[0], geo_bad, 10)

    # Axisymmetric stranded coil touching r = 0: allowed
    m_str, geo_str, _cd, _ad = _make_axi_coil_model("stationary", with_circuit=True, coil_type="stranded",
                                                    r1=0.0, r2=0.02, h=0.02, R_air=0.2, H_air=0.3)
    assert 'Coil Type = String "stranded"' in build_sif(
        m_str, m_str.studies()[0], B.study_steps(m_str.studies()[0])[0], geo_str, 10
    ).text

    # 2D Cartesian massive coil touching x = 0: allowed
    m_2d = B.new_model("2D", ["mf", "cir"], "stationary")
    comp = m_2d.component
    m_2d.create("geom.rectangle", comp.child("geometry"), index=0, w="0.02", h="0.02", x="0", y="-0.01")
    geo_2d = build_geometry(m_2d, display=False)
    dom_2d = list(geo_2d.select("domain"))
    B.add_material(m_2d, "Copper", all_domains=True)
    B.add_feature(m_2d, comp.child("physics.mf"), "mf.coil", dom_2d, type="massive", cross_section="4e-4[m^2]")
    B.add_feature(m_2d, comp.child("physics.cir"), "cir.vsource", dom_2d, V0="1[V]")
    assert 'Coil Type = String "massive"' in build_sif(
        m_2d, m_2d.studies()[0], B.study_steps(m_2d.studies()[0])[0], geo_2d, 10
    ).text

    # 2. mf SIF emits Scalar Field 1 = String "joule heating e" in all 3 study types; ec does not
    for sk in ("stationary", "time", "study.freq"):
        m_mf, geo_mf, _cd, _ad = _make_axi_coil_model(sk, with_circuit=True, coil_type="stranded", freq=100.0)
        st = m_mf.studies()[0]
        step = B.study_steps(st)[0]
        if sk == "time":
            step.props["times"] = "range(0,1e-4,5e-4)"
        sif = build_sif(m_mf, st, step, geo_mf, 10)
        assert 'Scalar Field 1 = String "joule heating e"' in sif.text, sk
        assert "joule heating e" in (sif.meta.get("side_fields") or []), sk

    m_ec = B.new_model("2D", ["ec"], "stationary")
    m_ec.create("geom.rectangle", m_ec.component.child("geometry"), index=0, w="0.1", h="0.05")
    geo_ec = build_geometry(m_ec, display=False)
    B.add_material(m_ec, "Copper", all_domains=True)
    sif_ec = build_sif(m_ec, m_ec.studies()[0], B.study_steps(m_ec.studies()[0])[0], geo_ec, 10)
    assert "joule heating e" not in sif_ec.text
    assert "joule heating e" not in (sif_ec.meta.get("side_fields") or [])

    # 3. Older saved solution without joule heating e still opens and integrates nodal mf.Q_loss
    import json
    import pyvista as pv

    folder = tmp_path / "old_mf"
    res = folder / "results"
    res.mkdir(parents=True)
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    tri = np.array([[0, 1, 2]], dtype=np.int64)
    np.savez_compressed(folder / "mesh.npz", nodes=pts, sdim=2, scale=1.0, unit="m", order=1, bulk_1_2_0=tri)
    grid = pv.UnstructuredGrid(np.array([3, 0, 1, 2]), np.array([5], dtype=np.uint8), pts)
    grid.point_data["az"] = np.zeros(3, dtype=float)
    grid.point_data["joule heating"] = np.full(3, 10.0, dtype=float)
    grid.save(str(res / "case_t0001.vtu"))
    meta = {"kind": "study.stationary", "physics": ["mf"], "axi": False,
            "side_fields": ["magnetic flux density e", "magnetic field strength e"]}
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    sol_old = Solution(str(folder))
    assert float(sol_old.integrate("mf.Q_loss", 0, level="domain", entities=[1])) == pytest.approx(5.0, rel=1e-6)
