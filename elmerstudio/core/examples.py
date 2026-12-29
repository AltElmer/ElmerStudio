"""Example models (the 'Application Libraries'), built with the scripting API."""
from __future__ import annotations

import numpy as np

from . import builder as B
from .geometry import build_geometry


def _params(m, rows):
    m.global_defs.child("params").props["table"] = [{"name": n, "expr": e, "descr": d} for n, e, d in rows]


def busbar():
    """Joule heating of a copper busbar (electric currents + heat transfer)."""
    m = B.new_model("3D", ["@jh"], "stationary")
    m.root.label = "busbar"
    _params(m, [("L", "9[cm]", "Length"), ("tbb", "5[mm]", "Thickness"), ("wbb", "5[cm]", "Width"),
                ("rad_1", "6[mm]", "Bolt hole radius"), ("Vtot", "20[mV]", "Applied voltage"),
                ("htc", "5[W/(m^2*K)]", "Heat transfer coefficient")])
    g = m.component.child("geometry")
    g.props["unit"] = "mm"
    b1 = m.create("geom.block", g, index=0, w="L+2*tbb", d="wbb", h="tbb")
    b2 = m.create("geom.block", g, index=1, w="tbb", d="wbb", h="L", x="0", z="tbb")
    b3 = m.create("geom.block", g, index=2, w="tbb", d="wbb", h="L/2", x="L+tbb", z="-L/2+tbb")
    u = m.create("geom.union", g, index=3, input=[b1.tag, b2.tag, b3.tag], interior=False)
    c1 = m.create("geom.cylinder", g, index=4, r="rad_1", h="3*tbb", x="-tbb", y="wbb/2", z="L*0.75", axis="x")
    c2 = m.create("geom.cylinder", g, index=5, r="rad_1", h="3*tbb", x="L", y="wbb/2", z="-L/4", axis="x")
    m.create("geom.difference", g, index=6, input=[u.tag], tools=[c1.tag, c2.tag])
    B.add_material(m, "Copper", all_domains=True)
    geo = build_geometry(m, display=False)
    top = geo.select("boundary", zmin=90 + 5 - 1e-6)            # top end of the tall leg
    bottom = geo.select("boundary", zmax=-45 + 5 + 1e-6)        # bottom end of the short leg
    ec = m.component.child("physics.ec")
    B.add_feature(m, ec, "ec.pot", top, V0="Vtot")
    B.add_feature(m, ec, "ec.ground", bottom)
    ht = m.component.child("physics.ht")
    allb = geo.numbers["boundary"]
    B.add_feature(m, ht, "ht.heatflux", [b for b in allb if b not in top + bottom], type="convective", h="htc",
                  Text="293.15[K]")
    B.add_feature(m, ht, "ht.temperature", top + bottom, T0="293.15[K]")
    return m


def cantilever_eigen():
    m = B.new_model("3D", ["solid"], "eigen")
    m.root.label = "cantilever_eigen"
    _params(m, [("Lb", "1[m]", "Beam length"), ("hb", "5[cm]", "Height"), ("wb", "5[cm]", "Width")])
    g = m.component.child("geometry")
    m.create("geom.block", g, index=0, w="Lb", d="wb", h="hb")
    B.add_material(m, "Structural steel", all_domains=True)
    geo = build_geometry(m, display=False)
    B.add_feature(m, m.component.child("physics.solid"), "solid.fixed", geo.select("boundary", xmax=0))
    B.study_steps(m.studies()[0])[0].props["neig"] = 6
    return m


def heat_sink():
    m = B.new_model("3D", ["ht"], "stationary")
    m.root.label = "heat_sink"
    _params(m, [("P0", "10[W]", "Dissipated power"), ("nfin", "6", "Number of fins"),
                ("tf", "1.5[mm]", "Fin thickness"), ("pitch", "6[mm]", "Fin pitch"), ("hf", "25[mm]", "Fin height")])
    g = m.component.child("geometry")
    g.props["unit"] = "mm"
    base = m.create("geom.block", g, index=0, w="nfin*pitch", d="40", h="4")
    fin = m.create("geom.block", g, index=1, w="tf", d="40", h="hf", x="(pitch-tf)/2", z="4")
    arr = m.create("geom.array", g, index=2, input=[fin.tag], nx="6", ny="1", nz="1", dx="pitch", dy="0", dz="0")
    arr.props["nx"] = 6
    m.create("geom.union", g, index=3, input=[base.tag, arr.tag], interior=False)
    B.add_material(m, "Aluminum", all_domains=True)
    geo = build_geometry(m, display=False)
    ht = m.component.child("physics.ht")
    bottom = geo.select("boundary", zmax=0)
    B.add_feature(m, ht, "ht.heatflux", bottom, q0="P0/(nfin*pitch*40[mm])")
    others = [b for b in geo.numbers["boundary"] if b not in bottom]
    B.add_feature(m, ht, "ht.heatflux", others, type="convective", h="15[W/(m^2*K)]", Text="20[degC]")
    return m


def flow_cylinder():
    m = B.new_model("2D", ["spf"], "stationary")
    m.root.label = "flow_past_cylinder"
    _params(m, [("U0", "2[mm/s]", "Inlet velocity (Re = 20)"), ("D", "1[cm]", "Cylinder diameter")])
    g = m.component.child("geometry")
    r = m.create("geom.rectangle", g, index=0, w="0.22", h="0.041")
    c = m.create("geom.circle", g, index=1, r="D/2", x="0.05", y="0.02")
    m.create("geom.difference", g, index=2, input=[r.tag], tools=[c.tag])
    B.add_material(m, "Water, liquid", all_domains=True)
    geo = build_geometry(m, display=False)
    spf = m.component.child("physics.spf")
    B.add_feature(m, spf, "spf.inlet", geo.select("boundary", xmax=0), U0="U0")
    B.add_feature(m, spf, "spf.outlet", geo.select("boundary", xmin=0.22))
    m.component.child("mesh").props["size"] = "3"
    return m


def particle_cylinder():
    """The existing cylinder CFD example with reproducible flux injection and generic exposure."""
    m = flow_cylinder()
    m.root.label = "particle_transport_cylinder"
    ds = B.solution_dataset(m, m.studies()[0])
    node = m.create("results.particles", m.results, data=ds.tag, count=100, distribution="flux", seed=3,
                    max_time="400", max_step="0.5",
                    scalars=[{"name": "age", "expr": "1", "unit": "1"},
                             {"name": "distance", "expr": "spf.U", "unit": "m/s"}])
    ph = m.component.child("physics.spf")
    inlet = ph.child("spf.inlet").selection.entities
    outlet = ph.child("spf.outlet").selection.entities
    node.selection.entities = list(inlet)
    out = m.create("particle.outlet", node)
    out.selection.entities = list(outlet)
    # This example has inlet/outlet and impermeable cylinder/channel walls only.
    geo = build_geometry(m, display=False)
    wall = m.create("particle.wall", node)
    wall.selection.entities = [b for b in geo.numbers["boundary"] if b not in inlet + outlet]
    return m


def capacitor():
    m = B.new_model("2D", ["es"], "stationary")
    m.root.label = "capacitor_fringe"
    _params(m, [("V0", "1[kV]", "Plate voltage"), ("gap", "2[mm]", "Plate gap"), ("tp", "0.5[mm]", "Plate thickness"),
                ("wp", "10[mm]", "Plate width")])
    g = m.component.child("geometry")
    g.props["unit"] = "mm"
    box = m.create("geom.rectangle", g, index=0, w="40", h="30", base="center")
    p1 = m.create("geom.rectangle", g, index=1, w="wp", h="tp", base="center", y="(gap+tp)/2")
    p2 = m.create("geom.rectangle", g, index=2, w="wp", h="tp", base="center", y="-(gap+tp)/2")
    m.create("geom.difference", g, index=3, input=[box.tag], tools=[p1.tag, p2.tag])
    B.add_material(m, "Air", all_domains=True)
    geo = build_geometry(m, display=False)
    es = m.component.child("physics.es")
    upper = geo.select("boundary", xmin=-5, xmax=5, ymin=1, ymax=1.5)
    lower = geo.select("boundary", xmin=-5, xmax=5, ymin=-1.5, ymax=-1)
    B.add_feature(m, es, "es.pot", upper, V0="V0")
    B.add_feature(m, es, "es.ground", lower)
    return m


def capacitance_matrix():
    """Elmer Tutorial 12: Capacitance of two balls.

    Two perfectly conducting balls of radius a = 0.5 m, centres d = 2 m apart,
    inside an outer sphere of radius 5 m that stands in for free space.
    The geometry is imported from a STEP file (see issue #10).

    - ``es.terminal`` (Capacitance Body) on the two ball surfaces
    - ``es.infinity`` (Electric Infinity BC) on the outer sphere
    - ``StatElecSolver`` with ``Calculate Capacitance Matrix = True``
    - Permittivity of Vacuum = 1 (normalised capacitance C~ = C/ε₀)
    """
    m = B.new_model("3D", ["es"], "stationary")
    m.root.label = "capacitance_two_balls"
    _params(m, [])
    g = m.component.child("geometry")
    g.props["unit"] = "m"
    import os
    step_path = os.path.join(os.path.dirname(__file__), "cad", "capacitance_two_balls.step")
    if not os.path.isfile(step_path):
        raise FileNotFoundError(f"the geometry of the capacitance example, {step_path}, is not part of this installation")
    m.create("geom.import", g, index=0, tag="imp", file=step_path, heal=True)
    B.add_material(m, "Air", all_domains=True)
    geo = build_geometry(m, display=False)         # built here only to find the boundary numbers; the study builds it again
    es = m.component.child("physics.es")
    # The import creates one domain (air with two cavities) and three boundaries:
    # outer sphere + two ball surfaces
    bdy = geo.numbers["boundary"]
    if len(bdy) != 3:
        raise ValueError(f"the capacitance example expects 3 boundaries (outer sphere and two balls) from {step_path}, "
                         f"the import gave {len(bdy)}: {'; '.join(geo.messages) or 'no import messages'}")
    # Identify boundaries by their area: outer sphere (largest), two balls (equal, smaller)
    areas = {b: geo.measure["boundary"][b] for b in bdy}
    outer_b = max(areas, key=areas.get)
    ball_bs = [b for b in bdy if b != outer_b]
    # left ball (center x < 0) gets Capacitance Body 1, right ball gets Capacitance Body 2
    def cx_of_boundary(b):
        bb = np.asarray(geo.bbox_of["boundary"][b]).reshape(2, 3)
        return float((bb[0, 0] + bb[1, 0]) / 2)
    left_b = [b for b in ball_bs if cx_of_boundary(b) < 0][0]
    right_b = [b for b in ball_bs if cx_of_boundary(b) > 0][0]
    B.add_feature(m, es, "es.terminal", [left_b], **{"Capacitance Body": 1})
    B.add_feature(m, es, "es.terminal", [right_b], **{"Capacitance Body": 2})
    B.add_feature(m, es, "es.infinity", [outer_b])
    # Set Permittivity of Vacuum = 1 for normalised capacitance (C~ = C/ε₀)
    gnode = m.root.child("global")
    cnode = m.create("constants", gnode, tag="const")
    cnode.props["values"] = [{"name": "Permittivity of Vacuum", "expr": "1", "descr": "Normalised capacitance C~ = C/ε₀"}]
    # Mesh: custom, finer than the default preset. Mesh convergence study
    # (hmax 1.0 -> 0.125 m): C11 5.0509 -> 5.0423, C12 1.6787 -> 1.6714, and the
    # asymmetry of the two self-capacitances drops below 3e-4; below hmax = 0.25 m
    # the matrix moves by < 0.1 %. Against the exact bispherical series for two
    # spheres in free space (5.0428 and 1.6917) the model is +0.02 % (self) and
    # -1.1 % (mutual) at hmax = 0.25 m; the gap is the Electric Infinity BC at
    # R = 5 m, not discretization (see tests/test_tutorial_capacitance.py).
    mn = m.component.child("mesh")
    mn.props["sequence"] = "user"
    for ch in list(mn.children):
        if ch.kind == "mesh.size":
            mn.remove(ch)
    m.create("mesh.size", mn, mode="custom", hmax="0.25", hmin="0.05", hcurve="0.35")
    return m


def coil_axi():
    """Axisymmetric copper coil around an iron core: magnetic flux density."""
    m = B.new_model("2Daxi", ["mf"], "stationary")
    m.root.label = "coil_axisymmetric"
    _params(m, [("J0", "2[A/mm^2]", "Coil current density")])
    g = m.component.child("geometry")
    g.props["unit"] = "mm"
    air = m.create("geom.rectangle", g, index=0, w="100", h="200", y="-100")
    core = m.create("geom.rectangle", g, index=1, w="10", h="60", y="-30")
    coil = m.create("geom.rectangle", g, index=2, w="10", h="40", x="15", y="-20")
    m.create("geom.union", g, index=3, input=[air.tag, core.tag, coil.tag])
    B.add_material(m, "Air", all_domains=True)
    geo = build_geometry(m, display=False)
    core_d = geo.select("domain", xmax=10, ymin=-30, ymax=30)
    coil_d = geo.select("domain", xmin=15, xmax=25, ymin=-20, ymax=20)
    B.add_material(m, "Iron (soft magnetic)", core_d)
    B.add_material(m, "Copper", coil_d)
    mf = m.component.child("physics.mf")
    B.add_feature(m, mf, "mf.ecd", coil_d, Jz="J0")
    # magnetic insulation on the outer boundaries only; the symmetry axis r=0 is natural in Elmer's axisymmetric A-phi form
    return m


def transient_sphere():
    """Quenching of a steel sphere (2D axisymmetric, time dependent)."""
    m = B.new_model("2Daxi", ["ht"], "time")
    m.root.label = "sphere_quench"
    _params(m, [("R0", "2[cm]", "Sphere radius"), ("Tinit", "600[degC]", "Initial temperature")])
    g = m.component.child("geometry")
    m.create("geom.circle", g, index=0, r="R0", sector="180", rot="-90", x="0", y="0")
    B.add_material(m, "Structural steel", all_domains=True)
    geo = build_geometry(m, display=False)
    ht = m.component.child("physics.ht")
    ht.child("ht.init").props["T0"] = "Tinit"
    surf = [b for b in geo.numbers["boundary"] if geo.bbox_of["boundary"][b][3] > 1e-6]
    B.add_feature(m, ht, "ht.heatflux", surf, type="convective", h="500[W/(m^2*K)]", Text="20[degC]")
    B.study_steps(m.studies()[0])[0].props["times"] = "range(0,10,300)"
    return m


def slot_convection(D="10[mm]", HD="10", WD="5", tD="0.1", yD="0", dT="10[K]", cells=1.0, grading=6, study="stationary",
                    buoyancy=True):
    """Air exchanged through a horizontal slot in a vertical wall between a warm and a cold chamber (2D).

    The chamber height, the depth of each chamber, the wall thickness and the height of the slot above the middle are
    given in slot heights (HD, WD, tD, yD), so a sweep of D changes the Rayleigh number and nothing else.  The outer
    vertical walls are isothermal, all others insulated.  *cells* scales the number of cells in every direction,
    *grading* is the ratio of the largest to the smallest cell in the chambers.  Above D = 10 mm Elmer needs the time
    dependent study, above about 30 mm OpenFOAM too, although the flow still becomes steady at 50 mm.

    The geometry is seven rectangles (three per chamber and the slot), so that Gmsh's mapped mesh, ElmerGrid and
    blockMesh all make the same graded grid."""
    m = B.new_model("2D", ["spf", "ht"], study)
    m.root.label = "slot_convection"
    _params(m, [("D", D, "Height of the slot"), ("HD", HD, "Chamber height / D"), ("WD", WD, "Chamber depth / D"),
                ("tD", tD, "Wall thickness / D"), ("yD", yD, "Slot centre above the middle / D"),
                ("dT", dT, "Temperature difference"), ("T0", "298[K]", "Mean temperature"),
                ("mu0", "1.846e-5[Pa*s]", "Viscosity of air"), ("k0", "0.0262[W/(m*K)]", "Conductivity of air"),
                ("Pr", "0.708", "Prandtl number of air"), ("cp0", "Pr*k0/mu0", "Heat capacity"),
                ("rho0", "101325[Pa]/(287[J/(kg*K)]*T0)", "Density at the mean temperature"),
                ("beta0", "1/T0", "Thermal expansion of an ideal gas"),
                ("Ra", "g_const*beta0*dT*D^3*rho0^2*cp0/(mu0*k0)", "Rayleigh number of the slot"),
                ("Q0", "k0*dT/(2*WD/HD+2/pi*log(1/sin(pi/(2*HD))))",
                 "Heat flow without convection, thin wall and slot in the middle (W/m)")])
    g = m.component.child("geometry")
    ys = [("-HD*D/2", "(HD/2+yD-0.5)*D"), ("(yD-0.5)*D", "D"), ("(yD+0.5)*D", "(HD/2-yD-0.5)*D")]
    for i, (x, w) in enumerate((("-(WD+tD/2)*D", "WD*D"), ("tD/2*D", "WD*D"))):
        for j, (y, h) in enumerate(ys):
            m.create("geom.rectangle", g, index=3 * i + j, w=w, h=h, x=x, y=y)
    m.create("geom.rectangle", g, index=6, w="tD*D", h="D", x="-tD/2*D", y=ys[1][0])
    B.add_material(m, "Air", all_domains=True)
    m.component.child("materials").children[0].props.setdefault("values", {}).update(
        {"rho": "rho0", "mu": "mu0", "k": "k0", "Cp": "cp0", "alpha": "beta0"})
    geo = build_geometry(m, display=False)
    P = m.parameters()
    d, half_h, half_t = P["D"], P["HD"] * P["D"] / 2, P["tD"] * P["D"] / 2
    x_out, y_lo, y_hi = half_t + P["WD"] * d, (P["yD"] - 0.5) * d, (P["yD"] + 0.5) * d
    ht = m.component.child("physics.ht")
    ht.child("ht.init").props["T0"] = "T0"
    warm = B.add_feature(m, ht, "ht.temperature", geo.select("boundary", xmax=-x_out), T0="T0+dT/2")
    cold = B.add_feature(m, ht, "ht.temperature", geo.select("boundary", xmin=x_out), T0="T0-dT/2")
    warm.label, cold.label = "Warm wall", "Cold wall"
    c = B.add_coupling(m, "mp.nitf")
    c.props.update({"buoy": bool(buoyancy), "Tref": "T0"})
    # graded grid: fine at the walls, at the lips of the slot and in its opening
    mesh = m.component.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.mapped", mesh)
    n = lambda k: max(2, 2 * round(k * cells / 2))  # noqa: E731
    tol = 1e-6 * d
    spans = [("x", half_t, x_out, n(40), grading), ("x", -x_out, -half_t, n(40), grading), ("x", -half_t, half_t, n(6), 1),
             ("y", -half_h, y_lo, n(36), grading), ("y", y_lo, y_hi, n(24), 3), ("y", y_hi, half_h, n(36), grading)]
    for axis, lo, hi, count, ratio in spans:
        box = {f"{axis}min": lo - tol, f"{axis}max": hi + tol}
        other = 1 if axis == "x" else 0
        ents = [b for b in geo.select("boundary", **box)
                if geo.bbox_of["boundary"][b][other + 3] - geo.bbox_of["boundary"][b][other] < tol]
        B.add_feature(m, mesh, "mesh.distribution", ents, n=count, ratio=str(ratio), symmetric=True)
    return m


AIR_C, AIR_RHO = 343.0, 1.2


def _air(m):
    B.add_material(m, "Air", all_domains=True)
    mat = m.component.child("materials").children[0]
    mat.props.setdefault("values", {}).update({"c": str(AIR_C), "rho": str(AIR_RHO)})


def sphere_shell_setup(a=0.1, R=0.6, freqs="250 500 1000", mesh=None):
    """2D axisymmetric air between a sphere (radius a) and an outer sphere (R) -> (model, geo, inner, outer)."""
    m = B.new_model("2Daxi", ["acpr"], "freq")
    m.root.label = "sphere_in_air"
    g = m.component.child("geometry")
    o = m.create("geom.circle", g, index=0, r=str(R), sector="180", rot="-90")
    s = m.create("geom.circle", g, index=1, r=str(a))
    m.create("geom.difference", g, index=2, input=[o.tag], tools=[s.tag])
    _air(m)
    geo = build_geometry(m, display=False)
    bb = geo.bbox_of["boundary"]
    inner = [b for b in geo.numbers["boundary"] if max(abs(v) for v in bb[b][:2] + bb[b][3:5]) < a * 1.01]
    outer = [b for b in geo.numbers["boundary"] if bb[b][3] > R * 0.9]
    B.study_steps(m.studies()[0])[0].props["freqs"] = freqs
    if mesh:
        m.component.child("mesh").props["size"] = mesh
    return m, geo, inner, outer


def scatterer_setup(a=0.25, R=1.0, freqs="500 1400"):
    """COMSOL 'Spherical Scatterer' benchmark: rigid sphere in a plane wave along +z (total-field formulation)."""
    m, geo, inner, outer = sphere_shell_setup(a, R, freqs)
    m.root.label = "spherical_scatterer"
    _params(m, [("a_s", f"{a}[m]", "Sphere radius"), ("R_air", f"{R}[m]", "Air domain radius")])
    ac = m.component.child("physics.acpr")
    B.add_feature(m, ac, "acpr.swr", outer, incident="plane", p0="1[Pa]", dir="+z")
    B.add_feature(m, ac, "acpr.efc", inner)
    return m, geo, inner, outer


def loudspeaker_setup(freqs="200 400 700 1000", Rs=0.5):
    """Loudspeaker stand-in: a 6 cm piston on a closed 20 x 20 x 30 cm box radiating into a sphere of air."""
    m = B.new_model("3D", ["acpr"], "freq")
    m.root.label = "loudspeaker_radiation"
    _params(m, [("Rs", f"{Rs}[m]", "Radius of the air domain"), ("rp", "6[cm]", "Piston radius"),
                ("a0", "1[m/s^2]", "Piston acceleration")])
    g = m.component.child("geometry")
    air = m.create("geom.sphere", g, index=0, r="Rs")
    box = m.create("geom.block", g, index=1, w="0.2", d="0.2", h="0.3", x="-0.1", y="-0.1", z="-0.2")
    drv = m.create("geom.cylinder", g, index=2, r="rp", h="0.01", x="0", y="0", z="0.1", axis="z")
    m.create("geom.difference", g, index=3, input=[air.tag], tools=[box.tag, drv.tag])
    _air(m)
    geo = build_geometry(m, display=False)
    bb = geo.bbox_of["boundary"]
    piston = [b for b in geo.numbers["boundary"] if bb[b][2] > 0.11 - 1e-3 and bb[b][5] < 0.11 + 1e-3]
    outer = [b for b in geo.numbers["boundary"] if bb[b][3] - bb[b][0] > 0.5 * Rs]
    ac = m.component.child("physics.acpr")
    B.add_feature(m, ac, "acpr.nacc", piston, an="a0")
    B.add_feature(m, ac, "acpr.swr", outer)
    B.add_feature(m, ac, "acpr.efc", outer)
    B.study_steps(m.studies()[0])[0].props["freqs"] = freqs
    return m, geo, piston, outer


def dissolving_anode():
    """A wavy anode that dissolves and levels at constant voltage (secondary current distribution, moving boundary).

    The voltage is given and the current follows from it. Peaks are closer to the cathode, carry more current and
    dissolve faster. The reaction at the anode (linear kinetics here) slows this down."""
    m = B.new_model("2D", ["cd"], "time")
    m.root.label = "dissolving_anode"
    _params(m, [("lam", "200[um]", "Wavelength of the anode"), ("a0", "4[um]", "Amplitude of the anode"),
                ("L", "300[um]", "Gap to the cathode"), ("Vcell", "1[V]", "Cell voltage"),
                ("sig", "10[S/m]", "Conductivity of the electrolyte"),
                ("Rct", "2e-5[ohm*m^2]", "Reaction resistance of the anode")])
    g = m.component.child("geometry")
    g.props["unit"] = "um"
    wave = m.create("geom.paramcurve", g, index=0, xexpr="lam*s", yexpr="a0*cos(2*pi*s)", npts=121)
    rest = m.create("geom.polygon", g, index=1, ptype="open", xs="lam lam 0 0", ys="a0 L L a0")
    m.create("geom.tosolid", g, index=2).props["input"] = [wave.tag, rest.tag]
    sel = {}
    for i, (name, lim) in enumerate({"Anode": dict(ymax="L/2"), "Cathode": dict(ymin="L/2"), "Left": dict(xmax="lam/10"),
                                     "Right": dict(xmin="0.9*lam")}.items()):
        s = m.create("geom.boxsel", g, index=3 + i, level="boundary", **lim)
        s.label = name
        sel[name] = s.tag
    build_geometry(m, display=False)
    cd = m.component.child("physics.cd")
    cd.child("cd.elyte").props.update(sigma_src="user", sigma="sig")
    m.create("cd.es", cd, phis="Vcell", kin="expr", iexpr="eta/Rct", moving=True, M="55.845[g/mol]", nel="2",
             rhom="7870[kg/m^3]").selection.named = sel["Anode"]
    m.create("cd.pot", cd, phil0="0[V]").selection.named = sel["Cathode"]
    for w in ("Left", "Right"):
        m.create("cd.sym", cd).selection.named = sel[w]
    m.create("dg.ddom", m.component.child("definitions"))
    mesh = m.component.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.mapped", mesh)
    for name, n in (("Anode", 30), ("Cathode", 30), ("Left", 30), ("Right", 30)):
        m.create("mesh.distribution", mesh, n=n).selection.named = sel[name]
    build_geometry(m, display=False)
    next(c for c in m.studies()[0].children if c.kind == "study.time").props["times"] = "range(0,5,40)"
    return m


def hull_cell():
    """267 mL Hull cell (2D): secondary current distribution with a slanted cathode and acidic CuSO4 bath."""
    m = B.new_model("2D", ["cd"], "stationary")
    m.root.label = "hull_cell"
    _params(m, [("Vcell", "0.5[V]", "Applied cell voltage"), ("i0_c", "20[A/m^2]", "Exchange current density")])
    g = m.component.child("geometry")
    g.props["unit"] = "mm"
    # Standard 267 mL Hull cell plan view: short wall (anode) 64 mm, long wall 127 mm, base 48 mm -> slanted cathode
    m.create("geom.polygon", g, index=0, ptype="solid", xs="0 64 127 0", ys="0 0 100 100")
    B.add_material(m, "Copper sulfate bath (acidic CuSO4)", all_domains=True)
    geo = build_geometry(m, display=False)
    cd = m.component.child("physics.cd")
    anode = geo.select("boundary", xmax=1e-6)
    # Slanted cathode: the boundary whose xmin >= 64 - tol and xmax >= 127 - tol
    cathode = [b for b in geo.numbers["boundary"]
               if geo.bbox_of["boundary"][b][0] > 60 and geo.bbox_of["boundary"][b][3] > 120]
    B.add_feature(m, cd, "cd.es", anode, phis="Vcell", kin="bv", i0="i0_c")
    B.add_feature(m, cd, "cd.es", cathode, phis="0[V]", kin="bv", i0="i0_c")
    return m


def electropolishing_levelling():
    """Electropolishing roughness levelling (2D deforming anode): galvanostatic average current density."""
    m = B.new_model("2D", ["@ep_sec"], "time")
    m.root.label = "electropolishing_levelling"
    _params(m, [("lam", "200[um]", "Surface roughness wavelength"),
                ("L_gap", "300[um]", "Electrode gap"),
                ("a0", "5[um]", "Initial roughness amplitude"),
                ("i_avg", "2000[A/m^2]", "Average anodic current density (0.2 A/cm^2)")])
    g = m.component.child("geometry")
    g.props["unit"] = "um"
    pc = m.create("geom.paramcurve", g, index=0, xexpr="lam*s", yexpr="a0*cos(2*pi*s)", npts=61)
    rest = m.create("geom.polygon", g, index=1, ptype="open", xs="lam lam 0 0", ys="a0 L_gap L_gap a0")
    cs = m.create("geom.tosolid", g, index=2)
    cs.props["input"] = [pc.tag, rest.tag]
    b_an = m.create("geom.boxsel", g, index=3, level="boundary", ymax="L_gap/2")
    b_ca = m.create("geom.boxsel", g, index=4, level="boundary", ymin="L_gap/2")
    b_l = m.create("geom.boxsel", g, index=5, level="boundary", xmax="lam/10")
    b_r = m.create("geom.boxsel", g, index=6, level="boundary", xmin="0.9*lam")
    B.add_material(m, "Phosphoric-sulfuric acid (EP, typical)", all_domains=True)
    build_geometry(m, display=False)
    cd = m.component.child("physics.cd")
    cd.props["dist"] = "primary"
    an = m.create("cd.es", cd, control="avg_current", iavg="i_avg", phis="0.05[V]", kin="primary", moving=True,
                  M="55.845[g/mol]", nel="2", rhom="7930[kg/m^3]")
    an.selection.named = b_an.tag
    m.create("cd.pot", cd, phil0="0[V]").selection.named = b_ca.tag
    m.create("cd.sym", cd).selection.named = b_l.tag
    m.create("cd.sym", cd).selection.named = b_r.tag
    defs = m.component.child("definitions")
    for kind, opname in (("cpl.maximum", "maxop1"), ("cpl.minimum", "minop1"), ("cpl.average", "aveop1")):
        op = m.create(kind, defs, opname=opname, level="boundary")
        op.selection.level = "boundary"
        op.selection.all = False
        op.selection.named = b_an.tag
    mesh = m.component.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.mapped", mesh)
    for sel_tag, n in ((b_an.tag, 20), (b_ca.tag, 20), (b_l.tag, 16), (b_r.tag, 16)):
        m.create("mesh.distribution", mesh, n=n).selection.named = sel_tag
    build_geometry(m, display=False)
    B.study_steps(m.studies()[0])[0].props["times"] = "range(0, 60, 180)"
    return m


def electrochemical_heating_cell():
    """Electrolyte Joule heating and electrode overpotential heat with temperature-dependent conductivity."""
    m = B.new_model("2D", ["@ech"], "stationary")
    m.root.label = "electrochemical_heating"
    _params(m, [("Vcell", "2.0[V]", "Applied cell voltage"),
                ("T0", "293.15[K]", "Cooled electrode temperature"),
                ("alpha_s", "0.02[1/K]", "Conductivity temperature coefficient")])
    g = m.component.child("geometry")
    g.props["unit"] = "mm"
    m.create("geom.rectangle", g, index=0, w="10", h="5")
    B.add_material(m, "Sodium nitrate (NaNO3, 15 wt%)", all_domains=True)
    geo = build_geometry(m, display=False)
    cd = m.component.child("physics.cd")
    cd.child("cd.elyte").props.update(sigma_src="user", sigma="11[S/m]*(1+alpha_s*(T-T0))")
    bot = geo.select("boundary", ymax=1e-6)
    top = geo.select("boundary", ymin=5 - 1e-6)
    B.add_feature(m, cd, "cd.es", bot, phis="Vcell", kin="bv", i0="50[A/m^2]", film_on=True, Rfilm="1e-4[ohm*m^2]")
    B.add_feature(m, cd, "cd.pot", top, phil0="0[V]")
    ht = m.component.child("physics.ht")
    ht.child("ht.init").props["T0"] = "T0"
    B.add_feature(m, ht, "ht.temperature", bot + top, T0="T0")
    return m


EXAMPLES = {
    "busbar": ("Busbar - Joule heating (electric currents + heat transfer)", busbar),
    "heat_sink": ("Heat sink - conduction with convective cooling", heat_sink),
    "cantilever": ("Cantilever beam - eigenfrequencies", cantilever_eigen),
    "flow_cylinder": ("Flow past a cylinder - 2D laminar flow", flow_cylinder),
    "particle_cylinder": ("Particle transport - cylinder residence time and scalar exposure", particle_cylinder),
    "capacitor": ("Parallel-plate capacitor - fringing fields (2D electrostatics)", capacitor),
    "capacitance_matrix": ("Capacitance matrix - two conductors with Electric Infinity BC", capacitance_matrix),
    "dissolving_anode": ("Dissolving anode - levelling at constant voltage (2D current distribution, moving boundary)",
                         dissolving_anode),
    "coil": ("Coil with iron core - 2D axisymmetric magnetic fields", coil_axi),
    "sphere": ("Sphere quenching - 2D axisymmetric transient heat transfer", transient_sphere),
    "slot_convection": ("Slot in a wall - natural convection between two chambers (2D laminar flow + heat transfer)",
                        lambda: slot_convection(cells=0.6)),
    "loudspeaker": ("Loudspeaker radiation - 3D acoustics, exterior field and radiation patterns",
                    lambda: loudspeaker_setup()[0]),
    "scatterer": ("Spherical scatterer - acoustic scattering benchmark (2D axisymmetric)", lambda: scatterer_setup()[0]),
    "hull_cell": ("Hull cell - secondary current distribution in a 267 mL cell (2D electrochemistry)", hull_cell),
    "electropolishing": ("Electropolishing - galvanostatic roughness levelling (2D deforming anode)",
                         electropolishing_levelling),
    "electrochemical_heating": ("Electrochemical heating - Joule heating with sigma(T) and film resistance (2D)",
                                electrochemical_heating_cell),
}
