"""The models of the pdae-asymp examples and tutorial, each with the values it is compared with.

``MODELS`` maps a name to a function that returns ``(model, checks)``.  A check is ``(what, unit, how, reference)``:
*how(solution)* reads a value from a solution of either backend, and the reference is a closed form, or None where only
the two solvers can be compared.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from elmerstudio.core import builder as B  # noqa: E402
from elmerstudio.core.geometry import build_geometry  # noqa: E402


def _new(dim, physics, study="stationary", unit="mm"):
    m = B.new_model(dim, physics, study)
    g = m.component.child("geometry")
    g.props["unit"] = unit
    m.component.child("mesh").props["size"] = "3"            # Elmer's mesh ("Finer"); pdae-asymp has none
    return m, g


def _add(m, g, kind, **props):
    n = m.create(kind, g)
    n.props.update(props)
    return n


def _material(m, label, domains=None, **values):
    n = B.add_material(m, "Structural steel", domains, domains is None)
    n.label = label
    n.props["values"] = {**(n.get("values") or {}), **{k: str(v) for k, v in values.items()}}


def _plane(geo, axis, value):
    """The boundaries in the plane x, y or z = value, in geometry units."""
    return [b for b, q in geo.bbox_of["boundary"].items() if abs(q[axis] - value) < 1e-6 and abs(q[axis + 3] - value) < 1e-6]


def _heat(*sides):
    """The heat that leaves through *sides*, pairs of (boundaries, flux along the outward normal).  pdae-asymp's solutions
    have that flux as ht.ndflux, integrated over the exact outline; from Elmer's it is put together here."""
    def value(s):
        if s.meta.get("backend") == "pdae":
            return s.integrate("ht.ndflux", 0, "boundary", [b for bs, _f in sides for b in bs])
        return sum(s.integrate(f, 0, "boundary", bs) for bs, f in sides)
    return value


def heated_plate():
    """A square plate, 100 mm, heated evenly inside, its edges at 293.15 K."""
    m, g = _new("2D", ["ht"])
    _add(m, g, "geom.rectangle", w="100", h="100")
    _material(m, "Steel", k=50)
    geo = build_geometry(m, display=False)
    ht = m.component.child("physics.ht")
    B.add_feature(m, ht, "ht.temperature", list(geo.numbers["boundary"]), T0="293.15[K]")
    B.add_feature(m, ht, "ht.source", [1], Q0="1e6[W/m^3]")
    top = 1e6 * 0.1 ** 2 / 50 * sum(
        16 / math.pi ** 4 * (-1) ** ((i + j) // 2 - 1) / (i * j * (i * i + j * j)) for i in range(1, 400, 2) for j in range(1, 400, 2))
    return m, [("temperature in the middle", "K", lambda s: s.point_eval("T", 0, [[0.05, 0.05]])[0], 293.15 + top),
               ("heat through the edges", "W/m", _heat((_plane(geo, 0, 0), "-ht.tfluxx"), (_plane(geo, 0, 100), "ht.tfluxx"),
                                                    (_plane(geo, 1, 0), "-ht.tfluxy"), (_plane(geo, 1, 100), "ht.tfluxy")), 1e4)]


def hollow_cylinder():
    """Heat conduction through a pipe wall, radii 10 and 20 mm: T = T2 + dT log(r2/r)/log 2."""
    m, g = _new("2D", ["ht"])
    a, b = _add(m, g, "geom.circle", r="20"), _add(m, g, "geom.circle", r="10")
    _add(m, g, "geom.difference", input=[a.tag], tools=[b.tag])
    _material(m, "Steel", k=50)
    geo = build_geometry(m, display=False)
    inner = [b for b, q in geo.bbox_of["boundary"].items() if max(map(abs, q)) < 11]
    outer = [b for b in geo.numbers["boundary"] if b not in inner]
    ht = m.component.child("physics.ht")
    B.add_feature(m, ht, "ht.temperature", inner, T0="373.15[K]")
    B.add_feature(m, ht, "ht.temperature", outer, T0="293.15[K]")
    return m, [("temperature at r = 15 mm", "K", lambda s: s.point_eval("T", 0, [[0.015, 0.0]])[0],
                293.15 + 80 * math.log(20 / 15) / math.log(2)),
               ("heat through the outer wall", "W/m", _heat((outer, "(x*ht.tfluxx+y*ht.tfluxy)/sqrt(x^2+y^2)")),
                2 * math.pi * 50 * 80 / math.log(2))]


def two_materials():
    """An insulated furnace wall: 10 mm of insulation on 30 mm of ceramic, cooled by air on the outside."""
    m, g = _new("2D", ["ht"])
    _add(m, g, "geom.rectangle", w="10", h="20")
    _add(m, g, "geom.rectangle", w="30", h="20", x="10")
    _material(m, "Insulation", [1], k=1)
    _material(m, "Ceramic", [2], k=10)
    geo = build_geometry(m, display=False)
    ht = m.component.child("physics.ht")
    B.add_feature(m, ht, "ht.temperature", _plane(geo, 0, 0), T0="400[K]")
    B.add_feature(m, ht, "ht.heatflux", _plane(geo, 0, 40), type="convective", h="100", Text="300[K]")
    q = 100 / (0.01 / 1 + 0.03 / 10 + 1 / 100)
    return m, [("temperature between the layers", "K", lambda s: s.point_eval("T", 0, [[0.01, 0.01]])[0], 400 - q * 0.01),
               ("heat through the wall", "W/m", _heat((_plane(geo, 0, 40), "ht.tfluxx")), q * 0.02)]


def plate_with_hole():
    """A quarter of a 100 mm plate with a 20 mm hole, pulled with 10 MPa: the stress next to the hole."""
    m, g = _new("2D", ["solid"])
    a, b = _add(m, g, "geom.rectangle", w="50", h="50"), _add(m, g, "geom.circle", r="10")
    _add(m, g, "geom.difference", input=[a.tag], tools=[b.tag])
    _material(m, "Steel", E=2e11, nu=0.3, rho=7850)
    geo = build_geometry(m, display=False)
    so = m.component.child("physics.solid")
    so.props["plane"] = "stress"
    B.add_feature(m, so, "solid.symmetry", _plane(geo, 0, 0) + _plane(geo, 1, 0))
    B.add_feature(m, so, "solid.bload", _plane(geo, 0, 50), type="force", Fx="10[MPa]")
    m.component.child("mesh").props["size"] = "1"
    m.studies()[0].props["pdae_tol"] = "2e-3"
    return m, [("peak stress at the hole", "MPa", lambda s: s.point_eval("solid.sx", 0, [[0.0, 0.01]])[0] / 1e6, None),
               ("elongation of a quarter", "um", lambda s: 1e6 * s.point_eval("u", 0, [[0.05, 0.05]])[0], None)]


def heating_up():
    """A slab, 20 mm thick, from 300 K at rest: heated inside, both faces held at 300 K."""
    m, g = _new("2D", ["ht"], "time")
    _add(m, g, "geom.rectangle", w="20", h="5")
    _material(m, "Ceramic", k=10, rho=2000, Cp=500)
    geo = build_geometry(m, display=False)
    ht = m.component.child("physics.ht")
    ht.child("ht.init").props["T0"] = "300[K]"
    B.add_feature(m, ht, "ht.temperature", _plane(geo, 0, 0) + _plane(geo, 0, 20), T0="300[K]")
    B.add_feature(m, ht, "ht.source", [1], Q0="1e6[W/m^3]")
    m.studies()[0].children[0].props["times"] = "range(0,1,20)"
    m.studies()[0].props["pdae_tol"] = "1e-2"

    def exact(t):
        return 300 + sum(4 * 1e6 * 0.02 ** 2 / (10 * (n * math.pi) ** 3) * math.sin(n * math.pi / 2)
                         * (1 - math.exp(-1e-5 * (n * math.pi / 0.02) ** 2 * t)) for n in range(1, 60, 2))

    def at(t):
        return lambda s: s.point_eval("T", next(i for i, f in enumerate(s.frames) if abs(f.value - t) < 1e-9), [[0.01, 0.0025]])[0]
    return m, [("temperature in the middle, 2 s", "K", at(2), exact(2)), ("temperature in the middle, 20 s", "K", at(20), exact(20))]


def cooled_slab():
    """The same slab, suddenly cooled on one side by a flow: the condition jumps at t = 0, which no polynomial follows.
    The solver says so: this one stays above its tolerance."""
    m, g = _new("2D", ["ht"], "time")
    _add(m, g, "geom.rectangle", w="20", h="10")
    _material(m, "Ceramic", k=10, rho=2000, Cp=500)
    geo = build_geometry(m, display=False)
    ht = m.component.child("physics.ht")
    ht.child("ht.init").props["T0"] = "400[K]"
    B.add_feature(m, ht, "ht.heatflux", _plane(geo, 0, 20), type="convective", h="500", Text="300[K]")
    m.studies()[0].children[0].props["times"] = "range(0,5,40)"
    m.studies()[0].props.update({"pdae_tol": "1e-3", "pdae_time": "120", "nonconv": "keep"})

    def exact(x, t):                                 # Biot number h L/k = 1
        out, L, a = 0.0, 0.02, 1e-5
        for n in range(40):
            lo, hi = n * math.pi + 1e-12, n * math.pi + math.pi / 2 - 1e-12
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if mid * math.tan(mid) < 1.0 else (lo, mid)
            c = 4 * math.sin(lo) / (2 * lo + math.sin(2 * lo))
            out += c * math.exp(-lo * lo * a * t / L ** 2) * math.cos(lo * x / L)
        return 300 + 100 * out

    def at(x, t):
        return lambda s: s.point_eval("T", next(i for i, f in enumerate(s.frames) if abs(f.value - t) < 1e-9), [[x, 0.005]])[0]
    return m, [("cooled face, 5 s", "K", at(0.02, 5), exact(0.02, 5)), ("insulated face, 40 s", "K", at(0.0, 40), exact(0.0, 40))]


def cantilever_modes():
    """The bending frequencies of a steel strip, 200 x 10 mm, clamped at one end."""
    m, g = _new("2D", ["solid"], "eigen")
    _add(m, g, "geom.rectangle", w="200", h="10")
    _material(m, "Steel", E=2e11, nu=0.3, rho=7850)
    geo = build_geometry(m, display=False)
    so = m.component.child("physics.solid")
    so.props["plane"] = "stress"
    B.add_feature(m, so, "solid.fixed", _plane(geo, 0, 0))
    m.studies()[0].children[0].props["neig"] = 3
    m.studies()[0].props["pdae_tol"] = "5e-3"
    beam = [b ** 2 / (2 * math.pi * 0.2 ** 2) * math.sqrt(2e11 * 0.01 ** 2 / (12 * 7850)) for b in (1.875104, 4.694091)]
    return m, [("first frequency (slender beam)", "Hz", lambda s: s.frames[0].value, beam[0]),
               ("second frequency (slender beam)", "Hz", lambda s: s.frames[1].value, beam[1])]


def heated_block():
    """A steel block, 60 x 40 x 20 mm, held at 293.15 K below and heated by 5 W/cm^2 on top, with a cooled side."""
    m, g = _new("3D", ["ht"])
    _add(m, g, "geom.block", w="60", d="40", h="20")
    _material(m, "Steel", k=50)
    geo = build_geometry(m, display=False)
    ht = m.component.child("physics.ht")
    B.add_feature(m, ht, "ht.temperature", _plane(geo, 2, 0), T0="293.15[K]")
    B.add_feature(m, ht, "ht.heatflux", _plane(geo, 2, 20), type="general", q0="5[W/cm^2]")
    B.add_feature(m, ht, "ht.heatflux", _plane(geo, 0, 60), type="convective", h="2000", Text="293.15[K]")
    m.studies()[0].props["pdae_tol"] = "1e-3"
    return m, [("top corner, far from the cooled side", "K", lambda s: s.point_eval("T", 0, [[0.0, 0.0, 0.02]])[0], None),
               ("heat taken by the cooled side", "W", _heat((_plane(geo, 0, 60), "ht.tfluxx")), None)]


MODELS = {f.__name__: f for f in (heated_plate, hollow_cylinder, two_materials, plate_with_hole, heating_up, cooled_slab,
                                  cantilever_modes, heated_block)}
