"""The element library: what an APDL element name means for the shape, the physics and the degrees of freedom.

Shapes are named by their Elmer codes (404 = 4-node quadrilateral), whose node order the solver-neutral code uses.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

DOF_LABELS = ("UX", "UY", "UZ", "ROTX", "ROTY", "ROTZ", "TEMP", "PRES", "VOLT", "MAG", "VX", "VY", "VZ", "ENKE", "ENDS",
              "AX", "AY", "AZ", "CURR", "EMF", "CONC", "WARP")
FORCE_OF = {"UX": "FX", "UY": "FY", "UZ": "FZ", "ROTX": "MX", "ROTY": "MY", "ROTZ": "MZ", "TEMP": "HEAT", "PRES": "FLOW",
            "VOLT": "AMPS", "MAG": "FLUX", "AX": "CSGX", "AY": "CSGY", "AZ": "CSGZ", "CONC": "RATE"}
DOF_OF = {f: d for d, f in FORCE_OF.items()} | {"CHRG": "VOLT"}


@dataclass(frozen=True)
class Spec:
    family: str            # solid | link | beam | shell | axishell | spring | mass | thermal | electric | flow | ...
    dim: int               # dimension of the model space
    order: int = 1         # 1 linear, 2 with midside nodes
    shape: str = ""        # quad | tri | hex | tet | line | point
    extra: bool = False    # extra displacement shapes by default (bends like a quadratic element)


def _spec(names, *args, **kw):
    return {n: Spec(*args, **kw) for n in names.split()}


ELEMENTS: dict[str, Spec] = {
    **_spec("PLANE42", "solid", 2, 1, "quad", extra=True), **_spec("PLANE182", "solid", 2, 1, "quad"),
    **_spec("PLANE82 PLANE183", "solid", 2, 2, "quad"), **_spec("PLANE2", "solid", 2, 2, "tri"),
    **_spec("SOLID45 SOLID73", "solid", 3, 1, "hex", extra=True), **_spec("SOLID185", "solid", 3, 1, "hex"),
    **_spec("SOLID95 SOLID186", "solid", 3, 2, "hex"), **_spec("SOLID92 SOLID187", "solid", 3, 2, "tet"),
    **_spec("SOLID285 SOLID72", "solid", 3, 1, "tet"),
    **_spec("PLANE55", "thermal", 2, 1, "quad"), **_spec("PLANE77", "thermal", 2, 2, "quad"),
    **_spec("PLANE35", "thermal", 2, 2, "tri"), **_spec("SOLID70 SOLID278", "thermal", 3, 1, "hex"),
    **_spec("SOLID90 SOLID279", "thermal", 3, 2, "hex"), **_spec("SOLID87 SOLID291", "thermal", 3, 2, "tet"),
    **_spec("SHELL57", "thermal_shell", 3, 1, "quad"),
    **_spec("LINK32", "thermal_link", 2, 1, "line"), **_spec("LINK33", "thermal_link", 3, 1, "line"),
    **_spec("LINK34", "convection_link", 3, 1, "line"), **_spec("MASS71", "thermal_mass", 3, 1, "point"),
    **_spec("LINK1", "link", 2, 1, "line"), **_spec("LINK8 LINK180", "link", 3, 1, "line"),
    **_spec("BEAM3", "beam", 2, 1, "line"), **_spec("BEAM4 BEAM188 PIPE16 PIPE288", "beam", 3, 1, "line"),
    **_spec("BEAM189 PIPE289", "beam", 3, 2, "line"),
    **_spec("SHELL63 SHELL181 SHELL43", "shell", 3, 1, "quad"), **_spec("SHELL93 SHELL281", "shell", 3, 2, "quad"),
    **_spec("SHELL208 SHELL51", "axishell", 2, 1, "line"), **_spec("SHELL209", "axishell", 2, 2, "line"),
    **_spec("COMBIN14", "spring", 3, 1, "line"), **_spec("MASS21", "mass", 3, 1, "point"),
    **_spec("PLANE121 PLANE230", "electric", 2, 2, "quad"), **_spec("SOLID122 SOLID231", "electric", 3, 2, "hex"),
    **_spec("SOLID123 SOLID232", "electric", 3, 2, "tet"),
    **_spec("FLUID141", "flow", 2, 1, "quad"), **_spec("FLUID142", "flow", 3, 1, "hex"),
    **_spec("MESH200", "mesh_only", 3, 1, "quad"), **_spec("MATRIX50", "super", 3, 1, "nodes"),
}


@dataclass
class ElementType:
    name: str
    keyopt: dict = field(default_factory=dict)

    @property
    def number(self) -> int:
        return int(re.sub(r"\D", "", self.name) or 0)

    @property
    def spec(self) -> Spec | None:
        if self.name == "MESH200":                      # KEYOPT(1) picks the shape
            k = self.k(1)
            shape = "line" if k < 4 else "tri" if k < 6 else "quad" if k < 8 else "tet" if k < 10 else "hex"
            return Spec("mesh_only", 2 if k < 2 else 3, 1 + k % 2, shape)
        return ELEMENTS.get(self.name)

    def k(self, i: int) -> int:
        return int(self.keyopt.get(i, 0))

    @property
    def state(self) -> str:
        """2D behaviour: stress, axisymmetric, strain, or stress with a thickness."""
        if self.name in ("PLANE42", "PLANE82", "PLANE2", "PLANE182", "PLANE183"):
            v = {0: "stress", 1: "axisymmetric", 2: "strain", 3: "thickness"}.get(self.k(3))
            if v is None:
                return f"KEYOPT(3)={self.k(3)}"
            return v
        if self.name in ("PLANE55", "PLANE77", "PLANE35", "PLANE121", "PLANE230"):
            return "axisymmetric" if self.k(3) == 1 else "thickness" if self.k(3) == 3 else "plane"
        return "axisymmetric" if self.spec and self.spec.family == "axishell" else ""

    def dofs(self) -> tuple[str, ...]:
        sp = self.spec
        if sp is None:
            return ()
        u = ("UX", "UY", "UZ")[:sp.dim]
        if sp.family in ("solid", "link"):
            return u
        if sp.family in ("beam", "shell"):
            return u + (("ROTZ",) if sp.dim == 2 else ("ROTX", "ROTY", "ROTZ"))
        if sp.family == "axishell":
            return ("UX", "UY", "ROTZ")
        if sp.family == "spring":
            if self.k(2):
                return (("UX", "UY", "UZ", "ROTX", "ROTY", "ROTZ", "PRES", "TEMP")[self.k(2) - 1],)
            return {0: ("UX", "UY", "UZ"), 1: ("ROTX", "ROTY", "ROTZ"), 2: ("UX", "UY")}[self.k(3)]
        if sp.family == "mass":
            return {0: ("UX", "UY", "UZ", "ROTX", "ROTY", "ROTZ"), 2: ("UX", "UY", "UZ"), 3: ("UX", "UY", "ROTZ"),
                    4: ("UX", "UY")}[self.k(3)]
        if sp.family.startswith(("thermal", "convection")):
            return ("TEMP",)
        if sp.family == "electric":
            return ("VOLT",)
        if sp.family == "flow":
            return ("VX", "VY", "VZ")[:sp.dim] + ("PRES", "TEMP", "ENKE", "ENDS")
        return ()


def element_name(text: str) -> str | None:
    """PLANE42, plane42 or 42."""
    t = text.strip().upper()
    if t in ELEMENTS:
        return t
    m = re.search(r"(\d+)$", t)
    if m:
        for n in ELEMENTS:
            if re.sub(r"\D", "", n) == str(int(m.group(1))):
                return n
    return None


def own_nodes(spec: Spec | None, nodes: list[int]) -> list[int]:
    """The nodes an element connects, without the orientation node of a beam."""
    if spec is not None and spec.shape == "line":
        nodes = nodes[:1 + spec.order]
    return [n for n in nodes if n]


def _distinct(nodes):
    return list(dict.fromkeys(n for n in nodes if n))


def shape_of(spec: Spec, nodes: list[int]) -> tuple[int, list[int]]:
    """(Elmer code, nodes in Elmer's order) of an element, with the collapsed forms APDL allows: a quadrilateral with
    K = L is a triangle; a brick with repeated nodes is a wedge, a pyramid or a tetrahedron."""
    n = list(nodes)
    if spec.shape in ("point", "nodes"):
        return 101, n[:1] if spec.shape == "point" else n
    if spec.shape == "line":
        return (203, n[:3]) if spec.order == 2 and len(n) > 2 and n[2] else (202, n[:2])
    if spec.shape == "tri":
        return (306, n[:6]) if spec.order == 2 else (303, n[:3])
    if spec.shape == "tet":
        return (510, n[:10]) if spec.order == 2 else (504, _distinct(n)[:4])
    if spec.shape == "quad":
        n += [0] * (8 - len(n))
        i, j, k, lo = n[:4]
        tri = lo in (0, k)
        if spec.order == 2 and any(n[4:]):
            mid = n[4:8]
            return (306, [i, j, k, mid[0], mid[1], mid[3] or mid[2]]) if tri else (408, n[:8])
        return (303, [i, j, k]) if tri else (404, [i, j, k, lo])
    # bricks: I J K L M N O P, then Q R S T (bottom), U V W X (top), Y Z A B (vertical)
    n += [0] * (20 - len(n))
    c, q = n[:8], n[8:20] if spec.order == 2 and any(n[8:20]) else None
    i, j, k, lo, m, nn, o, p = c
    if k == lo and m == nn == o == p:
        if q is None:
            return 504, [i, j, k, m]
        return 510, [i, j, k, m, q[0], q[1], q[3], q[8], q[9], q[10]]
    if m == nn == o == p:
        if q is None:
            return 605, [i, j, k, lo, m]
        return 613, [i, j, k, lo, m, q[0], q[1], q[2], q[3], q[8], q[9], q[10], q[11]]
    if k == lo and o == p:
        if q is None:
            return 706, [i, j, k, m, nn, o]
        return 715, [i, j, k, m, nn, o, q[0], q[1], q[3], q[4], q[5], q[7], q[8], q[9], q[10]]
    if len(set(c)) != 8:
        raise ValueError("a brick with this pattern of repeated nodes is not a wedge, a pyramid or a tetrahedron")
    return (808, c) if q is None else (820, c + q[0:4] + q[8:12] + q[4:8])


# corner nodes of each face (3D) or side (2D), in APDL's face order for SFE; positions in the Elmer node list
FACES = {
    303: ((0, 1), (1, 2), (2, 0)), 306: ((0, 1, 3), (1, 2, 4), (2, 0, 5)),
    404: ((0, 1), (1, 2), (2, 3), (3, 0)), 408: ((0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7)),
    504: ((1, 0, 2), (0, 1, 3), (1, 2, 3), (2, 0, 3)),
    510: ((1, 0, 2, 4, 6, 5), (0, 1, 3, 4, 8, 7), (1, 2, 3, 5, 9, 8), (2, 0, 3, 6, 7, 9)),
    605: ((1, 0, 3, 2), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)),
    706: ((1, 0, 2), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5), (3, 4, 5)),
    808: ((1, 0, 3, 2), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)),
    820: ((1, 0, 3, 2, 8, 11, 10, 9), (0, 1, 5, 4, 8, 13, 16, 12), (1, 2, 6, 5, 9, 14, 17, 13),
          (2, 3, 7, 6, 10, 15, 18, 14), (3, 0, 4, 7, 11, 12, 19, 15), (4, 5, 6, 7, 16, 17, 18, 19)),
    613: ((1, 0, 3, 2, 5, 8, 7, 6), (0, 1, 4, 5, 10, 9), (1, 2, 4, 6, 11, 10), (2, 3, 4, 7, 12, 11), (3, 0, 4, 8, 9, 12)),
    715: ((1, 0, 2, 6, 8, 7), (0, 1, 4, 3, 6, 13, 9, 12), (1, 2, 5, 4, 7, 14, 10, 13), (2, 0, 3, 5, 8, 12, 11, 14),
          (3, 4, 5, 9, 10, 11)),
}
