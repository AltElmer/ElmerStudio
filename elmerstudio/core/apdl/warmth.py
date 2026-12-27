"""Temperatures of the elements in a structural analysis (BF, BFE, BFUNIF, LDREAD), and what follows from them."""
from __future__ import annotations

import numpy as np

from .material import Prop, at_temperature, expands, free_strain, varies
from .values import Unsupported

ELASTIC = ("EX", "EY", "EZ", "PRXY", "PRYZ", "PRXZ", "NUXY", "NUYZ", "NUXZ", "GXY", "GYZ", "GXZ", "DENS")


def uniform(s) -> float:
    return s.db.tunif if s.db.tunif is not None else s.db.tref


def strained(s, elems) -> set[int]:
    """The materials of these elements that expand, if there is any temperature or strain to make them."""
    db = s.db
    mats = {m for m in {e.mat for e in elems.values()} if expands(db.mats.get(m, {}))}
    if any("TEMP" in v for v in db.bf.values()) or any("TEMP" in v for v in db.bfe.values()):
        return mats
    T = uniform(s)
    return {m for m in mats if np.any(free_strain(db.mats[m], T, db.tref))}


def _node(s, n):
    from .solve import nodal_value
    v = s.db.bf.get(n, {}).get("TEMP")
    return None if v is None else nodal_value(s, v, n)


def at_nodes(s, i: int, nodes: list[int], code: int = 0) -> np.ndarray:
    """At the nodes of a solid, a link or a beam: BFE before BF before the uniform temperature; midside nodes between the corners."""
    own = s.db.bfe.get(i, {}).get("TEMP")
    if own is not None and not isinstance(own, dict):
        return np.full(len(nodes), float(own))
    if own is not None:
        by = {n: own.get(k + 1, own.get(1, uniform(s))) for k, n in reversed(list(enumerate(s.db.elems[i].nodes)))}
        T = [by.get(n) for n in nodes]
    else:
        T = [_node(s, n) for n in nodes]
    from .solve import EDGES, QUADRATIC
    linear = {q: k for k, q in QUADRATIC.items()}.get(code)
    base = uniform(s)
    if linear:
        edges = EDGES[linear]
        first = len(nodes) - len(edges)
        for k, (a, b) in enumerate(edges):
            if T[first + k] is None and (T[a] is not None or T[b] is not None):
                T[first + k] = ((base if T[a] is None else T[a]) + (base if T[b] is None else T[b])) / 2
    return np.array([base if t is None else t for t in T], float)


def in_shell(s, i: int, nodes: list[int], code: int) -> np.ndarray:
    """At the nodes of a shell, at the bottom and at the top (n, 2)."""
    own = s.db.bfe.get(i, {}).get("TEMP")
    if not isinstance(own, dict):
        return np.repeat(at_nodes(s, i, nodes, code)[:, None], 2, axis=1)
    names, base = s.db.elems[i].nodes, own.get(1, uniform(s))
    corners = 2 if code in (202, 203) else 4
    if set(own) <= {1, 2} and corners == 4:
        bottom, top = {n: base for n in names[:4]}, {n: own.get(2, base) for n in names[:4]}
    else:
        bottom = {n: own.get(k + 1, base) for k, n in reversed(list(enumerate(names[:corners])))}
        high = [own.get(corners + k + 1) for k in range(corners)]
        first = next((h for h in high if h is not None), None)
        top = {n: bottom[n] if first is None else first if high[k] is None else high[k] for k, n in reversed(list(enumerate(names[:corners])))}
    out = np.full((len(nodes), 2), np.nan)
    for k, n in enumerate(nodes):
        if n in bottom:
            out[k] = bottom[n], top[n]
    edges = {203: ((0, 1),), 306: ((0, 1), (1, 2), (2, 0)), 408: ((0, 1), (1, 2), (2, 3), (3, 0))}.get(code, ())
    for k, (a, b) in enumerate(edges):
        out[len(nodes) - len(edges) + k] = (out[a] + out[b]) / 2
    return out


def on_beam(s, i: int, t, nodes) -> float:
    own = s.db.bfe.get(i, {}).get("TEMP")
    if isinstance(own, dict) and len(set(own.values())) > 1:
        raise Unsupported(f"{t.name}: temperatures that vary over the element (BFE) are not translated yet")
    if isinstance(own, dict):
        own = next(iter(own.values()))
    return float(own) if own is not None else float(at_nodes(s, i, list(nodes)).mean())


def material(s, i: int, e) -> dict:
    """The material of an element at its mean temperature."""
    mat = s.db.mats.get(e.mat, {})
    if not any(isinstance(v, tuple) for v in mat.values()):
        return mat
    if not varies(mat, *ELASTIC):
        return {k: at_temperature({k: v}, 0.0)[k] if k in ELASTIC else v for k, v in mat.items()}
    from .topology import element_shape
    code, nodes = element_shape(s, i)
    T = float(at_nodes(s, i, [n for n in nodes if n]).mean())
    return {k: float(Prop(v)(T)) if k in ELASTIC else v for k, v in mat.items()} | {"_T": T}
