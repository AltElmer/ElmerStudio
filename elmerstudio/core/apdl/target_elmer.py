"""ElmerSolver as the target of an APDL model: mesh files and SIF from a Problem, displacements from its result."""
from __future__ import annotations

import glob
import os

import numpy as np

from ..elmer import find_elmer, run_case_blocking, write_case
from ..elmer_mesh import ElmerMesh
from .values import ApdlError


def write(P, folder: str) -> str:
    from .solve import constant, poisson
    em = ElmerMesh()
    em.nodes = P.xyz.copy()
    by = {}
    for c in P.cells:
        by.setdefault((c.group, c.code), []).append(c.nodes)
    for (g, code), conn in sorted(by.items()):
        em.bulk.append((g + 1, code, np.array(conn) + 1))
    axes = P.dim
    out = [f"! {P.title}", 'Header', '  Mesh DB "." "mesh"', "End", "Simulation",
           f"  Coordinate System = {'Axi Symmetric' if P.axisymmetric else f'Cartesian {P.dim}D'}",
           "  Simulation Type = Steady State", "  Steady State Max Iterations = 1", '  Output File = "case.result"',
           "  Max Output Level = 5", "End", ""]
    states = sorted({g.state for g in P.groups})
    for k, st in enumerate(states, 1):
        out += [f"Equation {k}", "  Active Solvers(2) = 1 2"]
        if st in ("stress", "thickness"):
            out.append("  Plane Stress = True")
        out += ["End", ""]
    for i, g in enumerate(P.groups, 1):
        # a thickness multiplies stiffness and mass alike, so a unit-depth model with E*t carries the same forces
        out += [f"Body {i}", f"  Target Bodies(1) = {i}", f"  Equation = {states.index(g.state) + 1}", f"  Material = {i}"]
        out += [f"  Body Force = {i}"] if np.any(P.acel) else []
        out += ["End", "", f"Material {i}", f"  Youngs Modulus = {constant(g.mat, 'EX') * g.thickness!r}",
                f"  Poisson Ratio = {poisson(g.mat)!r}",
                f"  Density = {(constant(g.mat, 'DENS', 0.0) or 0.0) * g.thickness!r}", "End", ""]
        if np.any(P.acel):
            rho = (constant(g.mat, "DENS", 0.0) or 0.0) * g.thickness
            out += [f"Body Force {i}"] + [f"  Stress Bodyforce {k + 1} = {float(-rho * P.acel[k])!r}" for k in range(axes)] + ["End", ""]
    out += ["Solver 1", '  Equation = "Elasticity"', '  Procedure = "StressSolve" "StressSolver"',
            f"  Variable = -dofs {axes} Displacement", "  Linear System Solver = Direct",
            "  Linear System Direct Method = Umfpack", "  Displace Mesh = Logical False"]
    if P.analysis == 2:
        out += ["  Eigen Analysis = True", f"  Eigen System Values = {P.modes}", '  Eigen System Select = "Smallest Magnitude"',
                "  Eigen System Convergence Tolerance = 1.0e-9"]
    out += ["End", "", "Solver 2", '  Equation = "Output"', '  Procedure = "ResultOutputSolve" "ResultOutputSolver"',
            "  Exec Solver = After Simulation", '  Output File Name = "case"', "  Vtu Format = True", "  Binary Output = True",
            "  Single Precision = False", "  Save Geometry Ids = False"]
    out += ["  Eigen Analysis = True"] if P.analysis == 2 else []
    out += ["End", ""]

    bc = 0
    pres: dict = {}
    for ci, face, p in P.pressure:
        pres.setdefault((p, P.groups[P.cells[ci].group].thickness, len(face)), []).append(face)
    for (p, t, n), faces in sorted(pres.items()):
        bc += 1
        code = {2: 202, 3: 203}[n] if P.dim == 2 else {3: 303, 4: 404, 6: 306, 8: 408}[n]
        em.boundary.append((bc, code, np.array(faces) + 1))
        out += [f"Boundary Condition {bc}", f"  Target Boundaries(1) = {bc}", f"  Normal Force = {float(-p * t)!r}", "End", ""]
    # nodes with the same constraints and loads share one condition
    same: dict = {}
    for i in set(P.fixed) | set(P.force):
        d = tuple(sorted(P.fixed.get(i, {}).items()))
        # APDL's force on an axisymmetric node is the total over the circle; Elmer's integrals leave 2*pi out
        f = P.force.get(i, np.zeros(3)) / (2 * np.pi if P.axisymmetric else 1.0)
        same.setdefault((d, tuple(f)), []).append(i + 1)
    for (d, f), nodes in same.items():
        bc += 1
        out += [f"Boundary Condition {bc}", f"  Target Nodes({len(nodes)}) = " + _wrap(sorted(nodes))]
        out += [f"  Displacement {ax + 1} = {float(v)!r}" for ax, v in d]
        out += [f"  Displacement {k + 1} Load = Real {float(f[k])!r}" for k in range(axes) if f[k]]
        out += ["End", ""]
    text = "\n".join(out)
    write_case(folder, em, text)
    return text


def _wrap(n: list[int]) -> str:
    rows = [" ".join(map(str, n[k:k + 20])) for k in range(0, len(n), 20)]
    return " \\\n    ".join(rows)


def run(P, folder: str, run=True) -> dict:
    os.makedirs(folder, exist_ok=True)
    write(P, folder)
    if not run:
        return {}
    inst = find_elmer()
    if inst is None:
        raise ApdlError("ElmerSolver was not found; install Elmer or choose another solver")
    rs = run_case_blocking(folder, inst, timeout=1800)
    files = sorted(glob.glob(os.path.join(folder, "**", "*.vtu"), recursive=True))
    if getattr(rs, "returncode", 0) != 0 or not files:
        raise ApdlError(f"ElmerSolver failed: {(rs.errors or ['no result was written'])[-1]} (case {folder})")
    import pyvista as pv
    if P.analysis == 2 and len(files) < P.modes:
        raise ApdlError(f"Elmer wrote {len(files)} of {P.modes} mode shapes (case {folder})")
    g = pv.read(files[-1])
    if g.n_points != len(P.ids) or not np.allclose(g.points, P.xyz, atol=1e-6 * (np.ptp(P.xyz) or 1.0)):
        raise ApdlError(f"Elmer's result does not have the model's nodes (case {folder})")

    def field(name, g=g):
        v = np.asarray(g.point_data[name], float).reshape(len(P.ids), -1)
        return np.hstack([v, np.zeros((len(v), 3 - v.shape[1]))]) if v.shape[1] < 3 else v[:, :3]
    names = {k.lower(): k for k in g.point_data.keys()}
    if P.analysis != 2:
        return {"u": field(names["displacement"])}
    modes, freqs = [], []
    for k, val in enumerate(rs.eigen[:P.modes], 1):
        modes.append(field(names["displacement"], pv.read(files[k - 1])))    # one file per mode
        freqs.append(float(np.sqrt(max(val, 0.0)) / (2 * np.pi)))
    if len(modes) < P.modes:
        raise ApdlError(f"Elmer found {len(modes)} of {P.modes} modes (case {folder})")
    return {"freqs": freqs, "modes": modes}
