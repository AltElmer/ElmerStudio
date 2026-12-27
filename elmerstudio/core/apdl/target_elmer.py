"""ElmerSolver as the target of an APDL model: mesh files and SIF from a Problem, displacements from its result."""
from __future__ import annotations

import glob
import os

import numpy as np

from ..elmer import find_elmer, run_case_blocking, write_case
from ..elmer_mesh import ElmerMesh
from .values import ApdlError


DRILL = 1e-3                                      # of the shear stiffness: what holds the rotation in the plane of a shell
TINY = 1e-9                                       # of the axial stiffness: what a link has sideways, so that Elmer can solve it


def write(P, folder: str) -> str:
    if P.frame:
        return write_frame(P, folder)
    if P.shell:
        return write_shell(P, folder)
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
        out += _eigen(P)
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
    pull = P.pull if P.pull is not None else np.zeros((len(P.xyz), 3))
    for i in set(P.fixed) | set(P.force) | set(map(int, np.flatnonzero(pull.any(axis=1)))):
        d = tuple(sorted(P.fixed.get(i, {}).items()))
        # APDL's force on an axisymmetric node is the total over the circle; Elmer's integrals leave 2*pi out
        f = (P.force.get(i, np.zeros(3)) + pull[i]) / (2 * np.pi if P.axisymmetric else 1.0)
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


def _asked(P) -> int:
    """Elmer can leave out one of two equal frequencies, which every symmetric model has, when it is asked for few modes.  So it is
    asked for more than the model wants, and the first ones are kept."""
    more = max(2 * P.modes, P.modes + 8)
    return more if P.frame else max(P.modes, min(more, len(P.xyz) * P.dim // 8))


def _eigen(P) -> list[str]:
    n = _asked(P)
    return ["  Eigen Analysis = True", f"  Eigen System Values = {n}", '  Eigen System Select = "Smallest Magnitude"',
            f"  Eigen System Lanczos Vectors = {4 * n + 1}", "  Eigen System Convergence Tolerance = 1.0e-16"]


def write_shell(P, folder: str) -> str:
    em = ElmerMesh()
    em.nodes = P.xyz.copy()
    bodies: dict = {}
    for (_e, g, nodes, _p, _c), p in zip(P.facets, P.facet_pressure):
        bodies.setdefault((g, float(f"{p:.10e}"), len(nodes)), []).append(nodes)
    out = [f"! {P.title}", "Header", '  Mesh DB "." "mesh"', "End", "Simulation", "  Coordinate System = Cartesian 3D",
           "  Simulation Type = Steady State", "  Steady State Max Iterations = 1", '  Output File = "case.result"',
           "  Max Output Level = 5", "End", "", "Equation 1", "  Active Solvers(2) = 1 2", "End", ""]
    heavy = np.any(P.acel)
    for k, (E, nu, h, rho) in enumerate(P.sheets, 1):
        out += [f"Material {k}", f"  Youngs Modulus = Real {E!r}", f"  Poisson Ratio = Real {nu!r}", f"  Shell Thickness = Real {h!r}",
                f"  Density = Real {rho!r}", "End", ""]
    for k, ((g, p, n), cells) in enumerate(bodies.items(), 1):
        em.bulk.append((k, 404 if n == 4 else 303, np.array(cells) + 1))
        out += [f"Body {k}", f"  Target Bodies(1) = {k}", "  Equation = 1", f"  Material = {g + 1}"]
        out += [f"  Body Force = {k}"] if p or heavy else []
        out += ["End", ""]
        if p or heavy:
            out += [f"Body Force {k}"] + ([f"  Normal Pressure = Real {p!r}"] if p else [])
            out += [f"  Body Force {i + 1} = Real {float(-P.sheets[g][3] * a)!r}" for i, a in enumerate(P.acel) if a] + ["End", ""]
    out += ["Solver 1", '  Equation = "Shells"', '  Procedure = "FacetShellSolve" "ShellSolver"', "  Nonlinear System Max Iterations = 1",
            f"  Drilling Stabilization Parameter = Real {DRILL!r}", "  Linear System Solver = Direct",
            "  Linear System Direct Method = Umfpack", "  Calculate Loads = Logical True"]
    if P.analysis == 2:
        out += _eigen(P)
    out += ["End", "", "Solver 2", '  Equation = "Output"', '  Procedure = "ResultOutputSolve" "ResultOutputSolver"',
            "  Exec Solver = After Simulation", '  Output File Name = "case"', "  Vtu Format = True", "  Binary Output = True",
            "  Single Precision = False", "  Save Geometry Ids = False"]
    out += ["  Eigen Analysis = True"] if P.analysis == 2 else []
    out += ["End", ""]
    same: dict = {}
    for i in sorted(set(P.fixed) | (set(P.force) if P.analysis == 0 else set())):
        f = P.force.get(i, np.zeros(6)) if P.analysis == 0 else np.zeros(6)
        same.setdefault((tuple(sorted(P.fixed.get(i, {}).items())), tuple(f)), []).append(i + 1)
    for k, ((d, f), nodes) in enumerate(same.items(), 1):
        out += [f"Boundary Condition {k}", f"  Target Nodes({len(nodes)}) = " + _wrap(nodes)]
        out += [f"  Deflection {ax + 1} = Real {float(v)!r}" for ax, v in d]
        out += [f"  Deflection {ax + 1} Load = Real {float(v)!r}" for ax, v in enumerate(f) if v] + ["End", ""]
    text = "\n".join(out)
    write_case(folder, em, text)
    return text


def _pieces(P):
    """Members as Elmer's beam elements: (from, to, properties), and the nodes added inside.

    Properties are (E, shear stiffness, A, torsion stiffness, I2, I3, density).  Elmer takes one shear modulus for shear and torsion;
    the torsion constant makes up for it (its shear correction factor is a keyword that older versions pass over in silence).

    Elmer's beam has two nodes, linear rotations and one shear stiffness for both directions.  With the right shear stiffness it is
    the exact beam in one plane.  Two planes that need different ones get two chains side by side, one for each: a chain of two
    elements without bending stiffness in a plane folds freely in it, so each carries its own plane only."""
    out, xyz, ground = [], list(P.xyz), []
    parts = 1 if P.analysis == 0 else 8 if len(P.members) <= 300 else 4 if len(P.members) <= 2000 else 2

    def between(a, b, n):
        inside = []
        for k in range(1, n):
            inside.append(len(xyz))
            xyz.append(xyz[a] + (xyz[b] - xyz[a]) * k / n)
        return [a, *inside, b]
    for m in P.members:
        i, j = m.ends
        rho = m.m / m.A
        y = m.axes[1]
        if m.link:
            small = TINY * m.A * m.L ** 2
            out.append((i, j, (m.E, TINY * m.E * m.A, m.A, m.E * small, small, small, rho), y))
            continue
        chain = between(i, j, 1 if m.linear else parts)
        for a, b in zip(chain, chain[1:]):
            ln = m.L / (len(chain) - 1)
            sy = m.shear("y", ln)
            sz = sy if m.flat else m.shear("z", ln)
            if abs(sy - sz) <= 1e-9 * sy:
                out.append((a, b, (m.E, sy, m.A, m.G * m.J, m.Iy, m.Iz, rho), y))
                continue
            half = m.shear("y", ln / 2), m.shear("z", ln / 2)
            _a, mid, _b = between(a, b, 2)
            for p, q in ((a, mid), (mid, b)):
                out.append((p, q, (m.E, half[0], m.A / 2, m.G * m.J / 2, TINY * m.Iy, m.Iz, rho), y))
            _a, mid, _b = between(a, b, 2)
            for p, q in ((a, mid), (mid, b)):
                out.append((p, q, (m.E, half[1], m.A / 2, m.G * m.J / 2, m.Iy, TINY * m.Iz, rho), y))
    held = {k for m in P.members for k in m.ends}
    for k in sorted((set(P.springs) | set(P.masses)) - held):   # Elmer needs an element at the node: one that carries nothing
        stiff = max((v.max() for v in P.springs.values()), default=1.0) * TINY
        out.append((k, len(xyz), (stiff, stiff, 1.0, stiff, 1.0, 1.0, 0.0), np.array([0.0, 1.0, 0.0])))
        ground.append(len(xyz))
        xyz.append(xyz[k] + np.array([1.0, 0.0, 0.0]))
    if P.analysis == 2:
        _ballast(P, out, xyz, ground)
    return out, np.array(xyz), ground


def _ballast(P, out, xyz, ground):
    """Elmer's eigenvalue solver fails when hardly more displacements have mass than there are modes.  Such a small model gets a
    loose, very stiff beam beside it, whose frequencies lie far above and are left out of the result."""
    P.ballast = np.inf
    n = 4 * _asked(P)
    if len(out) > n:
        return
    w = max([(m.E * m.A + m.G * m.J + m.E * (m.Iy + m.Iz)) / (m.L ** 2 * m.m * min(1.0, m.L ** 2, m.A)) for m in P.members if m.m]
            + [k / m for i, v in P.springs.items() for k in v if k for m in P.masses.get(i, ()) if m]
            + [max(m.E * m.A / m.L, 12 * m.E * max(m.Iy, m.Iz) / m.L ** 3) / v for m in P.members for i in m.ends
               for v in P.masses.get(i, ()) if v] + [1.0])
    stiff = max([m.E * m.A / m.L for m in P.members] + [k for v in P.springs.values() for k in v])
    P.ballast = np.sqrt(w * 1e4) / (2 * np.pi)
    first = len(xyz)
    xyz.extend(np.max(P.xyz, axis=0) + np.array([2.0 + k, 0.0, 0.0]) for k in range(n + 1))
    out.extend((first + k, first + k + 1, (stiff, stiff, 1.0, stiff, 1.0, 1.0, stiff * 12 / (w * 1e5 * n ** 4)), np.array([0.0, 1.0, 0.0]))
               for k in range(n))
    ground.append(first)


def write_frame(P, folder: str) -> str:
    from .frame import forces
    pieces, xyz, ground = _pieces(P)
    P.meshed = np.array(sorted({k for p in pieces for k in p[:2]}))
    number = {int(k): i for i, k in enumerate(P.meshed)}
    em = ElmerMesh()
    em.nodes = P.meshed_xyz = xyz[P.meshed]
    bodies: dict = {}                                     # properties -> [(direction, [pairs])]
    for a, b, props, y in pieces:
        x = (xyz[b] - xyz[a]) / np.linalg.norm(xyz[b] - xyz[a])
        y = y - (y @ x) * x
        y = y / np.linalg.norm(y)
        same = bodies.setdefault(tuple(float(f"{v:.12e}") for v in props), [])
        for direction, pairs in same:                     # Elmer wants the direction square to the axis within 2e-14
            if props[4] == props[5] or (abs(direction @ x) < 5e-15 and abs(direction @ y) > 1 - 1e-9):
                pairs.append((number[a], number[b]))
                break
        else:
            same.append((y, [(number[a], number[b])]))
    out = [f"! {P.title}", "Header", '  Mesh DB "." "mesh"', "End", "Simulation", "  Coordinate System = Cartesian 3D",
           "  Simulation Type = Steady State", "  Steady State Max Iterations = 1", '  Output File = "case.result"',
           "  Max Output Level = 5", "End", ""]
    extra = bool(P.masses or P.springs)
    out += ["Equation 1", "  Active Solvers(2) = 1 2", "End", ""]
    k = 0
    for props, same in bodies.items():
        E, shear, A, torsion, I2, I3, rho = props
        G = shear / A
        for y, pairs in same:
            k += 1
            em.bulk.append((k, 202, np.array(pairs) + 1))
            out += [f"Body {k}", f"  Target Bodies(1) = {k}", "  Equation = 1", f"  Material = {k}", "End", "", f"Material {k}",
                    f"  Youngs Modulus = Real {E!r}", f"  Shear Modulus = Real {G!r}", f"  Cross Section Area = Real {A!r}",
                    f"  Torsional Constant = Real {torsion / G!r}", f"  Second Moment of Area 2 = Real {I2!r}", f"  Second Moment of Area 3 = Real {I3!r}",
                    f"  Density = Real {rho!r}",
                    *(["  Principal Direction 2(3) = Real " + " ".join(repr(float(v)) for v in y)] if I2 != I3 else []), "End", ""]
    out += ["Solver 1", '  Equation = "Beams"', '  Procedure = "BeamSolver3D" "TimoshenkoSolver"', "  Nonlinear System Max Iterations = 1",
            "  Linear System Solver = Direct", "  Linear System Direct Method = Umfpack", "  Displace Mesh = Logical False"]
    if extra:
        out += ["  Assembly Solvers(1) = Integer 3"]
    if P.analysis == 2:
        out += _eigen(P)
    out += ["End", "", "Solver 2", '  Equation = "Output"', '  Procedure = "ResultOutputSolve" "ResultOutputSolver"',
            "  Exec Solver = After Simulation", '  Output File Name = "case"', "  Vtu Format = True", "  Binary Output = True",
            "  Single Precision = False", "  Save Geometry Ids = False"]
    out += ["  Eigen Analysis = True"] if P.analysis == 2 else []
    out += ["End", ""]
    if extra:
        out += ["Solver 3", '  Equation = "Springs and masses"', '  Procedure = "SpringAssembly" "SpringAssembler"',
                '  Displacement Variable Name = String "Deflection"', "  Exec Solver = Never", "End", ""]
    f = forces(P) if P.analysis == 0 else np.zeros((len(P.xyz), 6))
    nothing = np.zeros(6)
    same = {}
    for i in number:
        if i >= len(P.xyz):
            if i in ground:
                same.setdefault((tuple((ax, 0.0) for ax in range(6)), *[tuple(nothing)] * 3), []).append(number[i] + 1)
            continue
        d = {ax: 0.0 for ax in P.hold.get(i, ())} | P.fixed.get(i, {})
        key = (tuple(sorted(d.items())), tuple(f[i]), tuple(P.springs.get(i, nothing)), tuple(P.masses.get(i, nothing)))
        if d or any(any(v) for v in key[1:]):
            same.setdefault(key, []).append(number[i] + 1)
    names = [f"U {i}" for i in (1, 2, 3)] + [f"Theta {i}" for i in (1, 2, 3)]
    for k, ((d, load, spring, mass), nodes) in enumerate(same.items(), 1):
        out += [f"Boundary Condition {k}", f"  Target Nodes({len(nodes)}) = " + _wrap(nodes)]
        out += [f"  {names[ax]} = Real {float(v)!r}" for ax, v in d]
        out += [f"  {names[ax]} Load = Real {float(v)!r}" for ax, v in enumerate(load) if v]
        out += [f"  Spring {ax + 1} = Real {float(v)!r}" for ax, v in enumerate(spring) if v]
        out += [f"  Mass {ax + 1} = Real {float(v)!r}" for ax, v in enumerate(mass) if v]
        out += ["End", ""]
    text = "\n".join(out)
    write_case(folder, em, text)
    return text


def _wrap(n: list[int]) -> str:
    rows = [" ".join(map(str, n[k:k + 20])) for k in range(0, len(n), 20)]
    return " \\\n    ".join(rows)


def _run_mixed(P, folder: str, run) -> dict:
    """Mixed models: Elmer with Elmer Studio's module (mixed.py)."""
    from . import mixed
    out = run_module(P, folder, run, max(2 * P.modes, P.modes + 8) if P.analysis == 2 else 0)
    return mixed.read(P, out) if out else {}


def run_module(P, folder: str, run=True, ask=0, kind=0, tail=()) -> str:
    """Runs Elmer with Elmer Studio's module; gives the path of its result, or '' when it is only written."""
    from ..elmer_modules import ModuleMissing, find
    from . import mixed
    if not run:
        mixed.write_case(P, folder, mixed.MODULE, ask, kind, tail)
        return ""
    inst = find_elmer()
    if inst is None:
        raise ApdlError("ElmerSolver was not found; install Elmer or choose another solver")
    try:
        module = find(mixed.MODULE, inst)
    except ModuleMissing as exc:
        raise ApdlError(f"this model needs Elmer Studio's module for Elmer ({P.why}). {exc}") from None
    mixed.write_case(P, folder, module, ask, kind, tail)
    rs = run_case_blocking(folder, inst, timeout=1800)
    out = os.path.join(folder, "solution.bin")
    if getattr(rs, "returncode", 0) != 0 or not os.path.isfile(out) or not os.path.getsize(out):
        raise ApdlError(f"ElmerSolver failed: {(rs.errors or ['no result was written'])[-1]} (case {folder})")
    want = {0: 2 if P.analysis == 2 else 1, 1: 3, 2: 4, 3: 5, 4: 6}[kind]
    with open(out, "rb") as f:
        if int(np.fromfile(f, np.int32, 1)[0]) != want:
            raise ApdlError("the ElementAssembly module that comes with this Elmer is too old for this kind of analysis: install a newer "
                            "Elmer (elmer-portable), or gfortran so that Elmer Studio can compile it")
    return out


def run(P, folder: str, run=True) -> dict:
    if P.mixed:
        return _run_mixed(P, folder, run)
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
    n = len(P.xyz)
    want = P.meshed_xyz if P.frame else P.xyz
    if g.n_points != len(want) or not np.allclose(g.points, want, atol=1e-6 * (np.ptp(P.xyz) or 1.0)):
        raise ApdlError(f"Elmer's result does not have the model's nodes (case {folder})")

    names = {k.lower(): k for k in g.point_data.keys()}

    def shell_field(g, name):
        """Six numbers at a node: one array, or displacements and rotations apart."""
        parts = [name] if name in names else [f"{name} {i}" for i in range(1, 7) if f"{name} {i}" in names]
        if not parts:
            raise ApdlError(f"Elmer's result lacks {name}: it has {', '.join(names)} (case {folder})")
        return np.hstack([np.asarray(g.point_data[names[k]], float).reshape(n, -1) for k in parts])

    def field(g=g):
        if P.frame:
            v = np.zeros((n, 6))
            for i, d in P.fixed.items():                  # a node that only a spring to ground touches is not in Elmer's mesh
                v[i, list(d)] = list(d.values())
            own = P.meshed < n
            v[P.meshed[own]] = np.hstack([np.asarray(g.point_data[names[k]], float).reshape(-1, 3)[own] for k in ("u", "theta")])
            return v
        if P.shell:
            return shell_field(g, "deflection")
        v = np.asarray(g.point_data[names["displacement"]], float).reshape(n, -1)
        return np.hstack([v, np.zeros((n, 3 - v.shape[1]))]) if v.shape[1] < 3 else v[:, :3]
    if P.analysis != 2:
        return {"u": field()} | ({"loads": shell_field(g, "deflection loads")} if P.shell else {})
    modes, freqs = [], []
    for k, val in enumerate(rs.eigen[:P.modes], 1):
        modes.append(field(pv.read(files[k - 1])))    # one file per mode
        freqs.append(float(np.sqrt(max(val, 0.0)) / (2 * np.pi)))
    if len(modes) < P.modes:
        raise ApdlError(f"Elmer found {len(modes)} of {P.modes} modes (case {folder})")
    if P.frame:
        real = [k for k, f in enumerate(freqs) if f < P.ballast]
        freqs, modes = [freqs[k] for k in real], [modes[k] for k in real]
        if not freqs:
            raise ApdlError("the model has no mode of vibration: nothing that can move has mass")
    return {"freqs": freqs, "modes": modes}
