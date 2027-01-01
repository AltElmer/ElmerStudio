"""Solutions, result variables (COMSOL-style names), expression evaluation and derived values.

A solved study lives in a folder:  meta.json, mesh.npz (topology with domain/boundary
numbers) and results/*.vtu written by ElmerSolver. Field values from the VTU files are
mapped onto our own topology, so plots and integrals can address domains/boundaries
by the same numbers the geometry uses.
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
from dataclasses import dataclass

import numpy as np

from . import units

# --------------------------------------------------------------------------- variable catalog
# alias, Elmer array, component, label, SI unit, kind
CATALOG = [
    ("T", "temperature", None, "Temperature", "K", "scalar"),
    ("ht.tflux", "temperature flux", "vec", "Conductive heat flux", "W/m^2", "vector"),
    ("ht.tfluxMag", "temperature flux", "mag", "Conductive heat flux magnitude", "W/m^2", "scalar"),
    ("ht.tfluxx", "temperature flux", 0, "Conductive heat flux, x component", "W/m^2", "scalar"),
    ("ht.tfluxy", "temperature flux", 1, "Conductive heat flux, y component", "W/m^2", "scalar"),
    ("ht.tfluxz", "temperature flux", 2, "Conductive heat flux, z component", "W/m^2", "scalar"),
    # at fixed-temperature boundaries, from the reaction loads: exact in total, where the gradient of the drawn
    # temperature misses most of the flux through a boundary layer that the mesh does not resolve
    ("ht.ntflux", "temperature loads", "-bflux", "Normal total heat flux (outward)", "W/m^2", "scalar"),
    ("solid.u_vec", "displacement", "vec", "Displacement field", "m", "vector"),
    ("solid.disp", "displacement", "mag", "Displacement magnitude", "m", "scalar"),
    ("u", "displacement", 0, "Displacement field, x component", "m", "scalar"),
    ("v", "displacement", 1, "Displacement field, y component", "m", "scalar"),
    ("w", "displacement", 2, "Displacement field, z component", "m", "scalar"),
    # frequency response (Elmer's harmonic analysis): the real part above, the imaginary part as "displacement im"
    ("solid.u_im_vec", "displacement im", "vec", "Displacement field (imaginary part)", "m", "vector"),
    ("solid.uim", "displacement im", 0, "Displacement field, x component (imaginary part)", "m", "scalar"),
    ("solid.vim", "displacement im", 1, "Displacement field, y component (imaginary part)", "m", "scalar"),
    ("solid.wim", "displacement im", 2, "Displacement field, z component (imaginary part)", "m", "scalar"),
    ("solid.dispAmp", "displacement", "cmag", "Displacement amplitude", "m", "scalar"),
    ("solid.mises", "vonmises", None, "von Mises stress", "Pa", "scalar"),
    # Plate (Smitc): the deflection and the two rotations of the normal are the components of "deflection"
    ("plate.w", "deflection", 0, "Deflection", "m", "scalar"),
    ("plate.thx", "deflection", 1, "Rotation of the normal, x", "rad", "scalar"),
    ("plate.thy", "deflection", 2, "Rotation of the normal, y", "rad", "scalar"),
    ("solid.sx", "stress", 0, "Stress tensor, xx component", "Pa", "scalar"),
    ("solid.sy", "stress", 1, "Stress tensor, yy component", "Pa", "scalar"),
    ("solid.sz", "stress", 2, "Stress tensor, zz component", "Pa", "scalar"),
    ("solid.sxy", "stress", 3, "Stress tensor, xy component", "Pa", "scalar"),
    ("solid.syz", "stress", 4, "Stress tensor, yz component", "Pa", "scalar"),
    ("solid.sxz", "stress", 5, "Stress tensor, xz component", "Pa", "scalar"),
    ("V", "potential", None, "Electric potential", "V", "scalar"),
    ("es.E", "electric field", "vec", "Electric field", "V/m", "vector"),
    ("es.normE", "electric field", "mag", "Electric field norm", "V/m", "scalar"),
    ("es.Ex", "electric field", 0, "Electric field, x component", "V/m", "scalar"),
    ("es.Ey", "electric field", 1, "Electric field, y component", "V/m", "scalar"),
    ("es.Ez", "electric field", 2, "Electric field, z component", "V/m", "scalar"),
    ("es.normD", "electric flux", "mag", "Electric displacement field norm", "C/m^2", "scalar"),
    ("es.We", "electric energy density", None, "Electric energy density", "J/m^3", "scalar"),
    ("ec.J", "volume current", "vec", "Current density", "A/m^2", "vector"),
    ("ec.normJ", "volume current", "mag", "Current density norm", "A/m^2", "scalar"),
    ("ec.Qrh", "joule heating", None, "Volumetric loss density, electric", "W/m^3", "scalar"),
    ("Az", "az", None, "Magnetic vector potential, z component", "Wb/m", "scalar"),
    ("mf.B", "magnetic flux density", "vec", "Magnetic flux density", "T", "vector"),
    ("mf.normB", "magnetic flux density", "mag", "Magnetic flux density norm", "T", "scalar"),
    ("mf.normH", "magnetic field strength", "mag", "Magnetic field norm", "A/m", "scalar"),
    ("mf.H", "magnetic field strength", "vec", "Magnetic field", "A/m", "vector"),
    ("mf.Bx", "magnetic flux density", 0, "Magnetic flux density, x component", "T", "scalar"),
    ("mf.By", "magnetic flux density", 1, "Magnetic flux density, y component", "T", "scalar"),
    ("mf.Hx", "magnetic field strength", 0, "Magnetic field, x component", "A/m", "scalar"),
    ("mf.Hy", "magnetic field strength", 1, "Magnetic field, y component", "A/m", "scalar"),
    # 0.5 B.H, from the two fields Elmer writes
    ("mf.Wm", "magnetic field strength", "wm", "Magnetic energy density, 0.5 B.H of each body's own fields (an interface node takes the larger side); the energy per volume in a linear material only: Elmer's own energy is the integral of H.dB", "J/m^3", "scalar"),
    # Global scalar from SaveScalars (res: magnetic field energy); src is dummy (not in VTK arrays)
    ("mf.W_mag", "", None, "Magnetic field energy (global scalar from Elmer, J/m in a planar 2D model): the integral of H.dB, which is the integral of 0.5 B.H in a linear material", "J", "scalar"),
    ("mf.ICoil_1", "", None,
     "Coil 1 current (global scalar from circuit solve; mf.ICoil_2, ... for further coils)", "A", "scalar"),
    ("mf.VCoil_1", "", None,
     "Coil 1 voltage (global scalar from circuit solve; 1 m depth in 2D planar, full turn in 2D axi)", "V", "scalar"),
    ("mf.RCoil_1", "", None,
     "Coil 1 resistance (global scalar from circuit solve; 1 m depth in 2D planar, full turn in 2D axi)",
     "ohm", "scalar"),
    ("mf.ZCoil_1", "", None,
     "Coil 1 impedance (Stationary and Frequency Domain; 1 m depth in 2D planar, full turn in 2D axi)",
     "ohm", "scalar"),
    ("mf.LCoil_1", "", None,
     "Coil 1 inductance (Frequency Domain, Im(Z)/(2*pi*f); 1 m depth in 2D planar, full turn in 2D axi)",
     "H", "scalar"),
    ("mf.Az", "az", None, "Magnetic vector potential, z component", "Wb/m", "scalar"),
    ("mf.J", "current density", "vec", "Current density", "A/m^2", "vector"),
    ("mf.normJ", "current density", "mag", "Current density norm", "A/m^2", "scalar"),
    ("mf.Q_loss", "joule heating", None, "Joule (eddy-current) loss density", "W/m^3", "scalar"),
    ("spf.u_vec", "velocity", "vec", "Velocity field", "m/s", "vector"),
    ("spf.U", "velocity", "mag", "Velocity magnitude", "m/s", "scalar"),
    ("spf.u", "velocity", 0, "Velocity field, x component", "m/s", "scalar"),
    ("spf.v", "velocity", 1, "Velocity field, y component", "m/s", "scalar"),
    ("spf.w", "velocity", 2, "Velocity field, z component", "m/s", "scalar"),
    ("spf.k", "kinetic energy", None, "Turbulent kinetic energy", "m^2/s^2", "scalar"),
    ("spf.ep", "kinetic dissipation", None, "Turbulent dissipation rate", "m^2/s^3", "scalar"),
    ("spf.om", "specific dissipation", None, "Specific dissipation rate", "1/s", "scalar"),
    ("spf.muT", "turbulent dynamic viscosity", None, "Turbulent dynamic viscosity", "Pa*s", "scalar"),
    ("spf.nuT", "turbulent viscosity", None, "Turbulent kinematic viscosity", "m^2/s", "scalar"),
    ("spf.yPlus", "wall yplus", None, "Wall dimensionless distance y+", "1", "scalar"),
    ("spf.u_tau", "friction velocity", None, "Friction velocity", "m/s", "scalar"),
    ("p", "pressure", None, "Pressure", "Pa", "scalar"),
    ("acpr.p_t", "pressure wave", 0, "Total acoustic pressure (real part)", "Pa", "scalar"),
    ("acpr.p_im", "pressure wave", 1, "Total acoustic pressure (imaginary part)", "Pa", "scalar"),
    ("acpr.absp", "pressure wave", "mag", "Absolute pressure amplitude", "Pa", "scalar"),
    ("acpr.Lp", "pressure wave", "spl", "Sound pressure level", "dB", "scalar"),
    ("c", "concentration", None, "Concentration", "mol/m^3", "scalar"),
    ("cd.phil", "phil", None, "Electrolyte potential", "V", "scalar"),
    ("cd.phis", "phis", None, "Electrode potential (solid phase)", "V", "scalar"),
    ("cd.Is", "phis flux", "vec", "Electrode current density vector", "A/m^2", "vector"),
    ("cd.IsMag", "phis flux", "mag", "Electrode current density magnitude", "A/m^2", "scalar"),
    ("cd.Isx", "phis flux", 0, "Electrode current density, x component", "A/m^2", "scalar"),
    ("cd.Isy", "phis flux", 1, "Electrode current density, y component", "A/m^2", "scalar"),
    ("cd.Isz", "phis flux", 2, "Electrode current density, z component", "A/m^2", "scalar"),
    ("cd.Il", "phil flux", "vec", "Electrolyte current density vector", "A/m^2", "vector"),
    ("cd.IlMag", "phil flux", "mag", "Electrolyte current density magnitude", "A/m^2", "scalar"),
    ("cd.Ilx", "phil flux", 0, "Electrolyte current density, x component", "A/m^2", "scalar"),
    ("cd.Ily", "phil flux", 1, "Electrolyte current density, y component", "A/m^2", "scalar"),
    ("cd.Ilz", "phil flux", 2, "Electrolyte current density, z component", "A/m^2", "scalar"),
    ("cd.iloc", "phil loads", "bflux", "Local current density into the electrolyte (from the reaction)", "A/m^2", "scalar"),
    ("cd.nIl", "phil loads", "-bflux", "Normal electrolyte current density (outward)", "A/m^2", "scalar"),
    ("cd.Qjh", "phil flux", "qjh", "Electrolyte Joule heating", "W/m^3", "scalar"),
    ("tds.tflux", "concentration flux", "vec", "Diffusive flux", "mol/(m^2*s)", "vector"),
    ("tds.tfluxMag", "concentration flux", "mag", "Diffusive flux magnitude", "mol/(m^2*s)", "scalar"),
    # at fixed-concentration boundaries, from the reaction loads
    ("tds.ntflux", "concentration loads", "-bflux", "Normal total flux (outward)", "mol/(m^2*s)", "scalar"),
    ("cd.disp", "mesh displacement", "vec", "Mesh displacement (deforming electrodes)", "m", "vector"),
    ("cd.dispMag", "mesh displacement", "mag", "Mesh displacement magnitude", "m", "scalar"),
    ("cd.dx", "mesh displacement", 0, "Mesh displacement, x component", "m", "scalar"),
    ("cd.dy", "mesh displacement", 1, "Mesh displacement, y component", "m", "scalar"),
    ("cd.dz", "mesh displacement", 2, "Mesh displacement, z component", "m", "scalar"),
]
# result quantities reconstructed from nodal reaction loads (integrated with the lumped weights)
_BFLUX = re.compile(r"\b(?:" + "|".join(re.escape(a).replace(r"\.", r"[._]") for a, _s, c, *_r in CATALOG
                                       if c in ("bflux", "-bflux")) + r")\b")
# Elmer's global results, one number per saved frame, which SaveScalars writes to a file as "res: <name>":
# (name in expressions, names in that file (the first one found), label, unit in a planar 2D model, unit in an
# axisymmetric one, True when Elmer integrates an axisymmetric model per radian and the full turn is meant)
SCALARS = [
    ("mf.W_mag", ("res: magnetic field energy", "res: electromagnetic field energy"), "Total magnetic energy",
     "J/m", "J", True),
]
# short aliases accepted in expressions (and used by default plots)
SHORT = {"mises": "solid.mises", "disp": "solid.disp", "normE": "es.normE", "normJ": "ec.normJ",
         "normB": "mf.normB", "U": "spf.U", "p_re": "acpr.p_t", "Lp": "acpr.Lp", "abs_p": "acpr.absp",
         "Qrh": "ec.Qrh", "tflux": "ht.tfluxMag", "phil": "cd.phil", "phis": "cd.phis",
         "mf_wm": "mf.Wm", "magnetic_field_energy": "mf.W_mag", "mf_w_mag": "mf.W_mag"}
UNIT_FAMILIES = [
    ["K", "degC", "degF"], ["Pa", "kPa", "MPa", "GPa", "bar", "psi"], ["m", "cm", "mm", "um", "nm"],
    ["V", "mV", "kV"], ["V/m", "kV/m", "V/mm", "kV/mm"], ["m/s", "mm/s", "cm/s", "um/s", "um/min", "mm/min", "km/h"],
    ["W/m^2", "kW/m^2", "W/cm^2", "mW/m^2"], ["A/m^2", "A/cm^2", "mA/cm^2", "A/dm^2", "A/mm^2", "kA/m^2", "MA/m^2"],
    ["A", "mA", "uA", "kA"], ["S/m", "S/cm", "mS/cm"], ["ohm*m^2", "ohm*cm^2"], ["T", "mT", "uT", "G"],
    ["W/m^3", "kW/m^3", "MW/m^3", "W/cm^3", "W/mm^3"], ["mol/m^3", "mmol/m^3", "mol/L", "mmol/L"],
    ["J/m^3", "kJ/m^3", "mJ/m^3"], ["C/m^2", "uC/m^2", "nC/m^2"], ["A/m", "kA/m"], ["Wb/m", "mWb/m"],
    ["ohm", "mohm", "kohm", "Mohm"], ["H", "mH", "uH", "nH"], ["F", "mF", "uF", "nF", "pF"],
    ["Pa*s", "mPa*s"], ["m^2/s", "cm^2/s", "mm^2/s"], ["1/s", "1/min"],
]


# NASTRAN-95 backend: nodal stress components under its own names; Elmer's "stress" array has the columns
# xx yy zz xy yz xz, which the solid.sx ... solid.sxz catalog entries read
NASTRAN_STRESS = ("sx", "sy", "sz", "sxy", "syz", "sxz")


def stress_tensor(raw: dict, n: int):
    """The (n, 6) Elmer "stress" array from the NASTRAN names sx, sy, sxy and, where present, szz (2D plane strain)
    or sz, syz, sxz (3D); components the solution does not have are zero.  None when there are no stresses."""
    if "sx" not in raw:
        return None
    cols = []
    for k in NASTRAN_STRESS:
        a = raw.get("szz") if k == "sz" and "sz" not in raw else raw.get(k)
        cols.append(np.zeros(n) if a is None else np.asarray(a, float))
    return np.column_stack(cols)


def compatible_units(unit: str) -> list[str]:
    for fam in UNIT_FAMILIES:
        if unit in fam:
            return fam
    return [unit] if unit else ["1"]


# --------------------------------------------------------------------------- color tables
COLOR_TABLES = {
    "Rainbow": [(0, 0, 1), (0, 1, 1), (0, 1, 0), (1, 1, 0), (1, 0, 0)],
    "RainbowLight": [(0.20, 0.28, 0.72), (0.27, 0.56, 0.90), (0.42, 0.80, 0.86), (0.66, 0.90, 0.52),
                     (0.98, 0.88, 0.38), (0.96, 0.56, 0.25), (0.80, 0.18, 0.15)],
    "Thermal": [(0, 0, 0), (0.6, 0.0, 0.0), (1, 0.3, 0), (1, 0.8, 0.0), (1, 1, 1)],
    "ThermalLight": [(0.38, 0.02, 0.02), (0.72, 0.10, 0.04), (0.93, 0.40, 0.10), (0.99, 0.72, 0.30),
                     (1.0, 0.95, 0.75)],
    "Wave": [(0.0, 0.0, 0.55), (0.25, 0.45, 1.0), (1, 1, 1), (1.0, 0.35, 0.25), (0.55, 0.0, 0.0)],
    "WaveLight": [(0.25, 0.35, 0.75), (0.55, 0.7, 1.0), (1, 1, 1), (1.0, 0.65, 0.55), (0.75, 0.25, 0.2)],
    "Cyclic": [(1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), (1, 0, 1), (1, 0, 0)],
    "GrayScale": [(0.05, 0.05, 0.05), (0.97, 0.97, 0.97)],
    "Traffic": [(0.1, 0.65, 0.2), (1.0, 0.9, 0.1), (0.85, 0.1, 0.1)],
    "Jupiter": [(0.36, 0.20, 0.10), (0.75, 0.50, 0.30), (0.98, 0.92, 0.78), (0.70, 0.45, 0.30), (0.40, 0.25, 0.15)],
    "Prism": [(1, 0, 0), (1, 0.5, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (0.5, 0, 1)],
}


def colormap(name: str, reverse=False):
    import matplotlib
    from matplotlib.colors import LinearSegmentedColormap
    if name in COLOR_TABLES:
        cm = LinearSegmentedColormap.from_list(name, COLOR_TABLES[name], N=256)
    else:
        try:
            cm = matplotlib.colormaps[name.lower()]
        except KeyError:
            cm = LinearSegmentedColormap.from_list("RainbowLight", COLOR_TABLES["RainbowLight"], N=256)
    return cm.reversed() if reverse else cm


# --------------------------------------------------------------------------- VTK cell types
VTK_OF_GMSH = {1: 3, 8: 21, 2: 5, 9: 22, 3: 9, 16: 23, 10: 28, 4: 10, 11: 24, 7: 14, 6: 13, 5: 12, 17: 25}
PERM_GMSH_TO_VTK = {11: [0, 1, 2, 3, 4, 5, 6, 7, 9, 8],
                    17: [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 9, 16, 18, 19, 17, 10, 12, 14, 15]}


def topology_to_npz(mesh_result, path):
    arrays = {"nodes": mesh_result.nodes, "sdim": mesh_result.sdim, "scale": mesh_result.scale,
              "unit": mesh_result.unit, "order": mesh_result.order}
    for kind, src in (("bulk", mesh_result.bulk), ("bnd", mesh_result.bnd)):
        for num, blocks in src.items():
            for i, (gt, conn) in enumerate(blocks):
                arrays[f"{kind}_{num}_{gt}_{i}"] = conn
    for num, q in mesh_result.quality.items():
        arrays[f"qual_{num}"] = q
    for num, node in getattr(mesh_result, "point_nodes", {}).items():
        arrays[f"ptnode_{num}"] = np.array(node)
    np.savez_compressed(path, **arrays)


class Topology:
    """Bulk and boundary connectivity with domain/boundary numbers (pure numpy)."""

    def __init__(self, path=None, mesh_result=None):
        self.bulk: dict = {}
        self.bnd: dict = {}
        self.quality: dict = {}
        self.point_nodes: dict = {}
        if mesh_result is not None:
            self.nodes = mesh_result.nodes
            self.sdim, self.scale, self.unit, self.order = mesh_result.sdim, mesh_result.scale, mesh_result.unit, mesh_result.order
            self.bulk, self.bnd, self.quality = mesh_result.bulk, mesh_result.bnd, mesh_result.quality
            self.point_nodes = dict(getattr(mesh_result, "point_nodes", {}))
            return
        z = np.load(path, allow_pickle=False)
        self.nodes = z["nodes"]
        self.sdim = int(z["sdim"])
        self.scale = float(z["scale"])
        self.unit = str(z["unit"])
        self.order = int(z["order"])
        for k in z.files:
            m = re.match(r"(bulk|bnd)_(\d+)_(\d+)_(\d+)$", k)
            if m:
                getattr(self, m.group(1)).setdefault(int(m.group(2)), []).append((int(m.group(3)), z[k]))
            elif k.startswith("qual_"):
                self.quality[int(k[5:])] = z[k]
            elif k.startswith("ptnode_"):
                self.point_nodes[int(k[7:])] = int(z[k])

    def _grid(self, src, idname):
        import pyvista as pv
        cells, types, ids = [], [], []
        for num, blocks in sorted(src.items()):
            for gt, conn in blocks:
                vt = VTK_OF_GMSH.get(gt)
                if vt is None:
                    continue
                c = conn[:, PERM_GMSH_TO_VTK[gt]] if gt in PERM_GMSH_TO_VTK else conn
                n = c.shape[1]
                cells.append(np.hstack([np.full((len(c), 1), n), c]).ravel())
                types.append(np.full(len(c), vt, dtype=np.uint8))
                ids.append(np.full(len(c), num))
        if not cells:
            g = pv.UnstructuredGrid()
            return g
        g = pv.UnstructuredGrid(np.concatenate(cells), np.concatenate(types), self.nodes.copy())
        g.cell_data[idname] = np.concatenate(ids)
        return g

    def bulk_grid(self):
        g = self._grid(self.bulk, "dom")
        if self.quality and g.n_cells:
            q = []
            for num in sorted(self.bulk):
                qq = self.quality.get(num)
                n = sum(len(c) for _, c in self.bulk[num])
                q.append(qq if qq is not None and len(qq) == n else np.ones(n))
            g.cell_data["quality"] = np.concatenate(q)
        return g

    def boundary_grid(self):
        return self._grid(self.bnd, "bnd")


# --------------------------------------------------------------------------- solution
@dataclass
class Frame:
    file: str
    label: str
    value: float
    mode: int = 0          # eigenmode index (1-based) when the file holds several modes


class Solution:
    def __init__(self, folder: str, meta: dict | None = None):
        """*meta*: the SIF's metadata of a run still in progress (its meta.json is written when it ends); the
        frames are the output files written so far."""
        self.folder = folder
        if meta is None:
            with open(os.path.join(folder, "meta.json")) as f:
                meta = json.load(f)
        self.meta = meta
        self.topo = Topology(os.path.join(folder, "mesh.npz"))
        self.sdim = self.topo.sdim
        self.unit = self.topo.unit
        self.scale = self.topo.scale
        self.kind = self.meta.get("kind", "study.stationary")
        self.frames = self._frames()
        self._bulk = None
        self._bnd = None
        self._cache: dict = {}
        self.moving = bool(self.meta.get("moving_mesh"))   # deforming electrodes: node coordinates per frame
        self._geom_frame = 0
        self._frame_nodes = None
        self._cmatrix: np.ndarray | None = None
        self._scalars = (None, {})       # (file stamp, {name: one value per saved frame}): see scalars()
        self._side_cache = (None, {})    # (frame, per-domain field values): see sides()
        self.turbulence_warnings: list[str] = []
        self.turbulence_reset_share = 0.0      # of the nodes: k and epsilon (or omega) reset by Elmer, last frame read
        self._turb_warn_keys: set[tuple] = set()
        self._disk_user_funcs: dict | None = None

    @property
    def capacitance_matrix(self) -> np.ndarray | None:
        """The capacitance matrix written by StatElecSolver, in the unit system of the model (Farads with the SI
        permittivity of vacuum; the example normalises it to 1), when the run
        included ``Calculate Capacitance Matrix = True`` (i.e. at least one
        ``es.terminal`` boundary). Reads ``cmatrix.dat`` from the solution folder on
        first access; None when no such file was written."""
        if self._cmatrix is None:
            path = os.path.join(self.folder, "cmatrix.dat")
            if os.path.isfile(path):
                try:
                    self._cmatrix = np.atleast_2d(np.loadtxt(path))     # a single body gives one number: still 1 x 1
                except (ValueError, OSError):   # malformed or unreadable matrix file
                    pass                        # capacitance matrix unavailable for this run
        return self._cmatrix

    def capacitance_table(self):
        """The capacitance matrix as (columns, rows) for a table: a "Body" column and one column per capacitance
        body, one row per body (C[i][j] is the charge on body i at unit potential of body j).  None when the run
        wrote no matrix."""
        c = self.capacitance_matrix
        if c is None:
            return None
        c = np.atleast_2d(np.asarray(c, float))
        cols = ["Body"] + [f"Body {j + 1}" for j in range(c.shape[1])]
        return cols, [[f"Body {i + 1}"] + [float(x) for x in row] for i, row in enumerate(c)]

    @property
    def catalog(self) -> list[tuple]:
        """CATALOG plus this solution's own entries (species named per interface, from the SIF build)."""
        return CATALOG + [tuple(e) for e in (self.meta.get("catalog") or [])]

    @property
    def validity_label(self) -> str:
        """Short status label for display: "converged" for normal solutions, or "not converged: <diagnostics>"
        for solutions that were kept despite not converging. Used in plots, tree, tables, and exports."""
        status = self.meta.get("status", "converged")
        if status == "not converged":
            diags = self.meta.get("diagnostics", [])
            label = f"not converged: {diags[0]}" if diags else "not converged"
        elif status == "failed":
            label = "failed"
        else:
            label = "converged"
        stale = self.meta.get("stale")           # set by the window when the model file's stored assets no longer match
        if stale:
            label = f"STALE ({stale})" if label == "converged" else f"{label}; STALE ({stale})"
        return label

    @property
    def accuracy_note(self) -> str:
        """The solver's own estimate of its error, for solvers that give one (pdae-asymp); shown with every plot."""
        d = self.meta.get("pdae")
        if not d:
            return ""
        bad = "NOT CONVERGED, " if self.meta.get("status") != "converged" else ""
        return f"{bad}estimated relative error {d['estimated_error']:.1e} (pdae-asymp, degree {d['degree']})"

    def _bflux(self, expr) -> bool:
        """True if *expr* reads a flux density reconstructed from nodal reaction loads."""
        extra = [a for a, _s, c, *_r in (self.meta.get("catalog") or []) if c in ("bflux", "-bflux")]
        return bool(_BFLUX.search(str(expr)) or extra and re.search(
            r"\b(?:" + "|".join(re.escape(a).replace(r"\.", r"[._]") for a in extra) + r")\b", str(expr)))

    def _set_geometry(self, i: int):
        """Moving meshes: put frame *i*'s node coordinates into the topology (grids and weights follow)."""
        if not self.moving or i < 0 or i == self._geom_frame:
            return
        if self._frame_nodes is None:
            with np.load(os.path.join(self.folder, "frames.npz")) as z:
                self._frame_nodes = {k: z[k] for k in z.files}
        nodes = self._frame_nodes.get(f"f{i}")
        if nodes is None:
            return
        fm = self.meta.get("frame_mesh") or []
        r = int(fm[i]) if i < len(fm) else 0
        if r != getattr(self, "_mesh_index", 0):            # remeshed: this frame has its own connectivity
            self.topo = Topology(os.path.join(self.folder, "mesh.npz" if r == 0 else f"mesh_{r}.npz"))
            self._mesh_index = r
        self.topo.nodes = nodes
        self._geom_frame = i
        self._bulk = self._bnd = None
        self._blump = None
        self._lscale = {}

    def boundary_paths(self, entities) -> list[np.ndarray]:
        """2D: node indices along the selected boundaries, one ordered chain per connected piece (mid-side nodes
        of quadratic edges included, in order)."""
        edges = []
        for b in entities:
            for gt, conn in self.topo.bnd.get(int(b), []):
                for row in np.asarray(conn):
                    edges.append((int(row[0]), int(row[1]), int(row[2]) if int(gt) == 8 and len(row) > 2 else None))
        adj: dict = {}
        for a, b, m in edges:
            adj.setdefault(a, []).append((b, m))
            adj.setdefault(b, []).append((a, m))
        used, paths = set(), []
        starts = [n for n, nb in adj.items() if len(nb) != 2] + list(adj)
        for s in starts:
            for nxt, mid in adj[s]:
                if frozenset((s, nxt)) in used:
                    continue
                path, prev, cur = [s], s, nxt
                used.add(frozenset((s, nxt)))
                if mid is not None:
                    path.append(mid)
                while True:
                    path.append(cur)
                    if cur == s or len(adj[cur]) != 2:
                        break
                    (n1, m1), (n2, m2) = adj[cur]
                    nn, mm = (n2, m2) if n1 == prev else (n1, m1)
                    if frozenset((cur, nn)) in used:
                        break
                    used.add(frozenset((cur, nn)))
                    if mm is not None:
                        path.append(mm)
                    prev, cur = cur, nn
                paths.append(np.array(path, np.int64))
        return paths

    def initial_nodes(self):
        if not self.moving:
            return self.topo.nodes
        if self._frame_nodes is None:
            with np.load(os.path.join(self.folder, "frames.npz")) as z:
                self._frame_nodes = {k: z[k] for k in z.files}
        return self._frame_nodes["f0"]

    def _frames(self) -> list[Frame]:
        res = os.path.join(self.folder, "results")
        files = sorted(glob.glob(os.path.join(res, "case_t*.vtu")))
        sides = sorted(glob.glob(os.path.join(res, "sides_t*.vtu")))       # the per-body fields, one file per save
        if not files:                                                       # a parallel run
            sides = sorted(glob.glob(os.path.join(res, "sides_t*.pvtu")))
            files = [f for f in sorted(glob.glob(os.path.join(res, "*.pvtu"))) if f not in sides]
        self._files, self._side_files = files, sides
        out = []
        if self.kind == "study.eigen":
            eig = self.meta.get("eigen", [])
            buckling = self.meta.get("analysis") == "buckling"
            for i, lam in enumerate(eig, 1):
                if buckling:        # the eigenvalue is the load factor itself (it can be negative: loads reversed)
                    out.append(Frame(files[-1] if files else "", f"load factor={lam:.6g}", float(lam), mode=i))
                    continue
                f = math.sqrt(abs(lam)) / (2 * math.pi)
                out.append(Frame(files[-1] if files else "", f"eigfreq={f:.6g} Hz", f, mode=i))
            if not eig and files:
                out.append(Frame(files[-1], "Mode 1", 0.0, mode=1))
        elif self.kind == "study.time":
            times = self.meta.get("times", [])
            for i, fn in enumerate(files):
                t = times[i] if i < len(times) else float(i + 1)
                out.append(Frame(fn, f"Time={t:.6g} {self.meta.get('tunit', 's')}", t))
        elif self.kind == "study.freq":
            freqs = self.meta.get("freqs", [])
            for i, fn in enumerate(files):
                f = freqs[i] if i < len(freqs) else float(i + 1)
                out.append(Frame(fn, f"freq={f:.6g} Hz", f))
        else:
            for fn in files[-1:]:
                out.append(Frame(fn, "", 0.0))
        return out

    def frame_labels(self):
        return [fr.label for fr in self.frames]

    def scalars(self) -> dict:
        """Elmer's global results as SaveScalars wrote them: {name in lower case: one value per saved frame}.
        The names are in the file <scalars>.names ("   3: res: magnetic field energy"), the values in the columns
        of <scalars>, one row per save.  Empty when the run wrote none."""
        name = self.meta.get("scalars")
        if not name:
            return {}
        path = os.path.join(self.folder, "results", str(name))
        try:
            stamp = (os.path.getmtime(path), os.path.getsize(path))
        except OSError:
            return {}
        if stamp != self._scalars[0]:
            out = {}
            try:
                with open(path + ".names") as f:
                    cols = {int(m.group(1)) - 1: m.group(2).strip().lower()
                            for m in re.finditer(r"^\s*(\d+):\s*(\S.*)$", f.read(), re.M)}
                with open(path) as f:
                    rows = [[float(x) for x in line.split()] for line in f if line.strip()]
                width = min((len(r) for r in rows), default=0)
                out = {nm: np.array([r[j] for r in rows]) for j, nm in cols.items() if j < width}
            except (OSError, ValueError):
                out = {}
            self._scalars = (stamp, out)
        return self._scalars[1]

    def _scalar_row(self, col, i: int) -> int | None:
        """Row index in a SaveScalars column matching frame *i*; None when rows do not align with frames."""
        if col is None or not len(col):
            return None
        files = getattr(self, "_files", [])
        if self.kind in ("study.time", "study.freq") and len(col) == len(files):
            row = i                                  # one row per saved frame
        elif i == len(self.frames) - 1:
            row = len(col) - 1                       # a stationary solution: the converged state is the last row
        else:
            return None
        return row if 0 <= row < len(col) else None

    def _circuit_scalars(self, i: int) -> list[tuple[str, str, str, object]]:
        """Circuit global results (name, label, unit, value) at frame *i* from SaveScalars (scalars.dat).

        In Frequency Domain, currents, voltages and coil impedances are complex (np.complex128) so real(), imag(),
        abs() and arg() work directly; division by zero current produces NaN instead of crashing or inventing a value.
        Empty when the run has no circuit columns in scalars.dat.
        """
        data = self.scalars()
        if not data:
            return []
        depth = "" if (self.sdim == 2 and self.meta.get("axi")) else " (for 1 m of depth)"
        freq_study = self.kind == "study.freq"

        def read(stem: str):
            kr, ki = f"res: {stem} re", f"res: {stem} im"
            if kr in data and ki in data:
                rr, ri = self._scalar_row(data[kr], i), self._scalar_row(data[ki], i)
                if rr is not None and ri is not None:
                    return np.complex128(complex(float(data[kr][rr]), float(data[ki][ri]))), True
                return None, True
            k = f"res: {stem}"
            if k in data:
                r = self._scalar_row(data[k], i)
                if r is not None:
                    return np.float64(float(data[k][r])), False
            return None, False

        out: list[tuple[str, str, str, object]] = []
        coil_labels = self.meta.get("coil_labels") or {}
        coil_ids = sorted({
            int(m.group(1)) for key in data
            for m in (re.fullmatch(r"res:\s*i_component\((\d+)\)(?:\s+re)?", key),) if m
        })
        for cid in coil_ids:
            ic, is_cplx = read(f"i_component({cid})")
            if ic is None:
                continue
            vc, _ = read(f"v_component({cid})")
            rc, _ = read(f"r_component({cid})")
            clbl = coil_labels.get(str(cid))
            cname = f"Coil {cid} ({clbl})" if clbl else f"Coil {cid}"
            out.append((f"mf.ICoil_{cid}", f"{cname} current", "A", ic))
            if vc is not None:
                out.append((f"mf.VCoil_{cid}", f"{cname} voltage{depth}", "V", vc))
            if freq_study or is_cplx:
                if vc is not None:
                    ic_abs = float(abs(ic))
                    if ic_abs > 0.0 and math.isfinite(ic_abs) and math.isfinite(float(abs(vc))):
                        z = np.complex128(complex(vc) / complex(ic))
                    else:
                        z = np.complex128(complex(float("nan"), float("nan")))
                    out.append((f"mf.ZCoil_{cid}", f"{cname} impedance{depth}", "ohm", z))
                    out.append((f"mf.RCoil_{cid}", f"{cname} resistance{depth}", "ohm", np.float64(z.real)))
                    fval = self.frames[i].value if 0 <= i < len(self.frames) else 0.0
                    lval = (float(z.imag) / (2.0 * math.pi * fval)
                            if (fval != 0.0 and math.isfinite(float(z.imag))) else float("nan"))
                    out.append((f"mf.LCoil_{cid}", f"{cname} inductance{depth}", "H", np.float64(lval)))
            elif self.kind == "study.stationary":
                if vc is not None:
                    ic_abs = float(abs(ic))
                    z = (np.float64(float(vc) / float(ic))
                         if (ic_abs > 0.0 and math.isfinite(ic_abs) and math.isfinite(float(vc)))
                         else np.float64(float("nan")))
                else:
                    z = None
                if rc is not None:
                    out.append((f"mf.RCoil_{cid}", f"{cname} resistance{depth}", "ohm", rc))
                elif z is not None:
                    out.append((f"mf.RCoil_{cid}", f"{cname} resistance{depth}", "ohm", z))
                if z is not None:
                    out.append((f"mf.ZCoil_{cid}", f"{cname} impedance{depth}", "ohm", z))
            else:
                if rc is not None:
                    out.append((f"mf.RCoil_{cid}", f"{cname} resistance{depth}", "ohm", rc))

        offsets = self.meta.get("circuit_offsets") or {}
        elems = sorted({
            (m.group(2), m.group(1)) for key in data
            for m in (re.fullmatch(r"res:\s*([iv])_([a-z0-9_]+)(?:\s+re)?", key),)
            if m and not m.group(2).startswith("component")
        })
        for elem, qty in elems:
            val, is_cplx = read(f"{qty}_{elem}")
            if val is not None:
                if self.kind == "study.time" and not is_cplx:
                    off = offsets.get(f"{qty}_{elem}")
                    if off:
                        val = np.float64(float(val) + float(off))
                unit = "A" if qty == "i" else "V"
                what = "current" if qty == "i" else "voltage"
                out.append((f"cir.{elem}_{qty}", f"{elem} {what}", unit, val))
        node_map = self.meta.get("circuit_nodes") or {}
        if node_map:
            gnd = np.complex128(0.0) if freq_study else np.float64(0.0)
            out.append(("cir.v_0", "Node 0 voltage (ground)", "V", gnd))
            for stem, node_name in sorted(node_map.items(), key=lambda kv: kv[1]):
                val, _is_cplx = read(stem)
                if val is not None:
                    out.append((f"cir.v_{node_name}", f"Node {node_name} voltage", "V", val))
        return out

    def scalar(self, name: str, i: int) -> float | complex | None:
        """The global result *name* (SCALARS or circuit globals) at frame *i*; None when not written."""
        entry = next((e for e in SCALARS if e[0] == name), None)
        if entry is not None:
            data = self.scalars()
            col = next((data[src] for src in entry[1] if src in data), None)
            row = self._scalar_row(col, i)
            if row is None:
                return None
            turn = 2 * math.pi if entry[5] and self.sdim == 2 and self.meta.get("axi") else 1.0
            return float(col[row]) * turn
        for gname, _label, _unit, val in self._circuit_scalars(i):
            if gname == name:
                return complex(val) if isinstance(val, (complex, np.complexfloating)) else float(val)
        return None

    def sides(self, i: int) -> dict:
        """Fields that jump at material interfaces, per domain: {array: {domain: (node indices, values)}}.

        Elmer's nodal fields are continuous: at an interface node they hold one value, an average over both
        materials (the magnetic field at an iron surface, wrong on either side by orders of magnitude).  For the
        fields in meta "side_fields" Elmer also wrote the elemental field averaged within each body, in a second
        file whose nodes are doubled at the body interfaces.  Empty when the run has no such file."""
        if self._side_cache[0] == i:
            return self._side_cache[1]
        out: dict = {}
        files = getattr(self, "_files", [])
        sfiles = getattr(self, "_side_files", [])
        fields = [str(f).lower() for f in (self.meta.get("side_fields") or [])]
        fr = self.frames[i] if 0 <= i < len(self.frames) else None
        if fields and fr is not None and not fr.mode and len(sfiles) == len(files) and fr.file in files:
            import pyvista as pv
            self._set_geometry(i)
            g = pv.read(sfiles[files.index(fr.file)])
            if "GeometryIds" in g.cell_data:
                gid = np.asarray(g.cell_data["GeometryIds"])
                bulk = np.array([_VTK_DIM.get(int(t), -1) == self.sdim for t in g.celltypes])
                pts = np.asarray(g.points, float) / self.scale
                nodes = np.asarray(self.topo.nodes, float)
                data = {k.lower(): np.asarray(g.point_data[k], float) for k in g.point_data.keys()}
                for d, blocks in self.topo.bulk.items():
                    cells = np.where(bulk & (gid == int(d)))[0]
                    if not len(cells) or not blocks:
                        continue
                    pid = np.unique(np.asarray(g.extract_cells(cells).point_data["vtkOriginalPointIds"]))
                    dn = np.unique(np.concatenate([np.asarray(c).ravel() for _gt, c in blocks]))
                    at = _match_points(nodes[dn], pts[pid])
                    ok = at >= 0
                    for f in fields:
                        if f in data:
                            name = f[:-2] if f.endswith(" e") else f      # "<field> e": Elmer's elemental twin
                            out.setdefault(name, {})[int(d)] = (dn[ok], data[f][pid[at[ok]]])
        self._side_cache = (i, out)
        return out

    def frame_index(self, sel) -> int:
        if not self.frames:
            return -1
        if sel in (None, "", "last"):
            i = len(self.frames) - 1
        else:
            try:
                i = max(0, min(int(sel), len(self.frames) - 1))
            except (TypeError, ValueError):
                i = len(self.frames) - 1
        self._set_geometry(i)
        return i

    # -- raw arrays mapped onto our topology
    def arrays(self, i: int, side: int | None = None) -> dict:
        """The arrays of frame *i* on the nodes.  *side*: a domain number; the fields that jump at material
        interfaces (see sides()) then hold that domain's values at its nodes, interface nodes included."""
        if side is not None:
            base = self.arrays(i)
            out = dict(base)
            for name, doms in self.sides(i).items():
                hit = doms.get(int(side))
                if hit is not None and name in base and np.ndim(base[name]) > 0 and np.shape(base[name])[1:] == np.shape(hit[1])[1:]:
                    a = np.array(base[name], dtype=float)
                    a[hit[0]] = hit[1]
                    out[name] = a
            return out
        self._set_geometry(i)
        if i in self._cache:
            return self._cache[i]
        import pyvista as pv
        fr = self.frames[i]
        g = pv.read(fr.file)
        n = len(self.topo.nodes)
        out = {}
        if g.n_points == n:
            for k in g.point_data.keys():
                out[k.lower()] = np.asarray(g.point_data[k])
        else:  # parallel output or different numbering: map by coordinates
            pts = np.asarray(g.points) / self.scale
            key = lambda P: [tuple(r) for r in np.round(P / (np.ptp(self.topo.nodes) + 1e-30) * 1e9).astype(np.int64)]  # noqa: E731
            idx = {k: j for j, k in enumerate(key(pts))}
            mapping = np.array([idx.get(k, 0) for k in key(self.topo.nodes)])
            for k in g.point_data.keys():
                out[k.lower()] = np.asarray(g.point_data[k])[mapping]
        if fr.mode:
            # ResultOutputSolver writes mode N of a field as "<field> EigenMode<N>" (VtuOutputSolver.F90); a file
            # without these arrays holds no mode shapes, which mode_shape_problems reports after the run
            suffix = f" eigenmode{fr.mode}"
            for k in list(out.keys()):
                if k.endswith(suffix):
                    out[k[: -len(suffix)]] = out[k]
        # a harmonic solution: Elmer 9 writes "<var> harmonicmode1" (+ " im"), later versions "<var>" and
        # "<var> im"; use the later names for both
        for k in [k for k in out if k.endswith(" harmonicmode1") or k.endswith(" harmonicmode1 im")]:
            base, im = k.split(" harmonicmode1")
            out.setdefault(base + im, out[k])
        for k in [k for k in out if k.endswith(" 1")]:      # split components "name 1", "name 2" -> "name"
            base = k[:-2]
            if base not in out and f"{base} 2" in out:
                cols = [out[f"{base} {j}"] for j in (1, 2, 3) if f"{base} {j}" in out]
                if all(np.ndim(c) == 1 for c in cols):
                    out[base] = np.column_stack(cols + [np.zeros(n)] * (3 - len(cols)))
        E = self._field_of_potential(out, np.asarray(g.points) if g.n_points == n else self.topo.nodes * self.scale) \
            if not fr.mode else None
        if E is not None:
            out["electric field"] = E
        comps = ("xx", "yy", "zz", "xy", "yz", "xz")
        if "stress" not in out and "stress_xx" in out:      # ResultOutputSolve writes tensor components apart
            out["stress"] = np.column_stack([out.get(f"stress_{c}", np.zeros(n)) for c in comps])
        if "stress" not in out and self.meta.get("backend") == "nastran":
            t = stress_tensor(out, n)          # a NASTRAN solution saved before it wrote the "stress" array
            if t is not None:
                out["stress"] = t
        for var, doms in (self.meta.get("var_domains") or {}).items():
            # a physics on some domains only: its fields (and their loads, fluxes, gradients) are undefined outside,
            # where Elmer writes zeros; leave them blank there, as COMSOL does
            mask = self._node_mask("domain", doms)
            if mask is None:
                continue
            for k in [k for k in out if k == var or k.startswith(var + " ")]:
                a = np.array(out[k], dtype=float)
                a[~mask] = np.nan
                out[k] = a
        if self.moving and getattr(self, "_mesh_index", 0) == 0:   # deforming electrodes: displacement from the start
            out["mesh displacement"] = (np.asarray(self.topo.nodes, float) - self.initial_nodes()) * self.scale
        self._turbulence_arrays(out, i)
        self._cache = {i: out}
        return out

    def _record_turb_warning(self, key: tuple, msg: str) -> None:
        if key not in self._turb_warn_keys:
            self._turb_warn_keys.add(key)
            self.turbulence_warnings.append(msg)

    def _prop_funcs(self) -> dict:
        if self.user_funcs:
            return self.user_funcs
        if self._disk_user_funcs is None:
            self._disk_user_funcs = {}
            mpath = os.path.join(self.folder, "model.json")
            if os.path.isfile(mpath):
                try:
                    from .model import Model
                    from .sif import global_eval_funcs
                    with open(mpath, encoding="utf-8") as f:
                        m = Model.from_dict(json.load(f))
                    params = {**(self.meta.get("params") or {}), **self.params}
                    self._disk_user_funcs = global_eval_funcs(m.global_defs, params)
                except (OSError, ValueError, TypeError, KeyError, units.ExprError):
                    self._disk_user_funcs = {}
        return self._disk_user_funcs

    def _prop_env(self, out: dict, mask: np.ndarray, frame_i: int) -> dict:
        """Build the nodal evaluation namespace (params, coordinates, t, and solution fields) on *mask*."""
        pts = np.asarray(self.topo.nodes, float)[mask] * self.scale
        env: dict = {**(self.meta.get("params") or {}), **self.params}
        env["x"], env["y"], env["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        if self.sdim == 2:
            env["r"] = pts[:, 0]
            if self.meta.get("axi"):
                env["z"] = pts[:, 1]
        if self.kind == "study.time" and 0 <= frame_i < len(self.frames):
            env["t"] = float(self.frames[frame_i].value)
        else:
            env.setdefault("t", 0.0)
        if self.kind == "study.freq" and 0 <= frame_i < len(self.frames):
            env["freq"] = float(self.frames[frame_i].value)
        # Expose every solution field that sif.py ctx.fields / CATALOG / SHORT accept
        for alias, src, comp, _lbl, _u, _k in self.catalog:
            if src not in out:
                continue
            a = np.asarray(out[src])
            if comp is None:
                v = a[mask] if a.ndim == 1 else a[mask, 0]
            elif isinstance(comp, int):
                if a.ndim < 2 or comp >= a.shape[1]:
                    continue
                v = a[mask, comp]
            elif comp == "mag":
                v = np.linalg.norm(a[mask], axis=1) if a.ndim == 2 else np.abs(a[mask])
            else:
                continue
            env[alias.replace(".", "_")] = v
        for k, a in out.items():
            aa = np.asarray(a)
            if aa.ndim == 1:
                env.setdefault(k.replace(" ", "_"), aa[mask])
        for short_name, full_name in SHORT.items():
            fk = full_name.replace(".", "_")
            if fk in env:
                env[short_name] = env[fk]
        if "velocity" in out:
            vel = np.asarray(out["velocity"], float)
            if vel.ndim == 2:
                for idx, (c_short, c_spf) in enumerate((("u", "u_spf_x"), ("v", "u_spf_y"), ("w", "u_spf_z"))):
                    col = vel[mask, idx] if idx < vel.shape[1] else np.zeros(len(pts), dtype=float)
                    env.setdefault(c_short, col)
                    env.setdefault(c_spf, col)
        for src, prefix in (("phil grad", "dphild"), ("phil flux", "phil_flux_")):
            if src in out and np.asarray(out[src]).ndim == 2:
                arr_v = np.asarray(out[src], float)
                for idx, axis in enumerate("xyz"):
                    if idx < arr_v.shape[1]:
                        env.setdefault(f"{prefix}{axis}", arr_v[mask, idx])
        for sym, src in (("k", "kinetic energy"), ("ep", "kinetic dissipation"), ("om", "specific dissipation")):
            if src in out:
                a = np.asarray(out[src], float)
                env.setdefault(sym, a[mask] if a.ndim == 1 else a[mask, 0])
        return env

    def _eval_node_prop(self, spec, mask: np.ndarray, out: dict, frame_i: int) -> np.ndarray:
        """Evaluate a stored numeric value or SI expression on the nodes selected by *mask*."""
        count = int(np.sum(mask))
        if not count:
            return np.zeros(0, float)
        if isinstance(spec, (int, float)):
            return np.full(count, float(spec), dtype=float)
        env = self._prop_env(out, mask, frame_i)
        val = np.real(units.evaluate(_dotted(str(spec)), env, self._prop_funcs()))
        return np.broadcast_to(np.asarray(val, float), (count,)).copy()

    def _turbulence_arrays(self, out: dict, frame_i: int) -> None:
        """Derive turbulence viscosity, omega separation, and wall-law u_tau / y+ when not written by the solver.

        OpenFOAM writes nut, omega, yPlus and wallShearStress directly (converted into VTU by convert.py), so
        existing arrays are kept untouched. Elmer writes k and 'kinetic dissipation' (which holds omega in SST
        k-omega), so omega is separated from spf.ep and nuT, muT, u_tau, y+ are computed from the run's own
        constants. On Elmer walls, KEWALL (fem/src/Walls.F90) uses fixed CMYY = 0.09 and alpha = min(1, y+/10):
        k = (u_tau^2 / sqrt(0.09)) * min(1, y+/10), inverted across the branch join at y+ = 10.
        Any property evaluation failure is recorded once as a warning and omits only the dependent quantity.
        """
        turb = self.meta.get("turbulence")
        if not turb or turb.get("model") in (None, "", "laminar"):
            return
        model = str(turb["model"])
        n = len(self.topo.nodes)
        if model == "k_omega_sst" and "kinetic dissipation" in out:
            if "specific dissipation" not in out:
                out["specific dissipation"] = out.pop("kinetic dissipation")
            else:
                out.pop("kinetic dissipation")

        def _domain_field(key: str, label: str, default: float | None = None) -> np.ndarray | None:
            arr = np.full(n, np.nan if default is None else float(default), dtype=float)
            doms = turb.get("domains") or {}
            had_any = False
            if doms:
                for d_str, info in sorted(doms.items()):
                    if key not in info or info[key] is None:
                        continue
                    mask = self._node_mask("domain", [int(d_str)])
                    if mask is None or not np.any(mask):
                        continue
                    spec = info[key]
                    try:
                        arr[mask] = self._eval_node_prop(spec, mask, out, frame_i)
                        had_any = True
                    except (units.ExprError, ValueError, TypeError, ZeroDivisionError,
                            KeyError, ArithmeticError, NameError) as exc:
                        self._record_turb_warning(
                            (key, str(spec)),
                            f"Turbulence result skipped: could not evaluate {label} ({spec!r}): {exc}",
                        )
                        return None
            elif key in turb and turb[key] is not None:
                spec = turb[key]
                try:
                    arr[:] = self._eval_node_prop(spec, np.ones(n, dtype=bool), out, frame_i)
                    had_any = True
                except (units.ExprError, ValueError, TypeError, ZeroDivisionError,
                        KeyError, ArithmeticError, NameError) as exc:
                    self._record_turb_warning(
                        (key, str(spec)),
                        f"Turbulence result skipped: could not evaluate {label} ({spec!r}): {exc}",
                    )
                    return None
            return arr if (had_any or default is not None) else None

        need_nut_ke = "turbulent viscosity" not in out and model == "k_epsilon"
        need_nut_sst = "turbulent viscosity" not in out and model == "k_omega_sst"
        need_mut = "turbulent dynamic viscosity" not in out
        walls = turb.get("walls") or {}
        need_wall = "wall yplus" not in out and bool(walls) and "kinetic energy" in out

        cmu = _domain_field("cmu", "KE Cmu", turb.get("cmu", 0.09)) if need_nut_ke else None
        if need_nut_ke and cmu is not None:
            k_arr, ep_arr = out.get("kinetic energy"), out.get("kinetic dissipation")
            if k_arr is not None and ep_arr is not None:
                k = np.asarray(k_arr, float)
                ep = np.asarray(ep_arr, float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    valid = np.isfinite(k) & np.isfinite(ep) & np.isfinite(cmu)
                    nut = np.where(valid, np.where(ep > 0.0, cmu * np.maximum(k, 0.0) ** 2 / ep, 0.0), np.nan)
                out["turbulent viscosity"] = nut

        rho = (_domain_field("rho", "density (rho)", (self.meta.get("foam") or {}).get("rho"))
               if (need_mut or need_wall or need_nut_ke or need_nut_sst) else None)
        mu = _domain_field("mu", "dynamic viscosity (mu)") if (need_wall or need_nut_ke or need_nut_sst) else None

        if need_nut_sst and rho is not None and mu is not None:
            nut = self._sst_kinematic_viscosity(out, rho, mu)
            if nut is not None:
                out["turbulent viscosity"] = nut

        # Nodes where the last solve gave k or epsilon at or below zero.  KESolver resets them so that nu_T is exactly
        # the fluid's own viscosity (9.0 to 26.2.1), or to exactly KE Clip = 1e-6 of the largest k and epsilon (the
        # KESolver rewritten in December 2026, and k in the older ones); SSTKomega sets k to 1e-12.
        if (need_nut_ke or need_nut_sst) and rho is not None and mu is not None and "turbulent viscosity" in out:
            if model == "k_epsilon":
                with np.errstate(divide="ignore", invalid="ignore"):
                    reset = np.abs(np.asarray(out["turbulent viscosity"], float) * rho / mu - 1.0) < 1e-6
                for name in ("kinetic energy", "kinetic dissipation"):
                    v = np.asarray(out[name], float)
                    reset |= np.isclose(v, 1e-6 * np.nanmax(v), rtol=1e-4, atol=0.0)
            else:
                reset = np.asarray(out["kinetic energy"], float) <= 1.0001e-12
            self.turbulence_reset_share = float(np.mean(reset)) if n else 0.0

        if need_mut and rho is not None and "turbulent viscosity" in out:
            nut = np.asarray(out["turbulent viscosity"], float)
            out["turbulent dynamic viscosity"] = rho * nut

        if need_wall and rho is not None and mu is not None:
            k = np.asarray(out["kinetic energy"], float)
            c_wall = 0.09                       # KEWALL (Walls.F90) uses fixed CMYY = 0.09, not KE Cmu
            sqrt_c = math.sqrt(c_wall)
            c_quarter = c_wall ** 0.25
            ut_sum = np.zeros(n, dtype=float)
            yp_sum = np.zeros(n, dtype=float)
            cnt = np.zeros(n, dtype=int)
            for b_str, dw_spec in sorted(walls.items()):
                mask = self._node_mask("boundary", [int(b_str)])
                if mask is None or not np.any(mask):
                    continue
                try:
                    dw = self._eval_node_prop(dw_spec, mask, out, frame_i)
                except (units.ExprError, ValueError, TypeError, ZeroDivisionError,
                        KeyError, ArithmeticError, NameError) as exc:
                    self._record_turb_warning(
                        ("delta_w", str(dw_spec)),
                        f"Turbulence wall y+ skipped on boundary {b_str}: "
                        f"could not evaluate Wall distance delta_w ({dw_spec!r}): {exc}",
                    )
                    continue
                rho_m, mu_m = rho[mask], mu[mask]
                k_m = np.maximum(k[mask], 0.0)
                # Invert KEWALL: k = (u_tau^2 / sqrt(0.09)) * min(1, y+/10).
                # Branches meet at y+ = 10: u_tau_10 = 10*mu/(rho*dw), k_10 = u_tau_10^2 / sqrt(0.09).
                with np.errstate(divide="ignore", invalid="ignore"):
                    ut10 = 10.0 * mu_m / (rho_m * dw)
                    k10 = (ut10 ** 2) / sqrt_c
                    ut_hi = c_quarter * np.sqrt(k_m)
                    ut_lo = np.cbrt(10.0 * mu_m * sqrt_c * k_m / (rho_m * dw))
                    ut = np.where(k_m >= k10, ut_hi, ut_lo)
                    yp = rho_m * ut * dw / mu_m
                ok = (np.isfinite(ut) & np.isfinite(yp) & np.isfinite(k[mask])
                      & (rho_m > 0.0) & (mu_m > 0.0) & (dw > 0.0))
                idx = np.where(mask)[0][ok]
                ut_sum[idx] += ut[ok]
                yp_sum[idx] += yp[ok]
                cnt[idx] += 1
            if np.any(cnt > 0):
                u_tau = np.full(n, np.nan, dtype=float)
                y_plus = np.full(n, np.nan, dtype=float)
                on = cnt > 0
                u_tau[on] = ut_sum[on] / cnt[on]
                y_plus[on] = yp_sum[on] / cnt[on]
                out["friction velocity"] = u_tau
                out["wall yplus"] = y_plus

    def _sst_kinematic_viscosity(self, out: dict, rho: np.ndarray, mu: np.ndarray) -> np.ndarray | None:
        """Menter k-omega SST eddy viscosity acting in Elmer's momentum equation
        (MaterialModels.F90, case 'sst k-omega'): nu_T = a1 * k / max(a1 * omega, S * F2), with a1 = 0.31,
        beta* = 0.09, S = sqrt(2 S_ij S_ij) (strain rate magnitude), and
        F2 = tanh(max(2*sqrt(k)/(beta* * omega * d), 500*nu/(d^2 * omega))^2).
        """
        k_arr = out.get("kinetic energy")
        om_arr = out.get("specific dissipation")
        d_arr = out.get("wall distance")
        vel_arr = out.get("velocity")
        if k_arr is None or om_arr is None or d_arr is None or vel_arr is None:
            return None
        k = np.asarray(k_arr, float)
        om = np.asarray(om_arr, float)
        d = np.asarray(d_arr, float)
        vel = np.asarray(vel_arr, float)
        n = len(self.topo.nodes)
        if vel.ndim != 2 or len(vel) != n:
            return None
        if vel.shape[1] < 3:
            vel = np.column_stack([vel] + [np.zeros(n, dtype=float)] * (3 - vel.shape[1]))
        grid = self.topo.bulk_grid()
        grid.points = np.asarray(self.topo.nodes, float) * self.scale
        grid.point_data["vel"] = vel[:, :3]
        grad = np.asarray(grid.compute_derivative(scalars="vel", gradient="grad").point_data["grad"], float)
        # VTK gradient of a 3-vector is ordered [du/dx, du/dy, du/dz, dv/dx, dv/dy, dv/dz, dw/dx, dw/dy, dw/dz]
        ux, uy, uz = grad[:, 0], grad[:, 1], grad[:, 2]
        vx, vy, vz = grad[:, 3], grad[:, 4], grad[:, 5]
        wx, wy, wz = grad[:, 6], grad[:, 7], grad[:, 8]
        if self.sdim == 2:
            ss = 2.0 * (ux ** 2 + vy ** 2) + (uy + vx) ** 2
        else:
            ss = 2.0 * (ux ** 2 + vy ** 2 + wz ** 2) + (uy + vx) ** 2 + (uz + wx) ** 2 + (vz + wy) ** 2
        strain = np.sqrt(np.maximum(ss, 0.0))
        a1 = 0.31
        beta_star = 0.09
        with np.errstate(divide="ignore", invalid="ignore"):
            nu = mu / rho
            k_pos = np.maximum(k, 0.0)
            term1 = np.where((om > 0.0) & (d > 0.0), 2.0 * np.sqrt(k_pos) / (beta_star * om * d), np.inf)
            term2 = np.where((om > 0.0) & (d > 0.0), 500.0 * nu / (d ** 2 * om), np.inf)
            arg2 = np.maximum(term1, term2)
            # clip arg2 before squaring to avoid overflow in tanh(arg2^2)
            f2 = np.tanh(np.minimum(arg2, 20.0) ** 2)
            denom = np.maximum(a1 * om, strain * f2)
            valid = np.isfinite(k) & np.isfinite(om) & np.isfinite(d) & np.isfinite(rho) & np.isfinite(mu) & (rho > 0.0)
            return np.where(valid, np.where((om > 0.0) & (denom > 0.0), a1 * k_pos / denom, 0.0), np.nan)

    def export_vtu(self, path: str, i: int | None = None) -> None:
        """Write frame *i* to a VTU file.

        Non-turbulent converged runs keep an exact byte copy of the solver's VTU file (and non-converged ones add
        only SolutionStatus) so no other physics gains extra arrays. Turbulent runs include derived turbulence
        arrays (turbulent viscosity, y+, u_tau, and omega instead of kinetic dissipation for k-omega SST).
        """
        import shutil
        import pyvista as pv

        fi = self.frame_index(i)
        src_file = self.frames[fi].file if 0 <= fi < len(self.frames) else ""
        validity = self.validity_label
        turb = self.meta.get("turbulence") or {}
        is_turb = turb.get("model") not in (None, "", "laminar")
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        if not is_turb and src_file and os.path.isfile(src_file):
            if not validity or validity == "converged":
                shutil.copy(src_file, path)
                return
            grid = pv.read(src_file)
            grid.field_data["SolutionStatus"] = np.array([validity])
            grid.save(path)
            return
        arr = self.arrays(fi)
        if src_file and os.path.isfile(src_file):
            grid = pv.read(src_file)
            if grid.n_points != len(self.topo.nodes):
                grid = self.bulk_grid().copy()
                grid.points = np.asarray(self.topo.nodes, float) * self.scale
        else:
            grid = self.bulk_grid().copy()
            grid.points = np.asarray(self.topo.nodes, float) * self.scale
        if turb.get("model") == "k_omega_sst":
            for k in list(grid.point_data.keys()):
                if k.lower() == "kinetic dissipation":
                    del grid.point_data[k]
        present = {k.lower() for k in grid.point_data.keys()}
        turb_keys = ("specific dissipation", "turbulent viscosity", "turbulent dynamic viscosity",
                     "wall yplus", "friction velocity")
        for k in turb_keys:
            if k in arr and k not in present:
                grid.point_data[k] = np.asarray(arr[k], float)
        if validity and validity != "converged":
            grid.field_data["SolutionStatus"] = np.array([validity])
        grid.save(path, binary=True)

    def _field_of_potential(self, arr: dict, points):
        """Electrostatics on quadratic elements: E = -grad V from the shape functions of the solved potential, at each
        node the mean over its elements, in place of the "electric field" that Elmer wrote.  None: keep Elmer's.

        Up to 26.2.1 StatElecSolver gives all nodes of an element its mean field, so E converges with the element size
        like that of linear elements, however smooth V is; builds between 2026-09-16 and the "Constant Weights" of
        physics.NODAL_AVERAGE wrote noise at the corner nodes (issue #49).  A solution of either is right after this.
        *points*: the nodes (m) as the solver had them."""
        V, E = arr.get("potential"), arr.get("electric field")
        solved = {str(s.get("equation", "")).lower() for s in self.meta.get("solvers") or []}
        if (V is None or E is None or np.ndim(E) != 2 or self.meta.get("backend", "elmer") != "elmer"
                or "electrostatics" not in solved or "magnetic flux density" in arr or "potential im" in arr):
            return None                    # with Magnetic Fields, "electric field" has -dA/dt in it
        grid = self.topo.bulk_grid()
        quadratic = np.array([_VTK_DIM.get(int(t), -1) == self.sdim and int(t) >= 21 for t in grid.celltypes], bool)
        if not quadratic.any():
            return None
        grid.points = points
        grid.point_data["V"] = np.asarray(V, float).reshape(len(points), -1)[:, 0]
        doms = (self.meta.get("var_domains") or {}).get("potential")
        cells = np.arange(grid.n_cells) if doms is None else np.where(np.isin(grid.cell_data["dom"], doms))[0]
        part = grid.extract_cells(cells)
        at = np.asarray(part.point_data["vtkOriginalPointIds"])
        grad = np.asarray(part.compute_derivative(scalars="V", gradient="grad").point_data["grad"])
        out = np.array(E, dtype=float)
        out[at] = -grad[:, :out.shape[1]]
        return out

    def available(self, i: int | None = None) -> list[tuple]:
        """Catalog entries whose source array exists, plus raw arrays."""
        i = self.frame_index(i)
        if i < 0:
            return []
        arr = self.arrays(i)
        out = []
        # Two interfaces can name one Elmer array ("joule heating" is ec.Qrh and mf.Q_loss): where the array has an
        # alias of a physics this solution solved, the other physics' alias is left out, so an mf solution does not
        # offer an electric-currents quantity
        solved = set(self.meta.get("physics") or ())
        owners = {}
        for c in self.catalog:
            if "." in c[0]:
                owners.setdefault(c[1], set()).add(c[0].split(".", 1)[0])
        for alias, src, comp, label, unit, kind in self.catalog:
            if solved and "." in alias and alias.split(".", 1)[0] not in solved and owners.get(src, set()) & solved:
                continue
            if src in arr:
                a = arr[src]
                if isinstance(comp, int) and (a.ndim < 2 or comp >= a.shape[1]):
                    continue
                if isinstance(comp, int) and comp == 2 and self.sdim == 2 and src not in ("stress", "deflection"):
                    continue
                if src == "stress" and comp in (4, 5) and self.sdim == 2:
                    continue
                if comp == "cmag" and src + " im" not in arr:      # an amplitude needs the imaginary part
                    continue
                if comp == "qjh" and "phil grad" not in arr and "joule heating" not in arr:
                    continue
                out.append((alias, label, unit, kind))
        for name, _src, label, unit2d, unit_axi, _turn in SCALARS:       # Elmer's global results: one number
            if self.scalar(name, i) is not None:
                out.append((name, label, unit_axi if self.meta.get("axi") else unit2d, "scalar"))
        for name, label, unit, _val in self._circuit_scalars(i):
            out.append((name, label, unit, "scalar"))
        known = {c[1] for c in self.catalog}
        nastran_raw = set(NASTRAN_STRESS) | {"szz"} if self.meta.get("backend") == "nastran" and "stress" in arr else ()
        for k, a in arr.items():
            if k not in known and "eigenmode" not in k and k not in nastran_raw:    # raw names stay usable in expressions
                out.append((k.replace(" ", "_"), k, "", "vector" if a.ndim == 2 and a.shape[1] in (2, 3) else "scalar"))
        out += [("x", "x-coordinate", "m", "scalar"), ("y", "y-coordinate", "m", "scalar")]
        if self.sdim == 3:
            out.append(("z", "z-coordinate", "m", "scalar"))
        return out

    def _wm_per_body(self, i: int, nodal):
        """The nodal energy density 0.5 B.H from each body's own B and H.  Elmer's nodal B and H are averaged across
        a material interface (nodal H in iron next to the interface comes out hundreds of times too high, and
        0.5 B.H of the smeared pair goes negative).  Within a body 0.5 B.H = |B|^2 / (2 mu) of that body, so the
        elemental fields of the body give a value that is non-negative and continuous inside it.  A node on an
        interface belongs to two bodies and can carry one value only: it takes the larger, the energy density of
        the side that stores the energy (a plot is drawn from nodal values); integrals over a body use
        evaluate(..., side=body) and are not affected."""
        out = np.array(nodal, dtype=float)
        seen = np.zeros(len(out), bool)
        for d in sorted(self.topo.bulk):
            mask = self._node_mask("domain", [int(d)])
            arr = self.arrays(i, side=int(d))
            h, b = arr.get("magnetic field strength"), arr.get("magnetic flux density")
            if mask is None or h is None or b is None or np.shape(h) != np.shape(b):
                continue
            w = 0.5 * np.sum(np.atleast_2d(h.T).T * np.atleast_2d(b.T).T, axis=1)
            take = mask & (~seen | (w > out))
            out[take] = w[take]
            seen |= mask
        return out

    def names(self, i: int, side: int | None = None) -> dict:
        arr = self.arrays(i, side)
        names: dict = {}
        for alias, src, comp, label, unit, kind in self.catalog:
            if src not in arr:
                continue
            a = arr[src]
            if comp is None:
                v = a if a.ndim == 1 else a[:, 0]
            elif comp == "vec":
                v = a if a.ndim == 2 else a[:, None]
                if v.shape[1] == 2:
                    v = np.column_stack([v, np.zeros(len(v))])
            elif comp == "mag":
                v = np.linalg.norm(a, axis=1) if a.ndim == 2 else np.abs(a)
            elif comp == "cmag":                       # |u| of a complex field: sqrt(|Re u|^2 + |Im u|^2)
                b = arr.get(src + " im")
                if b is None:
                    continue
                v = np.sqrt(np.sum(np.atleast_2d(a.T).T ** 2, axis=1) + np.sum(np.atleast_2d(b.T).T ** 2, axis=1))
            elif comp in ("bflux", "-bflux"):       # reaction (Loads) -> boundary flux density
                loads = (a if a.ndim == 1 else a[:, 0]) * self.load_scale(src, arr)
                v = self.boundary_projection(loads, self.reaction_boundaries(src)) if self.sdim == 3 else None
                if v is None:
                    A = self._reaction_measure(src)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        v = np.where(A > 0, loads / np.where(A > 0, A, 1.0), np.nan)
                if comp == "-bflux":
                    v = -v
            elif comp == "spl":
                pabs = np.linalg.norm(a, axis=1) if a.ndim == 2 else np.abs(a)
                v = 20 * np.log10(np.maximum(pabs / math.sqrt(2), 1e-30) / 20e-6)
            elif comp == "wm":                         # magnetic energy density 0.5 B.H
                b = arr.get("magnetic flux density")
                if b is None or np.shape(b) != np.shape(a):
                    continue
                v = 0.5 * np.sum(np.atleast_2d(a.T).T * np.atleast_2d(b.T).T, axis=1)
                if side is None and self.sides(i):
                    v = self._wm_per_body(i, v)
            elif comp == "qjh":                        # electrolyte Joule heating -(phil flux . phil grad)
                g = arr.get("phil grad")
                if g is not None and np.shape(g) == np.shape(a):
                    v = -np.sum(np.atleast_2d(a.T).T * np.atleast_2d(g.T).T, axis=1)
                elif "joule heating" in arr:
                    v = np.asarray(arr["joule heating"], float)
                else:
                    continue
            else:
                if a.ndim < 2 or comp >= a.shape[1]:
                    continue
                v = a[:, comp]
            names[alias.replace(".", "_")] = v
        for k, a in arr.items():
            names.setdefault(k.replace(" ", "_"), a if a.ndim == 1 else a)
        if "u" not in names and "spf_u" in names:      # flow models: u, v, w are velocity components
            names["u"], names["v"] = names["spf_u"], names["spf_v"]
            names["w"] = names.get("spf_w", np.zeros_like(names["spf_u"]))
        P = self.topo.nodes * self.scale
        names["x"], names["y"], names["z"] = P[:, 0], P[:, 1], P[:, 2]
        if self.sdim == 2:
            names["r"] = P[:, 0]
            if self.meta.get("axi"):              # 2D axisymmetric: (r, z) coordinates
                names["z"] = P[:, 1]
        if self.kind == "study.freq" and 0 <= i < len(self.frames):
            names["freq"] = self.frames[i].value
        n = len(self.topo.nodes)
        for gname, *_rest in SCALARS:                   # Elmer's global results: numbers, not fields
            val = self.scalar(gname, i)
            if val is not None:
                names[gname.replace(".", "_")] = val
        for gname, _label, _unit, val in self._circuit_scalars(i):
            names[gname.replace(".", "_")] = val
        kpi_cache: dict[tuple, dict] = {}
        for gname, (src, ents, factor) in self.globals.items():     # e.g. cd.es1.Itot, cd.es1.Ra, cd.es1.iavg
            if isinstance(src, str) and src.startswith("kpi:"):
                metric = src.split(":", 1)[1]
                key = tuple(ents)
                if key not in kpi_cache:
                    from .electrochem import electrode_kpis
                    iloc_arr = names.get("cd_iloc")
                    if iloc_arr is None:
                        continue
                    prefix = gname.rsplit(".", 1)[0].replace(".", "_")
                    itot_arr = names.get(f"{prefix}_Itot")
                    itot_v = float(itot_arr[0]) if itot_arr is not None else None
                    kpi_cache[key] = electrode_kpis(self, ents, i, iloc=iloc_arr, itot=itot_v)
                val = kpi_cache[key].get(metric, float("nan"))
                names[gname.replace(".", "_")] = np.full(n, float(val))
                continue
            a = arr.get(src)
            if a is None:
                continue
            mask = self._node_mask("boundary", ents)
            tot = float(np.sum((a if a.ndim == 1 else a[:, 0])[mask])) * factor * self.load_scale(src, arr) \
                if mask is not None else float("nan")
            names[gname.replace(".", "_")] = np.full(n, tot)
        for s, full in SHORT.items():
            fk = full.replace(".", "_")
            if fk in names:
                names[s] = names[fk]
        return names

    # component coupling operators (aveop1(T), intop1(...), maxop1, minop1), global parameters and
    # Definitions variables, all set by the model so result expressions read like COMSOL's
    operators: dict = {}
    user_funcs: dict = {}      # Global Definitions functions (analytic, interp, step, ramp, rect, pw)
    efc: dict = {}             # exterior field calculations {efc1: acoustics.ExteriorField}
    globals: dict = {}         # {name: (array, boundary numbers, factor)}: sums of nodal reactions (electrode currents)
    flux_boundaries: set = set()   # boundaries where a reaction flux exists (others are insulating)
    heat_boundaries: set = set()   # the same for the temperature: its boundaries are not those of the electrodes, and
    #                                a corner node's load must not be spread over a boundary of another physics

    def reaction_boundaries(self, src: str) -> set:
        """The boundaries whose nodes carry the reaction of the array *src* ("temperature loads", "phil loads")."""
        return self.heat_boundaries if src == "temperature loads" else self.flux_boundaries

    def _reaction_measure(self, src: str):
        """Lumped measure of the reaction boundaries of *src* (see boundary_lumped)."""
        if src != "temperature loads":
            return self.boundary_lumped()
        if self._heat_lump is None:
            self._heat_lump = self.boundary_lumped(self.heat_boundaries) if self.heat_boundaries \
                else np.zeros(len(self.topo.nodes))
        return self._heat_lump
    _heat_lump = None

    def boundary_projection(self, loads, boundaries=None):
        """Flux density j on the reaction boundaries of a 3D model from nodal loads L: solve M j = L with the
        consistent boundary mass matrix (matrix-free conjugate gradients).

        Dividing loads by a lumped measure is exact in total but, on 6-node triangles, a uniform flux has zero
        load at the corner nodes, so the corners read zero and a face looks spotted.  The consistent projection
        is smooth and still integrates to the sum of the loads.  None when the boundary is not triangulated."""
        tm = self._tri_mass(self.flux_boundaries if boundaries is None else boundaries)
        if tm is None:
            return None
        nodes, conns, mats = tm
        n = len(nodes)

        def mv(x):
            y = np.zeros(n)
            for c, Me in zip(conns, mats):
                np.add.at(y, c.ravel(), np.einsum("eij,ej->ei", Me, x[c]).ravel())
            return y
        diag = np.zeros(n)
        for c, Me in zip(conns, mats):
            np.add.at(diag, c.ravel(), np.einsum("eii->ei", Me).ravel())
        rhs = np.nan_to_num(np.asarray(loads, float)[nodes])
        x = rhs / diag
        r = rhs - mv(x)
        z = r / diag
        p = z.copy()
        rz = r @ z
        tol = 1e-12 * max(np.linalg.norm(rhs), 1e-300)
        for _ in range(400):
            if np.linalg.norm(r) <= tol:
                break
            q = mv(p)
            alpha = rz / (p @ q)
            x += alpha * p
            r -= alpha * q
            z = r / diag
            rz, rz0 = r @ z, rz
            p = z + (rz / rz0) * p
        out = np.full(len(self.topo.nodes), np.nan)
        out[nodes] = x
        return out

    def boundary_weights(self, boundaries):
        """Consistent integration weights W_i = integral of N_i over *boundaries* (3D, triangulated), so that the
        integral of a nodal field is sum W_i v_i; None when the boundary is not triangulated."""
        tm = self._tri_mass(boundaries)
        if tm is None:
            return None
        nodes, conns, mats = tm
        W = np.zeros(len(nodes))
        for c, Me in zip(conns, mats):
            np.add.at(W, c.ravel(), Me.sum(axis=2).ravel())
        out = np.zeros(len(self.topo.nodes))
        out[nodes] = W
        return out

    def _tri_mass(self, boundaries):
        """(global node ids, element connectivities in local ids, element mass matrices) of the triangulated
        boundary elements on *boundaries*; None for other element shapes."""
        if not boundaries:
            return None
        g = self.boundary_grid()
        if not g.n_cells or "bnd" not in g.cell_data:
            return None
        keep = np.where(np.isin(np.asarray(g.cell_data["bnd"]), sorted(int(b) for b in boundaries)))[0]
        if not len(keep):
            return None
        g = g.extract_cells(keep)
        ids = np.asarray(g.point_data["vtkOriginalPointIds"]) if "vtkOriginalPointIds" in g.point_data else None
        cd = g.cells_dict
        if ids is None or set(int(t) for t in cd) - {5, 22}:
            return None                                  # quadrilaterals etc.: keep the lumped form
        P = np.asarray(self.topo.nodes, float)[ids] * self.scale
        a, b = 0.445948490915965, 0.091576213509771     # 6-point degree-4 rule on the reference triangle
        gp = np.array([[a, a], [1 - 2 * a, a], [a, 1 - 2 * a], [b, b], [1 - 2 * b, b], [b, 1 - 2 * b]])
        gw = np.array([0.223381589678011] * 3 + [0.109951743655322] * 3) / 2
        xi, et = gp[:, 0], gp[:, 1]
        l1, l2, l3 = 1 - xi - et, xi, et
        conns, mats = [], []
        for ct, conn in cd.items():
            if int(ct) == 22:
                N = np.array([l1 * (2 * l1 - 1), l2 * (2 * l2 - 1), l3 * (2 * l3 - 1), 4 * l1 * l2, 4 * l2 * l3,
                              4 * l3 * l1])
                dxi = np.array([1 - 4 * l1, 4 * l2 - 1, 0 * xi, 4 * (l1 - l2), 4 * l3, -4 * l3])
                det = np.array([1 - 4 * l1, 0 * xi, 4 * l3 - 1, -4 * l2, 4 * l2, 4 * (l1 - l3)])
            else:
                N = np.array([l1, l2, l3])
                dxi = np.array([-np.ones_like(xi), np.ones_like(xi), 0 * xi])
                det = np.array([-np.ones_like(xi), 0 * xi, np.ones_like(xi)])
            X = P[conn]                                                    # (ne, nn, 3)
            t1, t2 = np.einsum("enk,ng->egk", X, dxi), np.einsum("enk,ng->egk", X, det)
            jac = np.linalg.norm(np.cross(t1, t2), axis=2)                 # (ne, ng)
            mats.append(np.einsum("ig,jg,eg->eij", N, N, jac * gw))
            conns.append(conn)
        used = np.unique(np.concatenate([c.ravel() for c in conns]))
        loc = np.full(len(P), -1)
        loc[used] = np.arange(len(used))
        conns = [loc[c] for c in conns]
        return ids[used], conns, mats

    def load_scale(self, src: str, arr: dict) -> float:
        """Factor that makes Elmer's axisymmetric nodal loads per radian.

        Elmer 9.0 and the classic assembly integrate with r dr dz (loads per radian); the vectorized axisymmetric
        assembly of later builds returns loads for the full revolution.  The two differ by 2 pi, so compare the
        loads on the reaction boundaries with the solver's own flux through them, per radian (HRZ measure x r);
        an element-gradient flux is within ~10 % even at singular edges, far from a factor 6.3."""
        if not (self.sdim == 2 and self.meta.get("axi")) or not src.endswith(" loads"):
            return 1.0
        memo = self.__dict__.setdefault("_lscale", {})
        if src in memo:
            return memo[src]
        scale = 1.0
        F, L = arr.get(src[: -len(" loads")] + " flux"), arr.get(src)
        if F is not None and L is not None and self.reaction_boundaries(src):
            A = self._reaction_measure(src)
            on = A > 0
            est = float(np.sum(np.linalg.norm(np.atleast_2d(F.T).T, axis=1)[on] * A[on]))
            got = float(np.sum(np.abs(L if L.ndim == 1 else L[:, 0])[on]))
            if est > 0 and got / est > math.sqrt(2 * math.pi):
                scale = 1 / (2 * math.pi)
        memo[src] = scale
        return scale

    def boundary_lumped(self, boundaries=None, r_weight=True):
        """Lumped boundary measure per node (HRZ), with the r weight on axisymmetric models -- the measure that
        turns Elmer's nodal reaction loads into a boundary flux density.  Zero on interior nodes.

        *boundaries*: only these boundaries (the quadrature for integrating a reaction flux over a selection);
        default: the boundaries carrying a reaction."""
        if boundaries is None and r_weight and getattr(self, "_blump", None) is not None:
            return self._blump
        g = self.boundary_grid()
        P = np.asarray(self.topo.nodes, float) * self.scale
        A = np.zeros(len(P))
        axi = self.sdim == 2 and self.meta.get("axi") and r_weight
        only = self.flux_boundaries if boundaries is None else set(int(b) for b in boundaries)
        if only and g.n_cells and "bnd" in g.cell_data:                       # only boundaries carrying a reaction,
            keep = np.where(np.isin(np.asarray(g.cell_data["bnd"]), sorted(only)))[0]
            g = g.extract_cells(keep) if len(keep) else g                     # so corners are not diluted
            if "vtkOriginalPointIds" in g.point_data:
                P = P[np.asarray(g.point_data["vtkOriginalPointIds"])]
        ids = np.asarray(g.point_data["vtkOriginalPointIds"]) if "vtkOriginalPointIds" in g.point_data else None
        for ct, conn in (g.cells_dict.items() if g.n_cells else []):
            fr = HRZ.get(int(ct))
            if fr is None or conn.shape[1] != len(fr):
                continue
            X = P[conn]
            if ct in (3, 21):                       # line (end, end[, mid])
                meas = np.linalg.norm(X[:, 1] - X[:, 0], axis=1) if ct == 3 else \
                    np.linalg.norm(X[:, 2] - X[:, 0], axis=1) + np.linalg.norm(X[:, 1] - X[:, 2], axis=1)
            elif ct in (5, 22):                     # triangle: area from the corners
                meas = 0.5 * np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1)
            else:                                   # quadrilateral: two triangles over the corners
                meas = 0.5 * (np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1)
                              + np.linalg.norm(np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]), axis=1))
            if axi and ct in (3, 21):               # HRZ of the r-weighted mass: positive on the axis too
                w = _axi_line_hrz(X)
            else:
                w = fr[None, :] * meas[:, None]
                if axi:
                    w = w * np.abs(P[conn, 0])
            np.add.at(A, (ids[conn] if ids is not None else conn).ravel(), w.ravel())
        if boundaries is None and r_weight:
            self._blump = A
        return A
    params: dict = {}
    variables: dict = {}

    def _expand(self, expr: str) -> str:
        s = str(expr)
        for _ in range(8):
            changed = False
            for nm, ex in self.variables.items():
                new = re.sub(rf"(?<![\w.]){re.escape(nm)}(?![\w(])", f"({ex})", s)
                if new != s:
                    s, changed = new, True
            if not changed:
                break
        return s

    def _operator_funcs(self):
        def make(kind, level, ents):
            def op(arr):
                arr = np.asarray(np.real(arr), float)
                if arr.ndim == 0:
                    arr = np.full(len(self.topo.nodes), float(arr))
                if level == "point":       # COMSOL: integrating over points sums the point values
                    idx = [self.topo.point_nodes[e] for e in (ents or self.topo.point_nodes) if e in self.topo.point_nodes]
                    if not idx:
                        return float("nan")
                    v = arr[idx]
                    return float({"integration": np.sum, "average": np.mean, "maximum": np.max,
                                  "minimum": np.min}[kind](v))
                if kind in ("maximum", "minimum"):
                    sel = self._node_mask(level, ents)
                    v = arr[sel] if sel is not None else arr
                    return float(np.nanmax(v) if kind == "maximum" else np.nanmin(v))
                return self._integrate_values(arr, level, ents, average=(kind == "average"))
            return op
        return {nm: make(k, lv, ents) for nm, (k, lv, ents) in self.operators.items()}

    def _node_mask(self, level, ents):
        if ents is None:
            return None
        g = self.bulk_grid() if level == "domain" else self.boundary_grid()
        idname = "dom" if level == "domain" else "bnd"
        cells = np.where(np.isin(g.cell_data[idname], list(ents)))[0]
        if not len(cells):
            return np.zeros(len(self.topo.nodes), bool)
        sub = g.extract_cells(cells)
        mask = np.zeros(len(self.topo.nodes), bool)
        mask[np.asarray(sub.point_data["vtkOriginalPointIds"])] = True
        return mask

    comp_tag: str = ""
    comp_tags: tuple = ()

    def _own(self, expr) -> str:
        """Results of this component may carry its prefix (comp1.T); another component's are refused by name."""
        s = str(expr)
        if self.comp_tag:
            s = re.sub(rf"(?<![\w.]){re.escape(self.comp_tag)}\.(?=[A-Za-z_])", "", s)
        for m in re.finditer(r"(?<![\w.])(comp\w*)\.(?=[A-Za-z_])", s):
            if m.group(1) in self.comp_tags:
                raise units.ExprError(f"'{expr}' refers to {m.group(1)}, another component: use a dataset of "
                                      f"{m.group(1)} (its Solution dataset)")
        return s

    def _domain_operators(self, e: str, i: int) -> tuple[str, dict]:
        """The domain operators of *e* (expanded, dotted) worked out domain by domain, as integrate() and maxmin()
        do: *e* with each call replaced by a name, and the values of those names."""
        ops = {nm: (k, ents) for nm, (k, lv, ents) in self.operators.items() if lv == "domain"}
        vals: dict = {}
        if not ops:
            return e, vals
        pat = re.compile(r"(?<![\w.])(" + "|".join(re.escape(nm) for nm in sorted(ops, key=len, reverse=True))
                         + r")\s*\(")
        out, pos = [], 0
        while True:
            m = pat.search(e, pos)
            if not m:
                break
            depth, j = 1, m.end()
            while j < len(e) and depth:
                depth += {"(": 1, ")": -1}.get(e[j], 0)
                j += 1
            if depth:                                  # unbalanced: the parser reports it
                break
            kind, ents = ops[m.group(1)]
            arg, key = e[m.end():j - 1], f"opvalue{len(vals)}_"
            if kind in ("maximum", "minimum"):
                vals[key] = self.maxmin(arg, i, "domain", ents)[0 if kind == "maximum" else 1]
            else:
                vals[key] = self.integrate(arg, i, "domain", ents, average=(kind == "average"))
            out.append(e[pos:m.start()] + key)
            pos = j
        return "".join(out) + e[pos:], vals

    def _side_operators(self, e: str, i: int) -> tuple[str, dict]:
        """Evaluate COMSOL-style side(dom, expr), up(expr), and down(expr) interface operators.

        - side(dom, expr): evaluates *expr* using domain *dom*'s per-body values on domain *dom*'s nodes (0 elsewhere).
        - down(expr) / up(expr): across an interface shared by two or more domains, down() takes the lower-numbered
          adjacent domain's side and up() takes the higher-numbered adjacent domain's side (matching COMSOL's upside /
          downside disambiguation for thin layers and discontinuous fluxes).
        """
        vals: dict = {}
        pat = re.compile(r"(?<![\w.])(up|down|side)\s*\(")
        if not pat.search(e):
            return e, vals
        doms = sorted(int(d) for d in self.topo.bulk)
        out, pos = [], 0
        while True:
            m = pat.search(e, pos)
            if not m:
                break
            depth, j = 1, m.end()
            while j < len(e) and depth:
                depth += {"(": 1, ")": -1}.get(e[j], 0)
                j += 1
            if depth:
                break
            op = m.group(1)
            raw_arg = e[m.end():j - 1]
            key = f"sideop{len(vals)}_"
            n = len(self.topo.nodes)
            if op == "side":
                # split top-level comma: side(domain_id, expr)
                cdepth, split_at = 0, -1
                for idx, ch in enumerate(raw_arg):
                    if ch == "," and cdepth == 0:
                        split_at = idx
                        break
                    cdepth += {"(": 1, ")": -1}.get(ch, 0)
                if split_at < 0:
                    raise units.ExprError("side() requires two arguments: side(domain, expr)")
                dom_id = int(round(float(units.evaluate(raw_arg[:split_at], self.params))))
                inner = raw_arg[split_at + 1:].strip()
                arr = np.zeros(n, dtype=float)
                if dom_id in self.topo.bulk:
                    mask = self._node_mask("domain", [dom_id])
                    ev = self.evaluate(inner, i, side=dom_id)
                    if mask is not None:
                        arr[mask] = ev[mask]
                vals[key] = arr
            else:
                arr = np.zeros(n, dtype=float)
                seen = np.zeros(n, dtype=bool)
                order = doms if op == "down" else list(reversed(doms))
                for d in order:
                    mask = self._node_mask("domain", [d])
                    if mask is None:
                        continue
                    take = mask & ~seen
                    if not np.any(take):
                        continue
                    ev = self.evaluate(raw_arg, i, side=d)
                    arr[take] = ev[take]
                    seen |= take
                vals[key] = arr
            out.append(e[pos:m.start()] + key)
            pos = j
        return "".join(out) + e[pos:], vals

    def evaluate(self, expr: str, i: int | None = None, side: int | None = None) -> np.ndarray:
        """*expr* on the nodes.  *side*: a domain number; fields that jump at material interfaces then hold that
        domain's values at its nodes (see sides()), which is what an integral over the domain needs."""
        i = self.frame_index(i)
        fp = self.meta.get("frame_params") or []
        fparams = fp[i] if 0 <= i < len(fp) else {}
        names = {**self.params, **fparams, **self.names(i, side)}
        e = _dotted(self._expand(self._own(expr)))
        if side is None:
            e, svals = self._side_operators(e, i)
            names.update(svals)
        if self.sides(i):
            e, vals = self._domain_operators(e, i)
            names.update(vals)
        v = units.evaluate(e, names, {**self.user_funcs, **self._operator_funcs()})
        v = np.asarray(np.real(v), dtype=float)
        if v.ndim == 0:
            v = np.full(len(self.topo.nodes), float(v))
        return v

    def evaluate_vector(self, expr: str, i: int | None = None) -> np.ndarray:
        i = self.frame_index(i)
        names = self.names(i)
        e = _dotted(self._own(expr).strip())
        # allow "u,v,w" component lists or a vector alias
        parts = [p for p in re.split(r"\s*,\s*", e) if p]
        if len(parts) >= 2:
            comps = [self.evaluate(p, i) for p in parts[:3]]          # scalars broadcast to nodes
            while len(comps) < 3:
                comps.append(np.zeros_like(comps[0]))
            return np.column_stack(comps)
        aliases = {"disp": "solid_u_vec", "u": "solid_u_vec", "spf_U": "spf_u_vec", "U": "spf_u_vec",
                   "E": "es_E", "J": "ec_J", "B": "mf_B", "tflux": "ht_tflux"}
        key = aliases.get(e, e)
        if key in names and np.ndim(names[key]) == 2:
            v = names[key]
            if v.shape[1] == 2:
                v = np.column_stack([v, np.zeros(len(v))])
            return np.asarray(v, float)
        for cand in (f"{e}_vec", e.replace(" ", "_")):
            if cand in names and np.ndim(names[cand]) == 2:
                return np.asarray(names[cand], float)
        raise units.ExprError(f"'{expr}' is not a vector quantity")

    def describe(self, expr: str):
        """(label, SI unit) for an expression if it is a catalog variable."""
        e = SHORT.get(expr.strip(), expr.strip())
        m_op = re.fullmatch(r"(real|imag|abs|arg)\(\s*([^()]+?)\s*\)", e)
        if m_op:
            op, inner = m_op.group(1), m_op.group(2)
            lbl, unit = self.describe(inner)
            return f"{op}({lbl})", ("rad" if op == "arg" else unit)
        if e in ("x", "y", "z", "r"):
            return f"{e}-coordinate", "m"
        for name, _src, label, unit2d, unit_axi, _turn in SCALARS:       # first: the catalog lists them with one unit
            if name == e or name.replace(".", "_") == e:
                return label, unit_axi if self.meta.get("axi") else unit2d
        if self.frames:
            for name, label, unit, _val in self._circuit_scalars(self.frame_index("last")):
                if name == e or name.replace(".", "_") == e:
                    return label, unit
        for alias, src, comp, label, unit, kind in self.catalog:
            if alias == e or alias.replace(".", "_") == e:
                return label, unit
        from .acoustics import EFC_LABELS, EFC_NAME, INCIDENT_LABELS
        m = EFC_NAME.fullmatch(e)
        if m:
            for name, label, unit in EFC_LABELS:
                if m.group(2) in (name, name.replace("pext", "p_ext")):
                    return label, unit
        for alias, label, unit in INCIDENT_LABELS:
            if alias == e:
                return label, unit
        return expr, ""

    # -- grids
    def bulk_grid(self):
        if self._bulk is None:
            self._bulk = self.topo.bulk_grid()
        return self._bulk

    def boundary_grid(self):
        if self._bnd is None:
            self._bnd = self.topo.boundary_grid()
        return self._bnd

    # -- derived values
    def _exact(self, expr, level, entities, kind) -> list[dict] | None:
        """What the solver itself computed for *expr* on these entities, from its solution and not from the drawn
        values (meta "exact": integrals and extremes of the pdae-asymp backend); None unless all of them are there."""
        table = self.meta.get("exact")
        if not table:
            return None
        e = SHORT.get(str(expr).strip(), str(expr).strip())
        have = {int(q["entity"]): q for q in table if q["kind"] == kind and q["level"] == level and q["expr"] == e}
        want = [int(k) for k in (sorted(self.topo.bulk if level == "domain" else self.topo.bnd) if entities is None else entities)]
        return [have[k] for k in dict.fromkeys(want)] if want and all(k in have for k in want) else None

    def integrate(self, expr, i, level="domain", entities=None, average=False, revolved=False):
        """Integral (or average) of *expr* over domains or boundaries.

        *revolved*: on a 2D axisymmetric model, integrate in the revolved geometry (weight 2 pi r), as COMSOL's
        "Compute integral in revolved geometry"; ignored on other models.  Off: the r-z plane measure."""
        rev = bool(revolved) and self.sdim == 2 and bool(self.meta.get("axi"))
        fi = self.frame_index(i)
        known = None if average else self._exact(expr, level, entities, "revolved" if rev else "integral")
        if known is not None:
            return float(sum(q["value"] for q in known))
        if level == "domain" and self.sides(fi):
            # each domain with its own side of the fields that jump at the interfaces between them
            doms = [int(d) for d in (sorted(self.topo.bulk) if entities is None else entities) if int(d) in self.topo.bulk]
            if not doms:
                return float("nan")
            parts = [self._integral(self.evaluate(expr, fi, side=d), "domain", [d], rev) for d in doms]
            tot, size = sum(t for t, _s in parts), sum(s_ for _t, s_ in parts)
            return (tot / size if size else float("nan")) if average else tot
        vals = self.evaluate(expr, i)
        if level == "boundary" and self._bflux(expr):
            # a flux density reconstructed from nodal reaction loads: integrate with the lumped (HRZ) weights that
            # reconstructed it, so integrals over boundary subsets add up to the electrode current exactly (the
            # quadratic shape functions would drop the corner loads -- a corner of a 6-node triangle integrates
            # to zero)
            ents = entities if entities is not None else sorted(int(b) for b in np.unique(self.topo.bnd))
            W = self.boundary_weights(ents) if self.sdim == 3 else None
            if W is not None:                      # 3D: j is the consistent projection, so integrate it consistently
                tot = float(np.sum(W * np.nan_to_num(vals)))
                return tot / float(W.sum()) if average else tot
            A = self.boundary_lumped(ents, r_weight=rev)
            on = (A > 0) & np.isfinite(vals)
            tot = float(np.sum(vals[on] * A[on]))
            if average:
                return tot / float(A.sum())
            return tot * 2 * math.pi if rev else tot
        return self._integrate_values(vals, level, entities, average, revolved=rev)

    def _integrate_values(self, vals, level="domain", entities=None, average=False, revolved=False):
        tot, size = self._integral(vals, level, entities, revolved)
        if average:
            return tot / size if size else float("nan")
        return tot

    def _integral(self, vals, level="domain", entities=None, revolved=False) -> tuple[float, float]:
        """(integral of the nodal values, measure) over the entities."""
        nan = float("nan")
        g = self.bulk_grid() if level == "domain" else self.boundary_grid()
        idname = "dom" if level == "domain" else "bnd"
        if g.n_cells == 0:
            return nan, nan
        g = g.copy()
        g.points = self.topo.nodes * self.scale
        if revolved:                                  # 2D axisymmetric, revolved geometry: weight 2 pi r
            w = 2 * math.pi * np.abs(np.asarray(g.points, float)[:, 0])
            g.point_data["f"] = vals * w
            g.point_data["w"] = w
        else:
            g.point_data["f"] = vals
        if entities is not None:
            mask = np.isin(g.cell_data[idname], list(entities))
            if not mask.any():
                return nan, nan
            g = g.extract_cells(np.where(mask)[0])
        r = _split_quadratic_edges(g).integrate_data()
        tot = float(r.point_data["f"][0])
        if revolved:                                  # the revolved volume / surface area
            size = float(r.point_data["w"][0])
        else:
            dim = self.sdim if level == "domain" else self.sdim - 1
            size_key = {3: "Volume", 2: "Area", 1: "Length"}.get(dim, "Volume")
            size = float(r.cell_data[size_key][0]) if size_key in r.cell_data else nan
        return tot, size

    def maxmin(self, expr, i, level="domain", entities=None):
        r = self.maxmin_locations(expr, i, level, entities)
        return r["max"], r["min"]

    def maxmin_locations(self, expr, i, level="domain", entities=None):
        """Max/min values and the coordinates (SI) where they occur, like COMSOL's Max/Min evaluation."""
        fi = self.frame_index(i)
        known = self._exact(expr, level, entities, "extremes")
        if known is not None:
            low, high = min(known, key=lambda q: q["min"]), max(known, key=lambda q: q["max"])
            return {"max": high["max"], "min": low["min"], "xmax": list(high["xmax"]), "xmin": list(low["xmin"])}
        if level == "domain" and self.sides(fi):
            # each domain with its own side of the fields that jump at the interfaces between them
            P = self.topo.nodes * self.scale
            nan = float("nan")
            best = {"max": nan, "min": nan, "xmax": [nan] * 3, "xmin": [nan] * 3}
            for d in (sorted(self.topo.bulk) if entities is None else entities):
                mask = self._node_mask("domain", [int(d)])
                vals = self.evaluate(expr, fi, side=int(d))
                idx = np.where(mask & np.isfinite(vals))[0]
                if not len(idx):
                    continue
                for key, pick, better in (("max", np.argmax, np.greater), ("min", np.argmin, np.less)):
                    k = idx[pick(vals[idx])]
                    if math.isnan(best[key]) or better(vals[k], best[key]):
                        best[key], best["x" + key] = float(vals[k]), P[k].tolist()
            return best
        vals = self.evaluate(expr, i)
        mask = self._node_mask(level, entities)
        if mask is None:
            mask = np.zeros(len(vals), bool)
            g = self.bulk_grid() if level == "domain" else self.boundary_grid()
            if g.n_cells:
                mask[np.unique(np.asarray(g.extract_cells(np.arange(g.n_cells)).point_data["vtkOriginalPointIds"]))] = True
            else:
                mask[:] = True
        idx = np.where(mask & np.isfinite(vals))[0]
        if not len(idx):
            nan = float("nan")
            return {"max": nan, "min": nan, "xmax": [nan] * 3, "xmin": [nan] * 3}
        imax = idx[np.argmax(vals[idx])]
        imin = idx[np.argmin(vals[idx])]
        P = self.topo.nodes * self.scale
        return {"max": float(vals[imax]), "min": float(vals[imin]), "xmax": P[imax].tolist(), "xmin": P[imin].tolist()}

    def point_eval(self, expr, i, points):
        vals = self.evaluate(expr, i)
        g = self.bulk_grid().copy()
        g.point_data["f"] = vals
        P = np.atleast_2d(np.asarray(points, float)) / self.scale
        if P.shape[1] == 2:
            P = np.column_stack([P, np.zeros(len(P))])
        out = _probe(g, P)
        bad = np.where(np.isnan(out))[0]
        if len(bad) and np.any(np.isnan(vals)) and np.any(np.isfinite(vals)):
            out[bad] = _probe_boundary(self.boundary_grid(), vals, P[bad])
        return out

    def line_eval(self, expr, i, p0, p1, n=200):
        vals = self.evaluate(expr, i)
        g = self.bulk_grid().copy()
        g.point_data["f"] = vals
        a = np.array(p0, float) / self.scale        # SI in, geometry units internally
        b = np.array(p1, float) / self.scale
        if len(a) == 2:
            a, b = np.append(a, 0), np.append(b, 0)
        pts = a + np.linspace(0, 1, n + 1)[:, None] * (b - a)
        f = _probe(g, pts)
        bad = np.where(np.isnan(f))[0]
        if len(bad) and np.any(np.isnan(vals)) and np.any(np.isfinite(vals)):
            f[bad] = _probe_boundary(self.boundary_grid(), vals, pts[bad])
        s = np.linalg.norm(pts - pts[0], axis=1) * self.scale
        return s, pts * self.scale, f


def _probe(g, P):
    """Interpolate point data 'f' of grid *g* at points *P* (NaN outside).

    VTK's probe can miss points lying on edges of curved quadratic cells; those are retried on the
    linearised grid (same nodes, corner-node interpolation), which always agrees on the containing cell.
    """
    import pyvista as pv
    s = pv.PolyData(P).sample(g)
    ok = np.asarray(s.point_data.get("vtkValidPointMask", np.ones(len(P))), bool)
    out = np.asarray(s.point_data["f"], float).copy()
    if not ok.all() and hasattr(g, "linear_copy"):
        bad = np.where(~ok)[0]
        s2 = pv.PolyData(P[bad]).sample(g.linear_copy())
        ok2 = np.asarray(s2.point_data.get("vtkValidPointMask", np.ones(len(bad))), bool)
        out[bad] = np.where(ok2, np.asarray(s2.point_data["f"], float), np.nan)
    elif not ok.all():
        out[~ok] = np.nan
    bad = np.where(np.isnan(out))[0]
    if len(bad) and "f" in g.point_data and g.n_points:     # a point exactly on a mesh vertex (corner, rim)
        X = np.asarray(g.points)
        tol = 1e-9 * (float(np.linalg.norm(np.ptp(X, axis=0))) or 1.0)
        for j in bad:
            d = np.linalg.norm(X - P[j], axis=1)
            k = int(np.argmin(d))
            if d[k] <= tol:
                out[j] = float(np.asarray(g.point_data["f"])[k])
    return out


def _probe_boundary(bg, vals: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Interpolate a boundary-only nodal field (NaN in the interior) at points *pts* lying on finite boundary cells.

    Bulk-cell probing yields NaN on wall edges whenever the opposite interior vertex is NaN (0 * NaN = NaN).
    Points off the finite boundary cells remain NaN.
    """
    out = np.full(len(pts), np.nan, dtype=float)
    if bg is None or not getattr(bg, "n_cells", 0) or not len(pts):
        return out
    X = np.asarray(bg.points, float)
    span = float(np.linalg.norm(np.ptp(X, axis=0))) or 1.0
    tol = 1e-5 * span
    cd = getattr(bg, "cells_dict", None) or {}
    segs = []
    tris = []
    for ct, conn in cd.items():
        ct = int(ct)
        c = np.asarray(conn, dtype=np.int64)
        if ct == 3:
            segs.append(c)
        elif ct == 21:
            segs.append(c[:, [0, 2]])
            segs.append(c[:, [2, 1]])
        elif ct in (5, 22):
            tris.append(c[:, :3])
        elif ct in (9, 23, 28):
            tris.append(c[:, [0, 1, 2]])
            tris.append(c[:, [0, 2, 3]])
    if segs:
        S = np.vstack(segs)
        ok = np.isfinite(vals[S[:, 0]]) & np.isfinite(vals[S[:, 1]])
        S = S[ok]
        if len(S):
            A, B = X[S[:, 0]], X[S[:, 1]]
            AB = B - A
            L2 = np.sum(AB * AB, axis=1)
            for j, q in enumerate(pts):
                t = np.clip(np.sum((q - A) * AB, axis=1) / np.where(L2 > 0, L2, 1.0), 0.0, 1.0)
                proj = A + t[:, None] * AB
                d = np.linalg.norm(proj - q, axis=1)
                k = int(np.argmin(d))
                if d[k] <= tol:
                    out[j] = float((1.0 - t[k]) * vals[S[k, 0]] + t[k] * vals[S[k, 1]])
    if tris and np.any(np.isnan(out)):
        T = np.vstack(tris)
        ok = np.isfinite(vals[T[:, 0]]) & np.isfinite(vals[T[:, 1]]) & np.isfinite(vals[T[:, 2]])
        T = T[ok]
        if len(T):
            A, B, C = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
            v0, v1 = B - A, C - A
            d00 = np.sum(v0 * v0, axis=1)
            d01 = np.sum(v0 * v1, axis=1)
            d11 = np.sum(v1 * v1, axis=1)
            denom = d00 * d11 - d01 * d01
            valid = denom > 0
            A, B, C, v0, v1 = A[valid], B[valid], C[valid], v0[valid], v1[valid]
            d00, d01, d11, denom, T = d00[valid], d01[valid], d11[valid], denom[valid], T[valid]
            if len(T):
                for j in np.where(np.isnan(out))[0]:
                    q = pts[j]
                    v2 = q - A
                    d20 = np.sum(v2 * v0, axis=1)
                    d21 = np.sum(v2 * v1, axis=1)
                    u = (d11 * d20 - d01 * d21) / denom
                    v = (d00 * d21 - d01 * d20) / denom
                    w = 1.0 - u - v
                    inside = (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
                    if not np.any(inside):
                        continue
                    idx = np.where(inside)[0]
                    proj = w[idx, None] * A[idx] + u[idx, None] * B[idx] + v[idx, None] * C[idx]
                    d = np.linalg.norm(proj - q, axis=1)
                    m = int(np.argmin(d))
                    if d[m] <= tol:
                        k = idx[m]
                        out[j] = float(w[k] * vals[T[k, 0]] + u[k] * vals[T[k, 1]] + v[k] * vals[T[k, 2]])
    return out


def turbulence_yplus_stats(sol: Solution, i: int | None = None, low: float = 30.0, high: float = 300.0) -> dict | None:
    """Measure-weighted wall y+ summary on wall boundary elements: low_share, high_share, out_share, ymin, ymax, yavg.

    Returns None when the solution has no wall y+ field or no finite wall elements.
    """
    fi = sol.frame_index(i)
    if fi < 0:
        return None
    yp = sol.arrays(fi).get("wall yplus")
    if yp is None:
        return None
    yp = np.asarray(yp, float)
    bg = sol.boundary_grid()
    if bg is None or not bg.n_cells:
        return None
    P = np.asarray(sol.topo.nodes, float) * sol.scale
    axi = sol.sdim == 2 and bool(sol.meta.get("axi"))
    total = low_m = high_m = y_sum = 0.0
    ymin, ymax = float("inf"), float("-inf")
    for ct, conn in (bg.cells_dict.items() if bg.n_cells else []):
        ct = int(ct)
        c = np.asarray(conn, dtype=np.int64)
        vals = yp[c]
        ok = np.all(np.isfinite(vals), axis=1)
        if not np.any(ok):
            continue
        c, vals = c[ok], vals[ok]
        X = P[c]
        if ct == 3:
            meas = np.linalg.norm(X[:, 1] - X[:, 0], axis=1)
            if axi:
                meas = meas * 2.0 * math.pi * np.abs(0.5 * (X[:, 0, 0] + X[:, 1, 0]))
        elif ct == 21:
            meas = np.linalg.norm(X[:, 2] - X[:, 0], axis=1) + np.linalg.norm(X[:, 1] - X[:, 2], axis=1)
            if axi:
                meas = meas * 2.0 * math.pi * np.abs((X[:, 0, 0] + X[:, 1, 0] + 4.0 * X[:, 2, 0]) / 6.0)
        elif ct in (5, 22):
            meas = 0.5 * np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1)
        elif ct in (9, 23, 28):
            meas = 0.5 * (np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1)
                          + np.linalg.norm(np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]), axis=1))
        else:
            continue
        mean_yp = np.mean(vals, axis=1)
        total += float(np.sum(meas))
        low_m += float(np.sum(meas[mean_yp < low]))
        high_m += float(np.sum(meas[mean_yp > high]))
        y_sum += float(np.sum(meas * mean_yp))
        ymin = min(ymin, float(np.min(vals)))
        ymax = max(ymax, float(np.max(vals)))
    if total <= 0.0:
        return None
    return {
        "total": total,
        "low_share": low_m / total,
        "high_share": high_m / total,
        "out_share": (low_m + high_m) / total,
        "ymin": ymin,
        "ymax": ymax,
        "yavg": y_sum / total,
    }


def turbulence_yplus_warning(sol: Solution, i: int | None = None, low: float = 30.0, high: float = 300.0,
                             min_share: float = 0.05) -> str | None:
    """Warning text for Messages when wall y+ leaves [low, high] on at least *min_share* of the wall.

    The default 5% threshold ignores isolated inlet/outlet corner elements (about 1.5% on a typical converged
    channel) while still warning whenever a meaningful share of the wall leaves the wall-function range.
    """
    st = turbulence_yplus_stats(sol, i, low=low, high=high)
    if st is None or st["out_share"] < min_share:
        return None
    parts = []
    if st["low_share"] > 0.0:
        parts.append(f"{100.0 * st['low_share']:.1f}% below {low:g}")
    if st["high_share"] > 0.0:
        parts.append(f"{100.0 * st['high_share']:.1f}% above {high:g}")
    backend = str((sol.meta.get("turbulence") or {}).get("backend") or sol.meta.get("backend", "elmer")).lower()
    if backend == "openfoam":
        if st["low_share"] > 0.0 and st["high_share"] > 0.0:
            action = "adjust the near-wall mesh spacing (coarsen where y+ < 30, refine where y+ > 300)"
        elif st["low_share"] > 0.0:
            action = "coarsen the near-wall mesh (increase the first-cell distance from the wall)"
        else:
            action = "refine the near-wall mesh (decrease the first-cell distance from the wall)"
    else:
        if st["low_share"] > 0.0 and st["high_share"] > 0.0:
            action = ("adjust Wall distance (delta_w) on the Wall boundary "
                      "(increase where y+ < 30, decrease where y+ > 300)")
        elif st["low_share"] > 0.0:
            action = "increase Wall distance (delta_w) on the Wall boundary"
        else:
            action = "decrease Wall distance (delta_w) on the Wall boundary"
    return (f"Wall y+ leaves the wall-function range ({low:g} to {high:g}) on {100.0 * st['out_share']:.1f}% "
            f"of the wall ({', '.join(parts)}; range {st['ymin']:.3g} to {st['ymax']:.3g}): {action}.")


def turbulence_reset_warning(sol: Solution, min_share: float = 0.01) -> str | None:
    """Warning text when Elmer had to reset k and epsilon (or omega) on at least *min_share* of the nodes.

    A mapped channel and one with Boundary Layers have 0 to 0.15 % and the right friction.  Free triangles up to the
    wall have 7 to 11 %: k-epsilon may converge on them, but the turbulent viscosity is several times too large and the
    friction changes with the damping (+5 to +19 % in one channel), so the result has to say that it is not reliable."""
    share = sol.turbulence_reset_share
    if share < min_share:
        return None
    second = "omega" if (sol.meta.get("turbulence") or {}).get("model") == "k_omega_sst" else "epsilon"
    return (f"The turbulence result is not reliable on this mesh: the solve gave negative k or {second} on "
            f"{100.0 * share:.1f}% of the nodes, and Elmer reset them. The turbulent viscosity and the wall friction "
            "can be wrong by a large factor. Add Boundary Layers on the walls to the mesh, with a first layer of about the "
            "Wall distance (delta_w), use the k-omega SST model where the flow turns or separates, or use the OpenFOAM "
            "backend.")


def _split_quadratic_edges(g):
    """*g* with each quadratic edge (end, end, mid) split into two linear lines through its mid node.

    VTK 9.7's integrate_data skips 3-node 1D cells ("Odd number of points"), so line integrals on 2D models came
    out zero; the halves integrate like VTK's own subdivision of quadratic triangles and quads."""
    cd = getattr(g, "cells_dict", None)
    if not cd or 21 not in cd:
        return g
    import pyvista as pv
    e = np.asarray(cd[21])
    cells = {int(ct): np.asarray(c) for ct, c in cd.items() if int(ct) not in (3, 21)}
    lines = np.vstack([e[:, [0, 2]], e[:, [2, 1]]])
    cells[3] = np.vstack([np.asarray(cd[3]), lines]) if 3 in cd else lines
    out = pv.UnstructuredGrid(cells, np.asarray(g.points))
    for k in g.point_data.keys():
        out.point_data[k] = np.asarray(g.point_data[k])
    return out


def unit_edge_integral() -> float:
    """1 integrated over a quadratic edge of length 1, the way of a Line Integration: 1.0 (the package's self-test)."""
    import pyvista as pv
    g = pv.UnstructuredGrid({21: np.array([[0, 1, 2]])}, np.array([[0.0, 0, 0], [1, 0, 0], [0.5, 0, 0]]))
    g.point_data["f"] = np.ones(3)
    return float(_split_quadratic_edges(g).integrate_data().point_data["f"][0])


# interface prefixes: tds.tflux, and a second instance's tds1.tflux
_DOTTED = re.compile(r"\b((?:ht|solid|plate|es|ec|mf|cir|spf|acpr|tds|pde|cd|tcd)\d*)((?:\.\w+)+)")


# VTK cell type -> dimension of the cell
_VTK_DIM = {1: 0, 3: 1, 21: 1, 5: 2, 9: 2, 22: 2, 23: 2, 28: 2,
            10: 3, 12: 3, 13: 3, 14: 3, 24: 3, 25: 3, 26: 3, 27: 3, 29: 3}


def _match_points(P, Q) -> np.ndarray:
    """For each row of *P* the index of the same point in *Q* (-1: not there), by coordinates."""
    P, Q = np.atleast_2d(np.asarray(P, float)), np.atleast_2d(np.asarray(Q, float))
    idx = np.full(len(P), -1, dtype=np.int64)
    if not len(P) or not len(Q):
        return idx
    span = float(np.ptp(np.vstack([P, Q]), axis=0).max()) or 1.0
    keys = np.round(np.vstack([Q, P]) / span * 1e7).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    first = np.full(len(uniq), -1, dtype=np.int64)
    first[inv[:len(Q)]] = np.arange(len(Q))
    idx[:] = first[inv[len(Q):]]
    for k in np.where(idx < 0)[0]:           # a coordinate on a rounding edge: the nearest point, if it coincides
        d = np.linalg.norm(Q - P[k], axis=1)
        j = int(np.argmin(d))
        if d[j] <= 1e-6 * span:
            idx[k] = j
    return idx


def _dotted(expr: str) -> str:
    return _DOTTED.sub(lambda m: m.group(1) + m.group(2).replace(".", "_"), expr)


def _hrz_fractions():
    """Lumped (HRZ) boundary mass fractions per VTK cell type: the share of a cell's measure each node carries.
    Dividing a nodal reaction (Loads) by this lumped measure gives the boundary flux density."""
    g = np.array([-0.861136311594053, -0.339981043584856, 0.339981043584856, 0.861136311594053])
    w = np.array([0.347854845137454, 0.652145154862546, 0.652145154862546, 0.347854845137454])
    X, Y = np.meshgrid(g, g, indexing="ij")
    W = np.outer(w, w)
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    mids = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    q8 = []
    for xi, yi in corners:
        q8.append(0.25 * (1 + X * xi) * (1 + Y * yi) * (X * xi + Y * yi - 1))
    for xi, yi in mids:
        q8.append(0.5 * (1 - X ** 2) * (1 + Y * yi) if xi == 0 else 0.5 * (1 + X * xi) * (1 - Y ** 2))
    d8 = np.array([np.sum(W * n * n) for n in q8])
    l3 = np.array([1 / 6, 1 / 6, 2 / 3])
    q9 = np.array([l3[a] * l3[b] for a, b in ((0, 0), (1, 0), (1, 1), (0, 1), (2, 0), (1, 2), (2, 1), (0, 2))] + [4 / 9])
    tri6 = np.array([6, 6, 6, 32, 32, 32], float)
    return {3: np.array([0.5, 0.5]), 21: l3, 5: np.full(3, 1 / 3), 22: tri6 / tri6.sum(),
            9: np.full(4, 0.25), 23: d8 / d8.sum(), 28: q9 / q9.sum()}


HRZ = _hrz_fractions()


def _axi_line_hrz(X):
    """Lumped r-weighted measure of 2-node or 3-node (end, end, mid) boundary lines, per cell and node: HRZ
    lumping of the boundary mass matrix with the axisymmetric weight r, w_k = M_kk / sum_j M_jj * int r dl with
    M_kk = int N_k^2 r dl.  Equals the HRZ fraction x length x r on lines of constant r; unlike that, it is positive
    on the axis node, whose reaction load int N_k r dl i is not zero when the flux varies along the line."""
    g, gw = np.polynomial.legendre.leggauss(4)
    xi, gw = 0.5 * (g + 1), 0.5 * gw
    if X.shape[1] == 2:
        N = np.array([1 - xi, xi])
        dN = np.array([np.full_like(xi, -1.0), np.ones_like(xi)])
    else:
        N = np.array([(1 - xi) * (1 - 2 * xi), xi * (2 * xi - 1), 4 * xi * (1 - xi)])
        dN = np.array([4 * xi - 3, 4 * xi - 1, 4 - 8 * xi])
    r = np.abs(X[:, :, 0] @ N)                                          # (cells, Gauss points)
    jac = np.linalg.norm(np.einsum("ckd,kg->cgd", X, dN), axis=2)
    rw = r * jac * gw
    M = rw @ (N ** 2).T                                                 # (cells, nodes)
    tot = M.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tot > 0, M / np.where(tot > 0, tot, 1.0) * rw.sum(axis=1, keepdims=True), 0.0)


def write_solution_meta(folder: str, meta: dict):
    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


def mode_shape_problems(folder: str, modes: int) -> list[str]:
    """What is wrong with the mode shapes of an eigenfrequency run that found `modes` eigenvalues; empty when every
    mode has a shape.

    Elmer writes mode N of a field as "<field> EigenMode<N>". When its solver holds no eigenvectors at the time of
    the output it writes the field under its own name, which is not a mode shape, and a plot of that looks like a result."""
    files = sorted(glob.glob(os.path.join(folder, "results", "case_t*.vtu")))
    files = files or sorted(glob.glob(os.path.join(folder, "results", "*.pvtu")))
    if not modes or not files:
        return []
    import pyvista as pv
    data = pv.read(files[-1]).point_data
    arrays = {k.lower(): np.asarray(data[k], dtype=float) for k in data.keys()}
    missing, empty = [], []
    for n in range(1, modes + 1):
        shapes = [a for k, a in arrays.items() if k.endswith(f" eigenmode{n}")]
        if not shapes:
            missing.append(n)
        elif not any(np.any(np.isfinite(a) & (a != 0)) for a in shapes):
            empty.append(n)
    name = os.path.basename(files[-1])
    listed = lambda ns: ", ".join(str(n) for n in ns)  # noqa: E731
    out = []
    if missing:
        out.append(f"{name} has no shape for mode {listed(missing)} of {modes}: plots of these "
                   f"modes show the plain field, not a mode shape. "
                   f"The file holds: {', '.join(sorted(data.keys())) or 'no arrays'}")
    if empty:
        out.append(f"the shape of mode {listed(empty)} of {modes} has no non-zero value in {name}: "
                   "plots of these modes show zeros")
    return out


def auto_scale_deformation(sol: Solution, vec: np.ndarray) -> float:
    """COMSOL-like automatic deformation scale: max displacement ~ 10 % of the geometry size."""
    P = sol.topo.nodes
    size = float(np.linalg.norm(P.max(axis=0) - P.min(axis=0))) or 1.0
    mx = float(np.nanmax(np.linalg.norm(vec, axis=1))) / sol.scale if len(vec) else 0.0
    if mx <= 0:
        return 1.0
    raw = 0.1 * size / mx
    exp = 10 ** math.floor(math.log10(raw))
    nice = max(m * exp for m in (1, 2, 5) if m * exp <= raw * 1.0001)
    return float(nice)
