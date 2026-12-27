"""Canonical Intermediate Representation (IR) for cross-transpiling Elmer Studio backend languages.

Hub-and-spoke topology:
    Source Text -> Language AST -> CanonicalModel (IR) -> Target AST -> Target Text

Any source construct that cannot be represented in the IR or in the chosen target language is recorded
explicitly in the returned `unsupported` tuple; nothing is dropped silently.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class IrParameter:
    name: str
    value: float | str
    unit: str = ""


@dataclass(frozen=True)
class IrMaterial:
    id: int
    name: str
    properties: dict[str, float | str] = field(default_factory=dict)


@dataclass(frozen=True)
class IrStructuredGrid:
    """Axis-aligned structured subcell layout (shared by ElmerGrid .grd, Gmsh .geo, OpenFOAM blockMeshDict)."""
    dim: int                                      # 2 or 3
    limits: tuple[tuple[float, ...], ...]         # per-axis strictly increasing coordinates
    divisions: tuple[tuple[int, ...], ...]        # per-axis cell counts per subcell interval
    materials_2d: tuple[tuple[int, ...], ...] = ()  # (ny, nx) rows top-to-bottom or empty
    element_type: str = "quad"                    # "quad" | "tri" | "hex" | "tet"
    order: int = 1


@dataclass(frozen=True)
class IrMesh:
    """Unstructured mesh (shared by Gmsh .msh, Elmer mesh.*, NASTRAN GRID/C*, OpenCourant /NODE)."""
    nodes: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    # elements: list of (eid, kind, region_id, node_ids) where kind in
    # {"line2", "tri3", "quad4", "tet4", "hex8", "wedge6", "pyr5", "tri6", "quad8", "quad9", "tet10"}
    elements: tuple[tuple[int, str, int, tuple[int, ...]], ...] = ()
    boundary_elements: tuple[tuple[int, str, int, tuple[int, ...]], ...] = ()
    physical_names: dict[tuple[int, int], str] = field(default_factory=dict)   # (dim, tag) -> name


@dataclass(frozen=True)
class IrBoundaryCondition:
    id: int
    name: str
    targets: tuple[int | str, ...] = ()
    kind: str = "generic"                         # "fixed" | "displacement" | "force" | "temperature" | "flux" | "potential" | "velocity" | "pressure" | "generic"
    values: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IrBody:
    id: int
    name: str
    material_id: int | None = None
    equation_id: int | None = None
    body_force_id: int | None = None
    initial_condition_id: int | None = None
    targets: tuple[int | str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IrStudy:
    kind: str = "stationary"                      # "stationary" | "transient" | "eigen" | "explicit" | "harmonic"
    physics: tuple[str, ...] = ()                 # "solid" | "heat" | "flow" | "electrostatics" | "current" | "pde"
    coordinate_system: str = "Cartesian 3D"
    end_time: float | None = None
    time_step: float | None = None
    eigen_modes: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IrEquation:
    name: str
    lhs: str
    rhs: str
    domain: str = ""
    kind: str = "pde"                             # "pde" | "boundary" | "initial"


@dataclass
class CanonicalModel:
    """Language-neutral IR carrying geometry/grid, mesh, materials, bodies, BCs, equations, and study metadata."""
    title: str = "ElmerStudio"
    source_language: str = ""
    parameters: list[IrParameter] = field(default_factory=list)
    constants: dict[str, float | str] = field(default_factory=dict)
    structured_grid: IrStructuredGrid | None = None
    mesh: IrMesh | None = None
    materials: list[IrMaterial] = field(default_factory=list)
    bodies: list[IrBody] = field(default_factory=list)
    boundary_conditions: list[IrBoundaryCondition] = field(default_factory=list)
    equations: list[IrEquation] = field(default_factory=list)
    study: IrStudy = field(default_factory=IrStudy)
    metadata: dict[str, Any] = field(default_factory=dict)
