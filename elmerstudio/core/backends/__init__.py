"""Solver backends behind a study: ElmerSolver (the default), OpenFOAM (blockMesh), NASTRAN-95,
OpenCourant or pdae-asymp (Taylor polynomials, no mesh).

The choice is the study's ``backend`` property; models without it are Elmer studies."""
from __future__ import annotations

BACKENDS = [("elmer", "Elmer"), ("openfoam", "OpenFOAM (blockMesh)"), ("nastran", "NASTRAN-95"),
            ("opencourant", "OpenCourant (explicit dynamics)"), ("pdae", "pdae-asymp (Taylor polynomials, no mesh)"),
            ("optical", "Ray Optics (Monte Carlo ray tracing)")]


def study_backend(study) -> str:
    if study is not None and any(c.kind == "study.raytrace" and c.enabled for c in study.children):
        return "optical"            # a Ray Tracing step is only traced by the optical engine
    b = str(study.get("backend", "elmer") or "elmer") if study is not None else "elmer"
    return b if b in dict(BACKENDS) else "elmer"
