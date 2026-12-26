"""Concentric lamp-sleeve benchmark with independent radial transport reference.

Run from the repository root with python -m tools.optical_reactor_benchmark.
The benchmark uses synthetic materials and an ideal monochromatic emitter.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from elmerstudio.core import optics, optical_native

INNER, SLEEVE, OUTER, HEIGHT = .012, .014, .045, .15


def reactor_mesh(sectors, water_layers=6, axial_layers=2):
    radii = np.r_[INNER, np.linspace(SLEEVE, OUTER, water_layers + 1)]
    shape = (len(radii), sectors + 1, axial_layers + 1)
    structured = optics.OpticalMesh.box(divisions=tuple(s - 1 for s in shape))
    ir, ia, iz = np.unravel_index(np.arange(np.prod(shape)).reshape(shape), shape)
    # Weld the last angular plane to the first. Keep the same sector connectivity at the seam.
    remap = np.ravel_multi_index((ir, ia % sectors, iz), (len(radii), sectors, axial_layers + 1)).ravel()
    r, a, z = np.meshgrid(radii, np.arange(sectors) * (2*np.pi/sectors),
                          np.linspace(0, HEIGHT, axial_layers + 1), indexing="ij")
    xyz = np.stack((r*np.cos(a), r*np.sin(a), z), axis=-1).reshape(-1, 3)
    tets = remap[structured.tetrahedra]
    ring = ir.ravel()[structured.tetrahedra].min(axis=1)
    mesh = optics.OpticalMesh(xyz, tets, np.where(ring == 0, 1, 2))
    for label, radius in ((1, INNER), (2, OUTER)):
        rr = np.linalg.norm(mesh.points[mesh.faces, :2], axis=2)
        mesh.face_labels[np.all(np.abs(rr-radius) < 1e-12, axis=1)] = label
    return mesh, ring, radii


def _normal_reference(materials, wavelengths, outside=1.0):
    """Transmitted outer, returned inner and absorbed power for unit radial input."""
    quartz = materials[1].coefficients(wavelengths)
    water = materials[2].coefficients(wavelengths)
    output = []
    for q, w in zip(quartz, water):
        n1, mu1 = q[:2]
        n2, mu2 = w[:2]
        a, b = np.exp(-mu1*(SLEEVE-INNER)), np.exp(-mu2*(OUTER-SLEEVE))
        ri, rm, ro = ((n1-outside)/(n1+outside))**2, ((n1-n2)/(n1+n2))**2, ((n2-outside)/(n2+outside))**2
        # Outward passes at the inner face and interface, inward passes at outer face and interface.
        mat = [[1, 0, 0, -ri*a], [-(1-rm)*a, 1, -rm*b, 0],
               [0, -ro*b, 1, 0], [-rm*a, 0, -(1-rm)*b, 1]]
        qo, wo, wi, qi = np.linalg.solve(mat, [1, 0, 0, 0])
        output.append(((1-ro)*b*wo, (1-ri)*a*qi, (1-a)*(qo+qi), (1-b)*(wo+wi)))
    return np.asarray(output)


def run(output, sectors, packets, *, reflector=None, water_layers=6, axial_layers=2, grid_shape=None):
    mesh, ring, radii = reactor_mesh(sectors, water_layers, axial_layers)
    materials = {1: optics.Material("Synthetic sleeve", absorption=1),
                 2: optics.Material("Synthetic water", absorption=10)}
    wavelengths, powers = [254.], [1.]
    surfaces = {} if reflector is None else {2: optics.Surface(specular=reflector, absorption=1-reflector)}
    grid = None
    if grid_shape is not None:
        grid = optics.EvaluationGrid([-OUTER, -OUTER, 0],
                                     (np.array([2*OUTER, 2*OUTER, HEIGHT])/grid_shape).tolist(), list(grid_shape))
    case = optics.Case(mesh, materials, [optics.Source(kind="surface", boundaries=[1], medium=1, angular="normal",
                                                       power=list(powers))], list(wavelengths), surfaces,
                       settings=optics.Settings(packets=packets, batches=8, threads=4, path_depth=0), evaluation_grid=grid)
    result = optics.solve(case)
    result.require_resolved()
    if reflector is None:
        ref = _normal_reference(materials, wavelengths)
        expected = (np.asarray(powers)[:, None]*ref).sum(axis=0)
        reference = dict(zip(("outer_W", "inner_W", "sleeve_absorbed_W", "water_absorbed_W"), expected.tolist()))
    else:
        reference = None
    observed = {"outer": result.detector([2]), "inner": result.detector([1]), **result.energy_balance()}
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    case.save(out/"reactor-case.npz")
    result.export(out/"reactor.vtu")
    if grid is not None:
        result.export_grid(out/"reactor-voxels.vti")
    with (out/"radial-profile.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["inner_radius_m", "outer_radius_m", "fluence_W_m2", "batch_SE_W_m2"])
        scores = result.scores[..., 0].sum(axis=1)
        for i, (lo, hi) in enumerate(zip(radii[:-1], radii[1:])):
            mask = ring == i
            estimate = scores[:, mask].sum(axis=1)/mesh.volumes[mask].sum()
            writer.writerow([lo,hi,estimate.mean(),estimate.std(ddof=1)/np.sqrt(len(estimate))])
    report = {"radii_m": [INNER, SLEEVE, OUTER], "height_m": HEIGHT, "azimuth_sectors": sectors,
              "water_layers": water_layers, "axial_layers": axial_layers, "measurement_grid": grid_shape,
              "packets_per_band": packets, "normal_radial_reference": reference,
              "observed": observed, "centers_nm": list(wavelengths), "band_powers_W": list(powers)}
    (out/"reactor-report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--sectors", type=int, default=48)
    parser.add_argument("--packets", type=int, default=16000)
    parser.add_argument("--water-layers", type=int, default=6)
    parser.add_argument("--axial-layers", type=int, default=2)
    parser.add_argument("--grid", nargs=3, type=int, metavar=("NX", "NY", "NZ"))
    parser.add_argument("--reflector", type=float)
    args = parser.parse_args()
    if args.sectors < 8 or min(args.water_layers, args.axial_layers) < 1 or (
            args.grid is not None and min(args.grid) < 1):
        parser.error("Use at least eight sectors and positive layer and voxel counts.")
    if not optical_native.library_path().exists():
        optical_native.build()
    report = run(args.output, args.sectors, args.packets, reflector=args.reflector,
                 water_layers=args.water_layers, axial_layers=args.axial_layers, grid_shape=args.grid)
    print(json.dumps(report, indent=2))
