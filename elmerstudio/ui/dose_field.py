"""Dose map adapter using the existing direct-field and interpolated optical views."""
import numpy as np

from ..core import ray_optics as RO
from ..core.dose import UNITS
from ..core.optics import EvaluationGrid
from .graphics import Scene
from .optical_volume import plot_grid


def show_field(window, node, result, options):
    import pyvista as pv

    request = result.metadata["request"]
    mode = request["mode"]
    if mode not in ("volume", "surface"):
        raise ValueError("A spatial dose map requires a saved static volume or surface analysis.")
    mean, error = result.values(options["band"])
    name, _ = result.quantity
    if node.get("show_error"):
        name += " · optical batch SE"
    unit = options["unit"]
    label = f"{name} ({unit})"
    values = (error if node.get("show_error") else mean)*UNITS[unit]
    scene = Scene()
    style = dict(node.props, slice_positions="0.5 0.5 0.5", slice_axes="xyz", slice_fraction=.5)

    def add_mesh(*args, **kwargs):
        window.rayoptics._colour(scene, style, *args, **kwargs)

    if request["representation"] == "voxels":
        grid = EvaluationGrid(**result.metadata["evaluation_grid"])
        title = plot_grid(scene, style, grid, values.reshape(grid.shape), label, add_mesh)
    else:
        study = window.model.by_tag(result.metadata["source"]["optical_study"])
        if study is None:
            raise ValueError("The source optical study is unavailable. Saved dose rows remain exportable.")
        optical = RO.load_result(window.model, window.workdir, study, check=False,
                                 case=result.metadata["optical_case"] or 0,
                                 run_id=result.metadata["optical_run"] or "")
        if (optical.identity() != result.metadata["optical_identity"]
                or optical.metadata["case_sha256"] != result.metadata["case_sha256"]):
            raise ValueError("The exact archived optical source is missing.")
        indices = result.observations["index"]
        if mode == "volume":
            data = optical.mesh.grid.extract_cells(indices)
        else:
            faces = optical.mesh.faces[indices]
            data = pv.PolyData(optical.mesh.points, np.column_stack((np.full(len(faces), 3), faces)).ravel())
        data.cell_data[label] = values
        add_mesh(data, label, values)
        title = label + " · direct element averages"
    band = options["band"]
    wavelength = "all bands" if band is None else f"{result.metadata['wavelengths_nm'][band]:g} nm"
    scene.title = f"{node.label}\n{title}\n{wavelength} · {request['duration_s']:g} s"
    window.rayoptics._show(scene)
    return scene
