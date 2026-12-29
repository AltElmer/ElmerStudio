"""Display adapters for independently scored optical voxels."""
from __future__ import annotations

import numpy as np

FIELDS = {
    "fluence_rate": "Fluence rate (W/m²)",
    "absorbed_power_density": "Absorbed power density (W/m³)",
    "standard_error": "Fluence rate batch SE (W/m²)",
    "relative_error": "Fluence rate relative SE",
    "absorption_error": "Absorption batch SE (W/m³)",
}


def volume_field(result, quantity, band):
    from ..core.optics import EvaluationGrid

    description = result.metadata["case"].get("evaluation_grid")
    if description is None or result.grid_scores is None:
        raise ValueError("Set an independent Voxel grid in the Ray Tracing study and recompute.")
    grid = EvaluationGrid(**description)
    physical = "absorbed_power_density" if quantity in ("absorbed_power_density", "absorption_error") else "fluence_rate"
    mean, se = result.grid_values(physical, band)
    if quantity in ("standard_error", "absorption_error"):
        values = se
    elif quantity == "relative_error":
        values = np.divide(se, np.abs(mean), out=np.full_like(se, np.nan), where=mean != 0)
    else:
        values = mean
    return grid, values.reshape(grid.shape)


def colour_limits(node, values, label):
    log = bool(node.get("log"))
    if node.get("color_limits") == "fixed":
        lo, hi = float(node.get("color_min")), float(node.get("color_max"))
        if not np.isfinite([lo, hi]).all() or hi <= lo or (log and lo <= 0):
            raise ValueError("Fixed color limits must be finite and increasing. Logarithmic limits must be positive.")
        return lo, hi
    finite = values[np.isfinite(values) & ((values > 0) if log else True)]
    if not finite.size:
        raise ValueError(f"No defined {'positive ' if log else ''}values for {label}. Check sampling and color scale.")
    lo, hi = float(finite.min()), float(finite.max())
    if lo == hi:
        if log:
            hi = lo * 1.01
        else:
            hi = lo + max(abs(lo) * 0.01, 1e-30)
    return lo, hi


def voxel_image(grid, values, label, *, at_centres=False):
    import pyvista as pv

    offset = np.asarray(grid.spacing) / 2 if at_centres else 0
    image = pv.ImageData(dimensions=np.array(values.shape) + (0 if at_centres else 1),
                         origin=np.asarray(grid.origin) + offset, spacing=grid.spacing)
    (image.point_data if at_centres else image.cell_data)[label] = values.ravel(order="F")
    return image


def plot_voxels(scene, node, result, band, add_mesh):
    quantity = node.get("quantity")
    grid, values = volume_field(result, quantity, band)
    context = result.mesh.grid if node.get("optical_mesh_context") else None
    return plot_grid(scene, node, grid, values, FIELDS[quantity], add_mesh, context)


def plot_grid(scene, node, grid, values, label, add_mesh, context=None):
    """Draw direct Cartesian scores with the shared optical display pipeline."""
    import pyvista as pv
    from matplotlib.colors import ListedColormap
    from ..core.optics import EvaluationGrid
    from ..core.results import colormap

    view = node.get("view")
    lo = np.asarray(grid.origin)
    hi = lo + np.asarray(grid.shape) * grid.spacing
    clim = colour_limits(node, values, label)
    scene.items.append((pv.Box(bounds=np.column_stack((lo, hi)).ravel()),
                        dict(color="#718496", style="wireframe")))
    if context is not None:
        scene.items.append((context.extract_surface(algorithm="dataset_surface"),
                            dict(color="#90a7b8", opacity=0.13)))
    if view in ("grid", "orthogonal"):
        if view == "grid":
            axes, positions = node.get("slice_axis") or "z", np.repeat(float(node.get("slice_fraction", 0.5)), 3)
        else:
            axes = str(node.get("slice_axes") or "").lower().replace(" ", "")
            positions = np.array(str(node.get("slice_positions")).split(), dtype=float)
        if (not axes or set(axes) - set("xyz") or positions.shape != (3,)
                or not np.isfinite(positions).all() or np.any((positions <= 0) | (positions >= 1))):
            raise ValueError("Choose x, y and/or z slices and positions strictly between 0 and 1.")
        image = voxel_image(grid, values, label)
        for axis in dict.fromkeys(axes):
            cut = image.slice(normal=axis, origin=lo + positions * (hi - lo))
            add_mesh(cut, label, cut.cell_data[label], clim=clim, legend=False)
        representation = "independent voxel averages"
    else:
        if min(values.shape) < 2:
            raise ValueError("Volume and isosurfaces require at least two voxels along each axis. Use slices for thin grids.")
        opacity = float(node.get("render_opacity", 0.65))
        if not 0 <= opacity <= 1:
            raise ValueError("Opacity must be between 0 and 1.")
        if view == "isosurfaces":
            image = voxel_image(grid, values, label, at_centres=True)
            valid = np.isfinite(values)
            if not valid.all():
                image.point_data["defined"] = valid.ravel(order="F").astype(np.uint8)
                image = image.threshold(0.5, scalars="defined", preference="point", all_scalars=True)
            text = str(node.get("iso_values") or "").split()
            levels = np.array(text, dtype=float) if text else np.array([clim[0] + (clim[1]-clim[0])/2])
            if not np.isfinite(levels).all() or (node.get("log") and np.any(levels <= 0)):
                raise ValueError("Iso-values must be finite and positive if using logarithmic coloring.")
            contours = image.contour(np.unique(levels), scalars=label)
            if not contours.n_cells:
                raise ValueError("No isosurface at these levels. Choose values crossed by the defined voxel-centre data.")
            add_mesh(contours, label, contours.point_data[label], clim=clim, legend=False, opacity=opacity)
            representation = "linear display interpolation between voxel centres"
        else:
            axis = node.get("cutaway_axis", "none")
            if axis != "none":
                idx = "xyz".index(axis)
                fraction = float(node.get("cutaway_fraction", 0.25))
                if not 0 <= fraction < 1:
                    raise ValueError("The cutaway fraction must be between 0 and 1.")
                skip = min(values.shape[idx] - 2, int(fraction * values.shape[idx]))
                slices = [slice(None)] * 3
                slices[idx] = slice(skip, None)
                values = values[tuple(slices)]
                lo[idx] += skip * grid.spacing[idx]
                grid = EvaluationGrid(lo.tolist(), grid.spacing, list(values.shape))
            valid = np.isfinite(values)
            if node.get("log"):
                valid &= values > 0
                limits = np.log10(clim)
                scaled = np.log10(values[valid])
            else:
                limits = clim
                scaled = values[valid]
            codes = np.zeros(values.shape, dtype=np.uint8)
            # Reserve code 0 for undefined values. Display scaling never changes quantitative arrays.
            codes[valid] = 1 + np.rint(254 * np.clip((scaled - limits[0]) / (limits[1] - limits[0]),
                                                   0, 1)).astype(np.uint8)
            colors = colormap(node.get("cmap") or "viridis")(np.linspace(0, 1, 255))
            palette = ListedColormap(np.vstack((colors[0], colors)))
            ramp = np.linspace(0, 1, 255)
            curve = {"ramp": ramp, "high": ramp**3, "uniform": np.ones_like(ramp)}[node.get("opacity_curve", "ramp")]
            lut = pv.LookupTable(cmap=palette, n_values=256, scalar_range=(0, 255))
            # VTK's lookup-table alpha channel is byte-valued. Set it directly
            # so normalized opacities are not truncated by the renderer.
            lut.values[:, 3] = np.rint(255 * np.r_[0, curve * opacity]).astype(np.uint8)
            image = voxel_image(grid, codes, label, at_centres=True)
            scene.items.append((image, dict(draw_volume=True, scalars=label, cmap=lut, clim=(0, 255), mapper="smart",
                                             opacity_unit_distance=float(min(grid.spacing)))))
            representation = "volume rendering on voxel centres (display interpolation)"
    scene.legends.append(dict(cmap=colormap(node.get("cmap") or "viridis"), clim=clim, title=label,
                              log=bool(node.get("log"))))
    return f"{label} · {representation}"
