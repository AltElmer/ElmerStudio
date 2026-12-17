"""Plot the quantities the current optical feature actually compiles."""
import numpy as np
from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from ..core import ray_optics as RO


def preview_profile(window, feature):
    values = RO._Values(window.model)
    studies = [st for st in window.model.studies()
               if (step := st.child("study.raytrace")) is not None and step.enabled
               and feature.parent in RO.optics_physics(window.model, step)]
    if not studies:
        raise ValueError("Add a Ray Tracing study for this Ray Optics interface first.")
    step = RO.raytrace_step(studies[0])
    wavelengths, _, _ = RO.study_spectrum(values, step)
    if not wavelengths or min(wavelengths) <= 0 or np.any(np.diff(wavelengths) <= 0):
        raise ValueError("Enter positive, increasing study wavelengths.")
    figure = Figure(layout="constrained")
    if feature.kind == "optics.finish":
        axes = figure.add_subplot()
        surface = RO._finish_surface(values, feature)
        fractions = surface.coefficients(wavelengths)
        remaining = np.clip(1 - fractions.sum(axis=1), 0, 1)
        for label, data in zip(("Explicit specular", "Explicit diffuse", "Explicit absorbed",
                                "Absolute transmission" if surface.transmission is not None else "Remaining interaction"),
                               [*fractions.T, remaining]):
            axes.plot(wavelengths, data, marker="o", label=label)
        axes.set(xlabel="Wavelength (nm)", ylabel="Fraction of incident power", ylim=(-.03, 1.03))
        axes.legend()
        description = ("The complete incident-power partition. Transmitting bands require index matching."
                       if surface.transmission is not None else "Remaining power is processed by any ABg component and then the bare or coated interface. "
                       "Its final reflection and transmission depend on the neighboring media and incidence angle.")
    else:
        # Resolve source area and actual emitted band powers using the study compiler.
        case = RO.configuration(window.model, studies[0])
        source_nodes = [n for n in feature.parent.children if n.enabled
                        and n.kind in ("optics.surfsrc", "optics.regsrc", "optics.raysrc")]
        if feature not in source_nodes:
            raise ValueError("Enable the source before inspecting it.")
        index = source_nodes.index(feature)
        axes = figure.add_subplot(121)
        axes.stem(case.wavelengths_nm, case.band_powers()[index])
        axes.set(xlabel="Wavelength (nm)", ylabel="Compiled band power (W)")
        polar = figure.add_subplot(122, projection="polar")
        theta = np.linspace(-np.pi / 2, np.pi / 2, 200)
        polar.set_theta_zero_location("N")
        polar.set_thetamin(-90)
        polar.set_thetamax(90)
        angular = feature.get("angular")
        if angular in ("Lambertian", "isotropic"):
            # Cross-section through the hemisphere. The density is per unit solid angle.
            density = np.cos(theta) / np.pi if angular == "Lambertian" else np.full_like(theta, 1 / (2 * np.pi))
            polar.plot(theta, density)
            polar.set_title("Directional probability density (sr⁻¹)")
        else:
            polar.plot([0, 0], [0, 1])
            polar.set_yticks([])
            polar.set_title("Collimated direction (schematic)")
        area = case.emitters(index)[3].sum()
        description = f"{studies[0].label} · Emitting area {area:.6g} m² · {angular}. Inspect Setup shows the axis on CAD."
    axes.grid(alpha=.3)
    dialog = QDialog(window)
    dialog.setWindowTitle(feature.label + " · optical property preview")
    dialog.resize(900, 500)
    layout = QVBoxLayout(dialog)
    layout.addWidget(FigureCanvasQTAgg(figure))
    note = QLabel(description)
    note.setWordWrap(True)
    layout.addWidget(note)
    dialog.exec()
