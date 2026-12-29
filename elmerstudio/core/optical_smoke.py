"""Small deterministic native-kernel and dose check used by release verification."""
from dataclasses import asdict
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory


def run():
    from .dose import DoseRequest, DoseResult, analyse
    from .optical_native import library_path, prepare
    from .optics import Case, Material, OpticalMesh, Settings, Source, solve

    prepare(allow_build=False)
    mesh = OpticalMesh.box(divisions=(2, 2, 2))
    source = Source(power=[.25, .75], angular="collimated", position=[.125, .34, .73])
    materials = {int(domain): Material(absorption=2.) for domain in set(mesh.domains)}
    case = Case(mesh, materials, [source], [254., 320.], settings=Settings(packets=64, batches=4, threads=2))
    result = solve(case)
    result.require_resolved()
    energy = result.energy_balance()
    expected_absorption = -math.expm1(-2*.875)
    dose = analyse(result, DoseRequest("volume", "absorbed_volume", 3.), memory_limit_mib=64)
    summary = dose.statistics()
    if not math.isclose(energy["volume_absorbed_W"], expected_absorption, rel_tol=1e-9):
        raise ValueError("Native Beer–Lambert absorption disagrees with the reference.")
    if not math.isclose(summary["mean"], 3*expected_absorption, rel_tol=1e-9):
        raise ValueError("The stored dose does not conserve absorbed energy.")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "δοκιμή-dose.npz"
        dose.save(path)
        checked = DoseResult.load(path)
        if checked.metadata["case_sha256"] != dose.metadata["case_sha256"] or (
                checked.statistics()["mean"] != summary["mean"]):
            raise ValueError("Portable dose archive round-trip failed.")
    return {"ok": True, "library": library_path().name, "absorbed_W": energy["volume_absorbed_W"],
            "reference_W": expected_absorption, "mean_absorbed_energy_J_m3": summary["mean"],
            "dose_request": asdict(DoseRequest("volume", "absorbed_volume", 3.))}


def write_report(filename):
    try:
        report = run()
    except Exception as exc:
        report = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    Path(filename).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["ok"] else 1
