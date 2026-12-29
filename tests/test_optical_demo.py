import json

import numpy as np
import pytest

from elmerstudio.core import project
from elmerstudio.core.elmer import find_elmer
from elmerstudio.core.optical_nodes import input_signature as optical_signature
from elmerstudio.core.optics import OpticalResult
from elmerstudio.core.particle_nodes import input_signature
from elmerstudio.core.particles import TraceResult
from tools.optical_demo import demo
from test_optics import optical_backend


@pytest.mark.skipif(find_elmer() is None, reason="End-to-end optical demo requires ElmerSolver")
def test_real_3d_cad_elmer_optics_exposure_and_project(tmp_path):
    output = tmp_path/"demo"
    report = demo(output, packets=32000, threads=2)
    assert report["rtd"]["outlet_recovery_fraction"] == 1
    assert report["rtd"]["mean"] == pytest.approx(10, abs=1e-5)
    assert report["mean_fluence_relative_error"] < 0.04
    model, work = project.load(str(output/"optical_channel.esm"))
    try:
        from pathlib import Path
        work = Path(work)
        optical = model.results.child("results.optical")
        particle = model.results.child("results.particles")
        field = OpticalResult.load(work/"optical"/optical.tag/"result.npz")
        traced = TraceResult.load(work/"particle_tracing"/particle.tag/"trace.npz")
        assert field.metadata["input_signature"] == optical_signature(model, optical)
        assert traced.metadata["input_signature"] == input_signature(model, particle, model.by_tag(particle.get("data")))
        assert traced.statistics(integral="optical_fluence")["cdf"][-1] == pytest.approx(1)
        assert np.isfinite(field.evaluate([[0.05, 0.01, 0.01]])).all()
        assert json.loads((output/"fluence.json").read_text())["units"]["fluence_rate"] == "W/m^2"
    finally:
        project.discard_workdir(str(work))
