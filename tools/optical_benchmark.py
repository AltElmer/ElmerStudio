"""Reproducible optical CPU scaling and uncertainty assessment (no Qt/Elmer required)."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from elmerstudio.core.optics import Case, Material, OpticalMesh, Settings, Source, solve  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--packets", type=int, default=256000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output must not exist")
    mesh = OpticalMesh.box(divisions=(4, 4, 4))
    records, previous = [], None
    for threads in (1, 2, 4):
        case = Case(mesh, {1: Material(absorption=0.05, scattering=40)}, [Source()],
                    settings=Settings(packets=args.packets, batches=32, threads=threads))
        start = time.perf_counter()
        result = solve(case)
        duration = time.perf_counter()-start
        identical = previous is None or np.array_equal(result.scores, previous)
        previous = result.scores
        if not identical or not result.diagnostics()["transport_resolved"]:
            raise AssertionError("Thread consistency or transport resolution failed")
        records.append({"threads": threads, "packets": args.packets, "seconds": duration,
                        "packets_per_second": args.packets/duration, "thread_identical": identical,
                        "total_events": result.events.sum(axis=(0, 1)).tolist(),
                        "volume_absorbed_W": result.energy_balance()["volume_absorbed_W"],
                        "standard_error_W": result.energy_balance()["standard_error_W"]["volume_absorbed_W"]})
    args.output.write_text(json.dumps(records, indent=2))
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
