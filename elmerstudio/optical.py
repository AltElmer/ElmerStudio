"""Headless optical entry point: python -m elmerstudio.optical --help."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    from .core.optics import CAPABILITIES, Case, solve
    from .core.optical_native import build
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="Build the optional GCC/OpenMP backend locally")
    sub.add_parser("capabilities", help="Print supported physics as JSON")
    run = sub.add_parser("run", help="Run a saved optical case without Qt")
    run.add_argument("case")
    run.add_argument("output", help="New directory for results and execution record")
    check = sub.add_parser("validate")
    check.add_argument("case")
    args = parser.parse_args()
    if args.command == "build":
        print(build())
    elif args.command == "capabilities":
        print(json.dumps(CAPABILITIES, indent=2))
    else:
        case = Case.load(args.case)
        case.refresh_memory_budget()
        case.validate()
        if args.command == "validate":
            print(json.dumps({"valid": True, "resources": case.estimate_resources(), "sha256": case.digest()}))
        else:
            output = Path(args.output)
            output.mkdir(parents=True, exist_ok=False)
            result = solve(case)
            result.save(output / "optical.npz")
            result.export(output / "fluence.vtu")
            result.export(output / "fluence.csv")
            print(json.dumps(result.diagnostics(), indent=2))
            if not result.diagnostics()["transport_resolved"]:
                raise SystemExit(2)


if __name__ == "__main__":
    main()
