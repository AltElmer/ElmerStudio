"""Optional local stdio MCP server: python -m elmerstudio.optical_mcp WORKSPACE.

Install the 'optical-agent' extra first. No HTTP transport, credentials or LLM dependency.
"""
from __future__ import annotations

import argparse
from typing import Any

from .core.optics import CAPABILITIES
from .optical_jobs import OpticalJobs


def server(workspace):
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError("Optional MCP adapter needs: pip install '.[optical-agent]'") from exc
    jobs = OpticalJobs(workspace)
    mcp = FastMCP("ElmerStudio optical engineering")

    @mcp.tool()
    def list_capabilities() -> dict[str, Any]:
        """Discover supported optical physics, estimator definitions and explicit limitations."""
        return CAPABILITIES

    @mcp.tool()
    def validate_case(case_file: str) -> dict[str, Any]:
        """Validate a versioned optical NPZ case inside this workspace and estimate resources."""
        return jobs.validate_case(case_file)

    @mcp.tool()
    def run_study(case_file: str) -> dict[str, Any]:
        """Submit a bounded optical job; identical active/completed cases are reused in this process."""
        return jobs.run_study(case_file)

    @mcp.tool()
    def get_job_status(job_id: str) -> dict[str, Any]:
        """Read progress and scientific diagnostics; completed is not a claim of statistical convergence."""
        return jobs.get_job_status(job_id)

    @mcp.tool()
    def cancel_job(job_id: str) -> dict[str, Any]:
        """Request cancellation at the next native batch-wave boundary."""
        return jobs.cancel_job(job_id)

    @mcp.tool()
    def get_energy_balance(job_id: str) -> dict[str, Any]:
        """Read emitted, escaped, absorbed, limited and numerically lost power in watts."""
        return jobs.result(job_id).energy_balance()

    @mcp.tool()
    def evaluate_field(job_id: str, points: list[list[float]], quantity: str = "fluence_rate") -> dict[str, Any]:
        """Evaluate containing-cell averages at SI coordinates; undefined/partial fields are rejected."""
        return jobs.evaluate_field(job_id, points, quantity)

    @mcp.tool()
    def export_results(job_id: str, filename: str) -> dict[str, Any]:
        """Export CSV/VTU plus physical metadata inside the workspace without overwriting files."""
        return jobs.export_results(job_id, filename)

    @mcp.tool()
    def run_particle_exposure(job_id: str, trajectory_file: str, output_file: str) -> dict[str, Any]:
        """Integrate independent optical cells along saved particle trajectories; preserve unrecovered weights."""
        return jobs.run_particle_exposure(job_id, trajectory_file, output_file)

    return mcp, jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", help="Existing directory containing authorised optical case files")
    args = parser.parse_args()
    mcp, jobs = server(args.workspace)
    try:
        mcp.run(transport="stdio")
    finally:
        jobs.close()


if __name__ == "__main__":
    main()
