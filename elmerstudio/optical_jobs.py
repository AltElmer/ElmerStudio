"""Workspace-scoped optical jobs for Python and the optional local stdio MCP adapter.

No shell execution, model-code evaluation, remote listener or arbitrary path access.
Workers live in this process; records/results survive, but jobs do not survive process exit.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Event, Lock
from uuid import uuid4
import zipfile

from .core.optics import CAPABILITIES, Case, OpticalResult, solve
from .core.resources import memory_budget


class OpticalJobs:
    def __init__(self, workspace, *, max_packets=1000000, max_threads=4, max_memory_mb=1024,
                 max_events=10000, max_pending=8):
        self.root = Path(workspace).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Optical agent workspace must be an existing directory.")
        self.max_packets, self.max_threads = max_packets, max_threads
        self.max_memory_mb, self.max_events, self.max_pending = max_memory_mb, max_events, max_pending
        self._pool, self._lock = ThreadPoolExecutor(max_workers=1), Lock()
        self._jobs, self._keys = {}, {}

    def path(self, name, *, exists=False):
        if not isinstance(name, str) or not name or Path(name).is_absolute():
            raise ValueError("Use a relative path within the optical workspace.")
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root) or path == self.root:
            raise ValueError("Path escapes the optical workspace.")
        if exists and not path.is_file():
            raise ValueError("Workspace file does not exist.")
        return path

    def load_case(self, filename):
        path = self.path(filename, exists=True)
        if path.suffix != ".npz":
            raise ValueError("Agent accepts only versioned optical .npz cases.")
        with zipfile.ZipFile(path) as archive:
            if sum(entry.file_size for entry in archive.infolist()) > self.max_memory_mb*1024**2 // 4:
                raise ValueError("Uncompressed optical case exceeds the agent's input-size limit.")
        case = Case.load(path)
        s = case.settings
        if (s.packets*len(case.wavelengths_nm) > self.max_packets or s.threads > self.max_threads
                or s.max_events > self.max_events):
            raise ValueError("Case exceeds configured agent packet/thread/memory/event limits.")
        self._apply_memory_policy(case)
        case.validate()
        return case

    def _apply_memory_policy(self, case):
        if case.metadata.get("memory_budget", {}).get("mode") != "automatic":
            if case.settings.memory_limit_mb > self.max_memory_mb:
                raise ValueError("Case exceeds configured agent memory limit.")
            return
        budget = memory_budget()
        if budget.limit_mib == 0:
            raise ValueError("No automatic optical memory budget remains on the worker. Free memory and retry.")
        limit = min(budget.limit_mib, self.max_memory_mb)
        case.settings.memory_limit_mb = limit
        case.metadata["memory_budget"] = dict(
            budget.metadata(), limit_mib=limit, worker_cap_mib=self.max_memory_mb,
            limiting_source="Optical worker limit" if limit < budget.limit_mib else budget.limiting_source)

    def validate_case(self, filename):
        case = self.load_case(filename)
        return {"valid": True, "case_sha256": case.digest(), "resources": case.estimate_resources(),
                "capabilities": CAPABILITIES}

    def _record(self, job_id, **changes):
        with self._lock:
            job = self._jobs[job_id]
            job["record"].update(changes)
            folder = self.path("jobs/" + job_id)
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / "status.json.part"
            tmp.write_text(json.dumps(job["record"], indent=2), encoding="utf-8")
            tmp.replace(folder / "status.json")

    def run_study(self, filename):
        case = self.load_case(filename)
        key = case.digest()
        with self._lock:
            if key in self._keys:
                return dict(self._jobs[self._keys[key]]["record"])
            if sum(j["record"]["state"] in ("queued", "running")
                   for j in self._jobs.values()) >= self.max_pending:
                raise ValueError("Optical job queue is full.")
            job_id, stop = uuid4().hex, Event()
            record = {"job_id": job_id, "state": "queued", "completed_batches": 0,
                      "total_batches": case.settings.batches, "case_sha256": key}
            self._jobs[job_id] = {"record": record, "stop": stop}
            self._keys[key] = job_id

        def work():
            self._record(job_id, state="running")
            try:
                self._apply_memory_policy(case)
                result = solve(case, cancel=stop.is_set,
                               progress=lambda n, total: self._record(job_id, completed_batches=n))
                folder = self.path("jobs/" + job_id)
                result.save(folder / "result.npz")
                result.export(folder / "fluence.vtu")
                state = ("cancelled" if result.metadata["cancelled"] else
                         "completed" if result.diagnostics()["transport_resolved"] else "unresolved")
                self._record(job_id, state=state, diagnostics=result.diagnostics(),
                             result=f"jobs/{job_id}/result.npz", volume=f"jobs/{job_id}/fluence.vtu")
            except Exception as exc:
                self._record(job_id, state="cancelled" if stop.is_set() else "failed", error=str(exc))
            finally:
                with self._lock:
                    if self._jobs[job_id]["record"]["state"] != "completed":
                        self._keys.pop(key, None)

        self._record(job_id)
        self._jobs[job_id]["future"] = self._pool.submit(work)
        return self.get_job_status(job_id)

    def get_job_status(self, job_id):
        if len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
            raise ValueError("Invalid optical job ID.")
        with self._lock:
            if job_id in self._jobs:
                return dict(self._jobs[job_id]["record"])
        path = self.path(f"jobs/{job_id}/status.json", exists=True)
        record = json.loads(path.read_text())
        if record["state"] in ("queued", "running"):
            record.update(state="interrupted", error="Worker process ended; resubmit the saved case.")
        return record

    def cancel_job(self, job_id):
        status = self.get_job_status(job_id)
        if status["state"] in ("queued", "running"):
            self._jobs[job_id]["stop"].set()
        return {"job_id": job_id, "cancellation_requested": status["state"] in ("queued", "running")}

    def result(self, job_id):
        status = self.get_job_status(job_id)
        if "result" not in status:
            raise ValueError("This job has no stored optical result.")
        return OpticalResult.load(self.path(status["result"], exists=True))

    def evaluate_field(self, job_id, points, quantity="fluence_rate"):
        if len(points) > 10000:
            raise ValueError("Agent field requests are limited to 10000 points.")
        result = self.result(job_id)
        values = result.evaluate(points, quantity)
        return {"values": values.tolist(), "quantity": quantity, "representation": "optical cell average",
                "units": result.metadata["units"][quantity]}

    def export_results(self, job_id, filename):
        result = self.result(job_id)
        path = self.path(filename)
        if path.exists():
            raise ValueError("Agent export will not overwrite an existing file.")
        if path.suffix not in (".csv", ".vtu"):
            raise ValueError("Agent export supports only .csv and .vtu.")
        if path.with_suffix(".json").exists():
            raise ValueError("Agent export metadata would overwrite an existing file.")
        result.export(path)
        return {"artifact": str(path.relative_to(self.root)), "metadata": str(path.with_suffix(".json").relative_to(self.root))}

    def run_particle_exposure(self, job_id, trajectory_file, output_file):
        from .core.particles import TraceResult
        from .core.optical_fields import OpticalExposure, add_exposure
        source = self.path(trajectory_file, exists=True)
        target = self.path(output_file)
        if source.suffix != ".npz" or target.suffix != ".npz":
            raise ValueError("Particle coupling uses pickle-free trajectory .npz files.")
        if target.exists() or target.with_suffix(".json").exists():
            raise ValueError("Particle exposure output must not exist.")
        with zipfile.ZipFile(source) as archive:
            if sum(i.file_size for i in archive.infolist()) > self.max_memory_mb*1024**2 // 4:
                raise ValueError("Particle input exceeds the agent's input-size limit.")
        trajectory = TraceResult.load(source)
        if sum(len(p.time) for p in trajectory.trajectories) > 100000:
            raise ValueError("Agent exposure requests are limited to 100000 trajectory samples.")
        coupled = add_exposure(trajectory, {"optical_fluence": OpticalExposure(self.result(job_id))})
        coupled.save(target)
        stats = coupled.statistics(integral="optical_fluence")
        target.with_suffix(".json").write_text(json.dumps(stats, indent=2))
        return {"artifact": str(target.relative_to(self.root)), "fluence_statistics": stats, "unit": "J/m^2"}

    def close(self):
        for job in self._jobs.values():
            job["stop"].set()
        self._pool.shutdown(wait=True)
