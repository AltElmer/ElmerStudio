"""The solver process: solve one .pmo model with pdae-asymp and evaluate its polynomials where Elmer Studio asks.

Elmer Studio starts this file with the Python that has pdae-asymp (see install.py), as ``python worker.py job.json``.
It uses nothing of Elmer Studio.  Progress goes to stdout as lines ``@pdae {json}``; everything else printed is log.
The answer is ``result.json`` and ``values.npz`` next to the job, and the exit code is the solver's:
0 solved, 1 invalid input, 2 ill-posed (contradictory or missing conditions), 3 not solved to the tolerance.
"""
import json
import os
import sys
import time
import traceback

sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != os.path.dirname(os.path.abspath(__file__))]
T0 = time.monotonic()


def say(**what):
    print("@pdae " + json.dumps(what), flush=True)


def watch(job):
    """Report every degree the solver tries.  pdae-asymp has no callback for it, so its fit is wrapped; when a
    later version has moved it, the run goes on without these reports."""
    try:
        from pdae_asymp import polynomial
        inner, ladders = polynomial._fit, polynomial.DEGREES
    except (ImportError, AttributeError):
        return

    def fit(s, degree, *args, **kw):
        info = {"degree": int(degree), "elapsed": time.monotonic() - T0}
        t = job.get("time")
        if t and "t" in s.names:
            i = s.names.index("t")
            if s.hi[i] - s.lo[i] < 0.999 * (t[1] - t[0]):
                info["until"] = (float(s.hi[i]) - t[0]) / (t[1] - t[0])
        ladder = ladders.get(len(s.names))
        if ladder and "until" not in info:
            info["fraction"] = sum(d < degree for d in ladder) / len(ladder)
        say(event="degree", **info)
        return inner(s, degree, *args, **kw)

    polynomial._fit = fit


class Fields:
    """Values and derivatives of the unknowns at given points.  Solution.__call__ gives values only and refuses points
    that rounding has put outside, so the polynomials are asked directly."""

    def __init__(self, solution, coords):
        self.solution, self.coords = solution, coords
        raw = solution.raw
        self.fits = getattr(raw, "chain", None) or [raw.fit]

    def _fit_at(self, t):
        if t is None:
            return self.fits[0]
        for fit in self.fits:
            s = fit.ansatz.s
            i = s.names.index("t")
            if t <= s.hi[i] * (1 + 1e-12) + 1e-300:
                return fit
        return self.fits[-1]

    def __call__(self, name, points, t, order):
        """(n, 1 + d) values and first derivatives (order 1), or (n, 1) values (order 0)."""
        import numpy as np
        from pdae_asymp.jets import Jet
        fit = self._fit_at(t)
        s = fit.ansatz.s
        x = np.column_stack([np.full(len(points), t) if n == "t" else points[:, self.coords.index(n)] for n in s.names])
        axes = s.space.field_axes(name)
        labels = [str(a) for a in axes]
        out = np.empty((len(points), 1 + (len(self.coords) if order else 0)))
        for k in range(out.shape[1]):
            orders = tuple(int(k > 0 and lab == self.coords[k - 1]) for lab in labels)
            jet = Jet(name, orders, axes)
            for a in range(0, len(points), 4000):
                part = slice(a, a + 4000)
                with np.errstate(all="ignore"):
                    v = fit.ansatz.jet_matrix(jet, x[part]) @ fit.c
                    if fit.extra.n:
                        v = v + fit.extra.matrix(jet, x[part]) @ fit.q
                out[part, k] = v
        return out


def values(solution, job, points):
    import numpy as np
    coords, out = job["coords"], {}
    fields = Fields(solution, coords)
    for u in job["unknowns"]:
        x = points[str(u["domain"])]
        frames = []
        for t in job.get("frames") or [None]:
            v = fields(u["name"], x, t, 1)
            bad = ~np.isfinite(v).all(axis=1)
            if bad.any():                  # exactly in a corner a slope can be infinite: take the point next to it
                v[bad] = fields(u["name"], x[bad] + 1e-6 * (x.mean(axis=0) - x[bad]), t, 1)
            frames.append(v)
        out[u["name"]] = np.array(frames)
    return out


def modes(solution, job, points):
    import numpy as np
    out = {}
    for d, x in points.items():
        mine = [u["name"] for u in job["unknowns"] if str(u["domain"]) == d]
        got = solution.raw.evaluate({c: x[:, i] for i, c in enumerate(job["coords"])})
        for n in mine:
            out[n] = np.array([np.real(got[f"{n}#{k + 1}"]) for k in range(len(solution.eigenvalues))])
    return out


def quantities(solution, job):
    """Integrals and extreme values, computed by pdae-asymp from its polynomials over the exact outlines."""
    out = []
    todo, t0 = job.get("quantities", []), time.monotonic()
    for i, q in enumerate(todo):
        if time.monotonic() - t0 > job.get("quantity_seconds", 60.0):
            print(f"{len(todo) - i} integrals and extreme values were left out: they took longer than "
                  f"{job.get('quantity_seconds', 60.0):g} s")
            break
        try:
            if q["kind"] != "extremes":
                r = float(solution.integral(q["text"]))
            else:
                low, high = solution.extremes(q["text"])
                r = [[float(low[0]), low[1]], [float(high[0]), high[1]]]
            out.append({**q, "value": r})
        except Exception as e:  # noqa: BLE001  (one quantity must not cost the solution)
            print(f"{q['text']}: not available ({type(e).__name__}: {e})")
    return out


def run(job, folder) -> int:
    import numpy as np
    from pdae_asymp import (GeometryError, IllPosed, NotApplicable, ParseError, SolveFailure, StepParseError, TaylorConfig,
                            __version__, parse_modelica_file, solve)
    result = {"version": __version__}

    def leave(code, **more):
        result.update(more, code=code, elapsed=time.monotonic() - T0)
        with open(os.path.join(folder, "result.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        return code

    try:
        say(event="stage", text="Reading the model")
        model = parse_modelica_file(os.path.join(folder, job["model"]))
        watch(job)
        eigen = job.get("eigen") or {}
        options = TaylorConfig(tol=job["tol"], degree=job.get("degree") or None, max_seconds=job["max_seconds"],
                               n_eigenvalues=int(eigen.get("n", 6)), eigen_target=float(eigen.get("target", 0.0)))
        say(event="stage", text="Solving")
        s = solve(model, "polynomial", taylor=options)
    except IllPosed as e:
        return leave(2, status="ill_posed", message=str(e))
    except SolveFailure as e:
        return leave(3, status="failed", message=str(e))
    except (OSError, ParseError, StepParseError, GeometryError, NotApplicable, ValueError) as e:
        return leave(1, status="invalid", message=str(e))
    info = {k: v for k, v in s.raw.info.items() if isinstance(v, (int, float, str))}
    result.update(status=s.status, estimated_error=float(s.estimated_error or 0.0), info=info, warnings=list(s.warnings),
                  errors={k: float(v) for k, v in s.raw.errors.items()},
                  eigenvalues=[float(np.real(v)) for v in s.eigenvalues],
                  complex_modes=any(abs(np.imag(v)) > 1e-6 * max(abs(v), 1e-300) for v in s.eigenvalues),
                  eigen_errors=[float(v) for v in getattr(s.raw, "eigen_errors", [])], solve_seconds=time.monotonic() - T0)
    print(f"status {s.status}, estimated relative error {result['estimated_error']:.2e}, "
          + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in info.items()), flush=True)
    for w in s.warnings:
        print(f"warning: {w}", flush=True)
    if s.status == "underdetermined":
        return leave(2, message=" ".join(s.warnings))
    say(event="stage", text="Evaluating the polynomials")
    with np.load(os.path.join(folder, "points.npz")) as f:
        points = {k: f[k] for k in f.files}
    np.savez(os.path.join(folder, "values.npz"), **(modes(s, job, points) if s.eigenvalues else values(s, job, points)))
    if job.get("quantities") and not s.eigenvalues:
        say(event="stage", text="Integrals and extreme values")
        result["quantities"] = quantities(s, job)
    return leave(0 if s.status == "converged" else 3)


def main(path) -> int:
    folder = os.path.dirname(os.path.abspath(path))
    os.chdir(folder)
    with open(path, encoding="utf-8") as f:
        job = json.load(f)
    say(event="stage", text="Starting pdae-asymp")
    try:
        return run(job, folder)
    except Exception:  # noqa: BLE001  (an error of the solver itself: the log shows it, the exit code is not one of its own)
        traceback.print_exc()
        return 70


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
