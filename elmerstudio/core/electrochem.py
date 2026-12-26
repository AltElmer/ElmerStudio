"""Electrochemistry results: electrode currents from Elmer's reaction loads, overpotentials, dissolution rates.

COMSOL names are kept: for an Electrode Surface with tag ``es1`` of the Current Distribution interface

    cd.es1.Itot   total electrode current entering the electrolyte (A; per metre of depth in 2D,
                  the full revolution in 2D axisymmetry) -- the sum of the nodal reactions, which is
                  exactly conservative (an element-gradient integral is not)
    cd.es1.eta    overpotential phis_ext - Eeq - phil (V)
    cd.es1.iloc   local current density from the kinetics expression i(eta) (A/m^2)
    cd.es1.vdis   metal dissolution (recession) velocity M i / (n F rho) (m/s), from the conservative cd.iloc
"""
from __future__ import annotations

import math

import numpy as np

from .model import selection_entities
from .physics import F_CONST, cd_er_children, cd_eta, cd_kinetics, cd_phis, sub_eta


def profile_roughness(x, y) -> dict[str, float]:
    """ISO 4287 surface roughness parameters of a 2D boundary profile (x, y) after linear least-squares
    detrending: Ra (arithmetic mean), Rq (RMS), Rz (peak-to-valley), and mean_y (in the input units)."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    if x.size < 2:
        val = float(y[0]) if y.size else float("nan")
        return {"Ra": 0.0, "Rq": 0.0, "Rz": 0.0, "mean_y": val}
    order = np.argsort(x)
    x, y = x[order], y[order]
    span = float(x[-1] - x[0])
    if span <= 0:
        dev = y - float(np.mean(y))
        return {"Ra": float(np.mean(np.abs(dev))), "Rq": float(np.sqrt(np.mean(dev ** 2))),
                "Rz": float(np.max(dev) - np.min(dev)), "mean_y": float(np.mean(y))}
    slope, intercept = np.polyfit(x, y, 1)
    dev = y - (slope * x + intercept)
    ra = float(np.trapezoid(np.abs(dev), x) / span)
    rq = float(math.sqrt(max(float(np.trapezoid(dev ** 2, x) / span), 0.0)))
    rz = float(np.max(dev) - np.min(dev))
    mean_y = float(np.trapezoid(y, x) / span)
    return {"Ra": ra, "Rq": rq, "Rz": rz, "mean_y": mean_y}


def electrode_kpis(sol, boundaries, i: int | None = None, iloc=None, itot: float | None = None) -> dict[str, float]:
    """Electropolishing / electrodeposition KPIs on *boundaries* at frame *i*:
    Itot (A), area (m^2 or m in 2D), i_avg (A/m^2), i_min, i_max, uniformity_ratio (i_max/i_avg),
    nonuniformity_pct (100*(i_max-i_min)/(2*abs(i_avg))), and (in 2D) Ra, Rq, Rz, mean_y (m)."""
    fi = sol.frame_index(i)
    bnds = sorted(int(b) for b in boundaries)
    axi = bool(sol.meta.get("axi"))
    if iloc is None:
        iloc = np.asarray(sol.evaluate("cd.iloc", fi), float)
    else:
        iloc = np.asarray(iloc, float)
    if sol.sdim == 3:
        W = sol.boundary_weights(bnds)
        area = float(W.sum()) if W is not None else float("nan")
        if itot is None and W is not None:
            itot = float(np.sum(W * np.nan_to_num(iloc)))
    else:
        A = sol.boundary_lumped(bnds, r_weight=axi)
        on = (A > 0) & np.isfinite(iloc)
        area = float(np.sum(A[A > 0]))
        if itot is None:
            itot = float(np.sum(iloc[on] * A[on]))
    ids = np.unique(np.concatenate([np.asarray(c).ravel() for b in bnds for _gt, c in sol.topo.bnd.get(b, [])])) \
        if bnds else np.array([], dtype=int)
    vals = iloc[ids] if ids.size else np.array([], float)
    vals = vals[np.isfinite(vals)]
    itot_val = float(itot) if itot is not None else float("nan")
    i_avg = itot_val / area if (np.isfinite(area) and area > 0) else float("nan")
    i_min = float(np.min(vals)) if vals.size else float("nan")
    i_max = float(np.max(vals)) if vals.size else float("nan")
    denom = abs(i_avg) if (np.isfinite(i_avg) and abs(i_avg) > 1e-30) else float("nan")
    out = {
        "Itot": itot_val,
        "area": area,
        "i_avg": i_avg,
        "i_min": i_min,
        "i_max": i_max,
        "uniformity_ratio": (i_max / denom) if np.isfinite(denom) else float("nan"),
        "nonuniformity_pct": (100.0 * (i_max - i_min) / (2.0 * denom)) if np.isfinite(denom) else float("nan"),
    }
    if sol.sdim == 2 and ids.size >= 2:
        P = np.asarray(sol.topo.nodes[ids], float) * sol.scale
        if float(np.ptp(P[:, 0])) >= float(np.ptp(P[:, 1])):
            out.update(profile_roughness(P[:, 0], P[:, 1]))
        else:
            out.update(profile_roughness(P[:, 1], P[:, 0]))
    return out


def electrode_results(model, sol, params=None):
    """({global name: (array, boundaries, factor)}, {variable: expression}, flux boundaries) for Electrode Surfaces."""
    comp = model.component
    gl, var, flux = {}, {}, set()
    if comp is None:
        return gl, var, flux
    axi = bool(sol.meta.get("axi"))
    factor = 2 * math.pi if axi else 1.0                 # Elmer's axisymmetric loads are per radian
    for ph in comp.children:
        if ph.kind != "physics.cd" or not ph.enabled:
            continue
        for f in ph.children:
            if f.kind in ("cd.es", "cd.ies", "cd.pot", "cd.ncd") and f.enabled and f.selection is not None:
                flux.update(selection_entities(f, sol.meta))
            if f.kind not in ("cd.es", "cd.ies") or not f.enabled or f.selection is None:
                continue
            bnds = sorted(selection_entities(f, sol.meta))
            t = f.tag
            gl[f"cd.{t}.Itot"] = ("phil loads", bnds, factor)
            gl[f"cd.{t}.iavg"] = ("kpi:i_avg", bnds, factor)
            gl[f"cd.{t}.unif"] = ("kpi:uniformity_ratio", bnds, factor)
            if sol.sdim == 2:
                gl[f"cd.{t}.Ra"] = ("kpi:Ra", bnds, factor)
                gl[f"cd.{t}.Rq"] = ("kpi:Rq", bnds, factor)
                gl[f"cd.{t}.Rz"] = ("kpi:Rz", bnds, factor)
            is_ies = f.kind == "cd.ies"
            eta = f"(phis-({f.get('Eeq', '0[V]')})-phil)" if is_ies else cd_eta(f)
            if not is_ies:
                var[f"cd.{t}.phis"] = f"({cd_phis(f)})"
            var[f"cd.{t}.eta"] = eta
            film_on = bool(f.get("film_on"))
            rfilm = f"({f.get('Rfilm', '0[ohm*m^2]')})"
            if film_on:
                var[f"cd.{t}.dphi_film"] = f"({rfilm}*cd.iloc)"
                eta_eff = f"(({eta})-({rfilm}*cd.iloc))"
                var[f"cd.{t}.eta_eff"] = eta_eff
            else:
                eta_eff = eta
            subs = cd_er_children(f)
            is_kin = is_ies or (ph.get("dist", "secondary") != "primary" and f.get("kin", "bv") != "primary")
            if is_kin:
                i0, _di0 = cd_kinetics(f)
                i0_eval = "(" + sub_eta(i0, eta_eff) + ")"
                if not subs:
                    var[f"cd.{t}.iloc"] = i0_eval
                else:
                    parts = [i0_eval]
                    diss_v = [f"(({f.get('M', '55.845[g/mol]')})/(({f.get('nel', '2')})*{F_CONST!r}*"
                              f"({f.get('rhom', '7870[kg/m^3]')}))*({i0_eval}))"]
                    diss_i = [i0_eval]
                    phis_expr = "phis" if is_ies else cd_phis(f)
                    for r in subs:
                        ir, _dir = cd_kinetics(r)
                        etar = f"(({phis_expr})-({r.get('Eeq', '0[V]')})-phil)"
                        etar_eff = f"(({etar})-({rfilm}*cd.iloc))" if film_on else etar
                        ir_eval = "(" + sub_eta(ir, etar_eff) + ")"
                        var[f"cd.{t}.{r.tag}.eta"] = etar
                        var[f"cd.{t}.{r.tag}.iloc"] = ir_eval
                        parts.append(ir_eval)
                        if r.get("dissolving"):
                            diss_i.append(ir_eval)
                            diss_v.append(f"(({r.get('M', '55.845[g/mol]')})/(({r.get('nel', '2')})*{F_CONST!r}*"
                                          f"({r.get('rhom', '7870[kg/m^3]')}))*({ir_eval}))")
                    itot_expr = "(" + "+".join(parts) + ")"
                    idiss_expr = "(" + "+".join(diss_i) + ")"
                    var[f"cd.{t}.iloc"] = itot_expr
                    var[f"cd.{t}.iloc_main"] = i0_eval
                    var[f"cd.{t}.ceff"] = f"(({idiss_expr})/max(abs({itot_expr}), 1e-30))"
                    var[f"cd.{t}.vdis"] = "(" + "+".join(diss_v) + ")"
                    continue
            var[f"cd.{t}.vdis"] = (f"(({f.get('M', '55.845[g/mol]')})/(({f.get('nel', '2')})*{F_CONST!r}*"
                                   f"({f.get('rhom', '7870[kg/m^3]')}))*cd.iloc)")
    return gl, var, flux
