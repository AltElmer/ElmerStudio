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

from .model import selection_entities
from .physics import F_CONST, cd_er_children, cd_eta, cd_kinetics, cd_phis, sub_eta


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
            if f.kind in ("cd.es", "cd.pot", "cd.ncd") and f.enabled and f.selection is not None:
                flux.update(selection_entities(f, sol.meta))
            if f.kind != "cd.es" or not f.enabled or f.selection is None:
                continue
            bnds = sorted(selection_entities(f, sol.meta))
            t = f.tag
            gl[f"cd.{t}.Itot"] = ("phil loads", bnds, factor)
            eta = cd_eta(f)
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
            is_kin = ph.get("dist", "secondary") != "primary" and f.get("kin", "bv") != "primary"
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
                    for r in subs:
                        ir, _dir = cd_kinetics(r)
                        etar = f"(({cd_phis(f)})-({r.get('Eeq', '0[V]')})-phil)"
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
