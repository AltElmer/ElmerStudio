"""Case and launcher conventions for the tested OpenFOAM distribution families."""
from dataclasses import dataclass

from . import dicts


@dataclass(frozen=True)
class FoamDialect:
    family: str

    @property
    def modular(self):
        return self.family == "Foundation"

    def command(self, plan):
        if self.modular and plan.physics == "spf":
            return "foamRun"
        return plan.app

    def steady_relaxation(self, plan):
        # The Foundation SST channel oscillates at 0.9. Stronger equation
        # relaxation preserves the numerical fixed point and residual targets.
        return 0.7 if self.modular and plan.turbulence == "k_omega_sst" else 0.9

    def control(self, plan):
        if self.modular and plan.physics == "spf":
            return "application     foamRun;\nsolver          incompressibleFluid;\n"
        return f"application     {plan.app};\n"

    def transport(self, plan):
        """Additional dictionaries for Foundation's incompressibleFluid module."""
        model = {"k_epsilon": "kEpsilon", "k_omega_sst": "kOmegaSST"}.get(plan.turbulence)
        physical = dicts.header("dictionary", "physicalProperties", "constant")
        physical += f"viscosityModel  constant;\nnu              {plan.mu / plan.rho:.15g};\n"
        momentum = dicts.header("dictionary", "momentumTransport", "constant")
        if model:
            momentum += f"simulationType RAS;\nRAS\n{{\n    model {model};\n    turbulence on;\n    viscosityModel Newtonian;\n}}\n"
        else:
            momentum += "simulationType laminar;\n"
        return {"physicalProperties": physical, "momentumTransport": momentum}

    def heat_source(self, plan):
        body = ""
        for domain, power_density in sorted(plan.sources.items()):
            if power_density:
                rate = power_density / (plan.rho * plan.cp)
                body += (f"heatSource_dom{domain}\n{{\n    type semiImplicitSource;\n"
                         f"    cellZone dom{domain};\n    volumeMode specific;\n"
                         f"    sources\n    {{\n        T {{ explicit {rate:.15g}; implicit 0; }}\n    }}\n}}\n")
        return dicts.header("dictionary", "fvModels", "constant") + body if body else None


OPENCFD = FoamDialect("OpenCFD")
FOUNDATION = FoamDialect("Foundation")
