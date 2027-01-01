"""Everything that differs between the OpenFOAM distributions and their versions, in one place.

Three families are known: OpenCFD (openfoam.com, vYYMM), the OpenFOAM Foundation (openfoam.org, whole numbers) and
foam-extend.  A FoamDialect is one version of one family; the rest of the backend asks it for names and dictionary text and
never compares versions itself.  What changed when, in the Foundation's releases (from their source trees):

    5   laplacianFoam reads fvOptions (in 4 it has no source term, and ignores the file)
    7   buoyantBoussinesq*Foam are gone: buoyantSimpleFoam / buoyantPimpleFoam with a Boussinesq equation of state
    8   constant/momentumTransport replaces turbulenceProperties; semiImplicitSource with explicit/implicit
    9   constant/fvModels replaces fvOptions
    10  constant/physicalProperties replaces transportProperties and thermophysicalProperties; one buoyantFoam
    11  foamRun with solver modules (incompressibleFluid, fluid) replaces the solver applications

OpenCFD kept the names of 2016 throughout, up to v2606.  Its laplacianFoam has a source term since v1612, and the sources need
no sub-dictionary since v1712 (v1706 was not read).  foam-extend has older ones: RASProperties, no noSlip condition, no
"bounded" convection schemes, one grading per block, and no source terms in its solvers (build.py adds one).  Its buoyant
solvers solve for p up to 4.1, and for p_rgh, without writing p, from 5.0 on.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import dicts
from .build import HEAT, STRESS

RAS_MODEL = {"k_epsilon": "kEpsilon", "k_omega_sst": "kOmegaSST"}

# the versions a case can be written for, and those the test suite ran on (docs: OpenFOAM versions)
OLDEST = {"OpenCFD": 1606, "Foundation": 4, "foam-extend": 4.0}
NEWEST = {"OpenCFD": 2612, "Foundation": 14, "foam-extend": 5.0}
RAN = {"OpenCFD": {1912, 2006, 2012, 2106, 2112, 2206, 2212, 2306, 2312, 2406, 2412, 2506, 2512, 2606},
       "Foundation": {9, 10, 11, 12, 13, 14}, "foam-extend": {5.0}}
DEV = 9999                                          # a development version: newer than every release

# Boussinesq flow with a variable-density solver: see FoamDialect.boussinesq_scale
LIGHT, HEAVY = 1e4, 1e6             # per unit of beta dT; of the heat capacity


@dataclass(frozen=True)
class FoamDialect:
    family: str
    version: float = 0

    # ------------------------------------------------------------------------------------------- what this version is
    @property
    def name(self) -> str:
        v = "development version" if self.version == DEV else \
            f"v{self.version:g}" if self.family == "OpenCFD" else \
            f"{self.version:.1f}" if self.extend else f"{self.version:g}"
        return f"{'OpenFOAM' if not self.extend else 'foam-extend'} {v}" + \
            (f" ({self.family})" if not self.extend else "")

    def refusal(self) -> str | None:
        """Why no case can be written for this version."""
        if self.version < OLDEST[self.family]:
            return (f"{self.name} is older than the oldest version Elmer Studio writes cases for "
                    f"({FoamDialect(self.family, OLDEST[self.family]).name}). Install a newer OpenFOAM, or point "
                    "OPENFOAM_ROOT to one.")
        return None

    def notes(self, P) -> list[str]:
        """What this version does less well than the others for the plan."""
        out = []
        if self.extend and P.physics == "spf" and P.transient and P.ddt == "backward":
            out.append(f"{self.name}: the flow is solved with a time scheme of first order (Euler). Its second-order schemes do "
                       "not work in its flow solvers. Take smaller time steps for the same accuracy.")
        if self.extend and P.physics == "spf" and P.sdim == 3 and P.non_orth is not None:
            out.append(f"{self.name} loses about 10 % of accuracy in the pressure drop on tetrahedra: it has no gradient scheme "
                       "that uses all neighbours of a cell. Use a geometry of axis-aligned blocks, or another OpenFOAM.")
        return out

    def note(self) -> str | None:
        """What the user should know before trusting a result: a version the backend was never run with."""
        if self.version > NEWEST[self.family]:
            return (f"{self.name} is newer than the versions Elmer Studio knows. The case is written as for "
                    f"{FoamDialect(self.family, NEWEST[self.family]).name}; check the results against a known solution.")
        if self.version not in RAN[self.family]:
            return (f"Elmer Studio was not tested with {self.name}: its dictionary names come from its source code. "
                    "Check the results against a known solution.")
        return None

    # -------------------------------------------------------------------------------------------------- the main traits
    @property
    def extend(self) -> bool:
        return self.family == "foam-extend"

    def _since(self, version: int) -> bool:
        return self.family == "Foundation" and self.version >= version

    @property
    def modular(self) -> bool:
        """foamRun with solver modules."""
        return self._since(11)

    @property
    def thermal_density(self) -> bool:
        """Buoyant flow is solved with a variable density (no buoyantBoussinesq solver)."""
        return self._since(7)

    @property
    def momentum_file(self) -> str:
        return "momentumTransport" if self._since(8) else "turbulenceProperties"

    @property
    def transport_file(self) -> str:
        return "physicalProperties" if self._since(10) else "transportProperties"

    @property
    def no_slip(self) -> str:
        return "type fixedValue;\nvalue uniform (0 0 0);" if self.extend else "type noSlip;"

    # ------------------------------------------------------------------------------------------------------ the solver
    def command(self, P) -> str:
        """The executable that solves the plan (P.app is its name in OpenCFD's versions)."""
        return self._command(P) + self.own_solver(P)

    def own_solver(self, P) -> str:
        """The version has no solver for this, or one that fails: what the solver that Studio compiles (build.py) has instead,
        as the ending of its name."""
        if not self.extend:
            return ""
        return HEAT if any((P.heat or P).sources.values()) else STRESS if P.turbulence else ""

    def _command(self, P) -> str:
        if P.heat is not None:
            if self.modular:
                return "foamRun"
            if self._since(10):
                return "buoyantFoam"
            if self.thermal_density:
                return "buoyantPimpleFoam" if P.transient else "buoyantSimpleFoam"
            if self.extend and P.transient:
                return "buoyantBoussinesqPisoFoam"
        elif P.physics == "spf" and self.modular:
            return "foamRun"
        elif P.app == "laplacianFoam" and self.passive_scalar(P):
            return "scalarTransportFoam"
        return P.app

    def passive_scalar(self, P) -> bool:
        """Heat conduction by scalarTransportFoam with a zero velocity: the laplacianFoam of Foundation 4 and OpenCFD v1606
        ignores fvOptions."""
        old = {"Foundation": 5, "OpenCFD": 1612}.get(self.family, 0)
        return self.version < old and P.physics == "ht" and any(P.sources.values())

    def module(self, P) -> str | None:
        if not self.modular or P.physics != "spf":
            return None
        return "fluid" if P.heat is not None else "incompressibleFluid"

    def postprocess_command(self, P, func: str, latest_only: bool = True) -> str:
        """Command line that writes an OpenFOAM post-processing field (*yPlus*, *wallShearStress*)."""
        when = " -latestTime" if latest_only else " -noZero"
        if self.extend:
            cmd = {"yPlus": "yPlusRAS"}.get(func, func)
            return cmd + when
        if self.modular:
            solver = self.module(P) or "incompressibleFluid"
            return f"foamPostProcess -solver {solver} -func {func}{when}"
        return f"{self.command(P)} -postProcess -func {func}{when}"

    def control(self, P) -> str:
        module = self.module(P)
        return f"application     {self.command(P)};\n" + (f"solver          {module};\n" if module else "")

    # ------------------------------------------------------------------------------ equations and fields in the solver
    def equation(self, P, name: str) -> str:
        """The name the solver gives to an equation: the log, fvSolution and residualControl use it."""
        if P.heat is not None:
            if name == "T" and self.thermal_density:
                return "e"
            if name == "p_rgh" and self.extend and self.version < 5:
                return "p"
        return name

    def algorithm(self, P) -> str:
        """The dictionary of fvSolution with the settings of the pressure-velocity coupling."""
        if P.heat is not None:
            if self._since(10):
                return "PIMPLE"
            if self.extend and P.transient:
                return "PISO"
        return "PIMPLE" if P.transient and P.physics == "spf" else "SIMPLE"

    def time_scheme(self, P) -> str:
        """foam-extend's `backward` is Euler in disguise: backwardDdtScheme takes every step for the first one, because the
        field's old time index is overwritten before it is compared.  Its Crank-Nicolson scheme is of second order, for
        conduction; pimpleFoam stops with it (the dimensions of its flux correction do not match)."""
        if self.extend and P.ddt == "backward":
            return "CrankNicolson 1" if P.physics == "ht" else "Euler"
        return P.ddt

    def conduction_correctors(self, P) -> int:
        """Non-orthogonal correctors of the conduction in one time step.

        The Foundation's `backward` knows its first step by the number of stored old fields, which the first solve of that
        step already raises: every further solve of the step takes a made-up history for a real one, and the whole result
        lags half a step.  So it gets one solve per step there; the correction then comes from the step before."""
        if not P.transient or (self.family == "Foundation" and self.time_scheme(P) == "backward"):
            return 0
        return P.correctors

    def wide_gradient(self, P) -> str:
        """The least-squares gradient from all cells that share a corner with a cell, for unstructured meshes: exact for a
        linear field.  The neighbours across the faces alone are too few on tetrahedra: the pressure drop of a round pipe is
        then 17 % too large, on any mesh.  foam-extend's own wide stencil overflows in 2D ("nAddCells exceeds maxNaddCells"),
        where the neighbours across the faces do, and still leaves 8 % of the pipe's error in 3D."""
        if self.extend:
            return "extendedLeastSquares 8" if P.sdim == 3 else "leastSquares"
        return "pointCellsLeastSquares"

    def pressure_reference(self, P) -> str:
        """The settings that fix the level of the pressure in a closed domain."""
        names = ["pRef"] + (["p_rghRef"] if self.extend and self.equation(P, "p_rgh") == "p_rgh" and P.heat else [])
        return "".join(f"    {n + 'Cell':<15} 0;\n    {n + 'Value':<15} 0;\n" for n in names)

    def pressure_relaxation(self) -> str:
        """foam-extend's SIMPLE diverges with the consistent (SIMPLEC) settings of the others."""
        return "    fields\n    {\n        p               0.3;\n    }\n" if self.extend else ""

    @property
    def pressure_reltol(self) -> str:
        """How far one SIMPLE iteration solves the pressure.  foam-extend's simpleFoam has no term that takes the remaining
        mass error out of the momentum equation, and diverges in a fast channel at the 0.01 of the others."""
        return "0" if self.extend else "0.01"

    def steady_relaxation(self, P) -> float:
        if self.extend:
            return 0.7
        # k-omega SST flips between two states at 0.9, next to the inlet where the boundary layer begins: the channel
        # with the Foundation's versions, the flow over a step with OpenCFD v2606.  Stronger relaxation of the equations
        # keeps the fixed point and the residual targets.
        return 0.7 if P.turbulence == "k_omega_sst" else 0.9

    # ----------------------------------------------------------------------------------------------- numerical schemes
    def schemes(self, text: str) -> str:
        if self.extend:                             # no bounded schemes; the steady solvers do not need them to converge
            text = text.replace("bounded Gauss", "Gauss").replace(
                "div((nuEff*dev2(T(grad(U)))))", "div((nuEff*dev(T(grad(U)))))")
        return text

    def linear_solvers(self, text: str) -> str:
        if self.extend:                             # other names, and GAMG has no default agglomeration
            text = text.replace("PBiCGStab", "BiCGStab").replace("symGaussSeidel", "GaussSeidel")
            text = re.sub(r"solver( +)GAMG;", r"solver\1GAMG;\n        agglomerator    faceAreaPair;\n"
                                              r"        nCellsInCoarsestLevel 10;\n        mergeLevels     1;", text)
        return text

    # ----------------------------------------------------------------------------------------------- material and models
    def constant(self, P) -> dict[str, str]:
        """The files of constant/ with the material and the turbulence model: {name: text}."""
        if P.physics == "ht":
            dt = f"DT              DT [0 2 -1 0 0 0 0] {P.DT:.15g};\n"
            return {self.transport_file: dicts.header("dictionary", self.transport_file, "constant")
                    + f"// DT = k/(rho Cp) = {P.k:.15g}/({P.rho:.15g}*{P.cp:.15g})\n" + dt}
        out = self._turbulence(P)
        if P.heat is None:
            out[self.transport_file] = self._newtonian(P)
        elif self.thermal_density:
            name = "physicalProperties" if self._since(10) else "thermophysicalProperties"
            out[name] = self._boussinesq_fluid(P, name)
            out["g"] = self._gravity([x * self.boussinesq_scale(P)[0] for x in P.g],
                                     "// the gravity of the model times S: see " + name + "\n")
        else:
            out[self.transport_file] = self._newtonian(P)
            out["g"] = self._gravity(P.g)
        return out

    def _turbulence(self, P) -> dict[str, str]:
        ras = RAS_MODEL.get(P.turbulence)
        f = self.momentum_file
        head = dicts.header("dictionary", f, "constant")
        if self.extend:
            return {f: head + f"simulationType  {'RASModel' if ras else 'laminar'};\n",
                    "RASProperties": dicts.header("dictionary", "RASProperties", "constant")
                    + f"RASModel        {ras or 'laminar'};\nturbulence      {'on' if ras else 'off'};\n"
                      "printCoeffs     on;\n"}
        if not ras:
            return {f: head + "simulationType  laminar;\n"}
        key = "model   " if self._since(8) else "RASModel"
        return {f: head + f"simulationType  RAS;\n\nRAS\n{{\n    {key}      {ras};\n    turbulence    on;\n"
                          "    printCoeffs   on;\n}\n"}

    def _newtonian(self, P) -> str:
        def value(name, dims, v):                   # foam-extend insists on the name and the dimensions
            return f"{name:<15} " + (f"{name} {dims} " if self.extend else "") + f"{v:.15g};\n"
        nu, temp = "[0 2 -1 0 0 0 0]", "[0 0 0 1 0 0 0]"
        text = (dicts.header("dictionary", self.transport_file, "constant")
                + ("viscosityModel  constant;" if self._since(10) else "transportModel  Newtonian;")
                + f"\n\n// nu = mu/rho = {P.mu:.15g}/{P.rho:.15g}\n" + value("nu", nu, P.mu / P.rho))
        if P.heat is not None:
            Q = P.heat
            text += ("\n// thermal expansion (0: no buoyancy) and its reference temperature\n"
                     + value("beta", "[0 0 0 -1 0 0 0]", P.beta) + value("TRef", temp, P.Tref)
                     + f"\n// Pr = mu Cp/k = {P.mu:.15g}*{Q.cp:.15g}/{Q.k:.15g}\n"
                     + value("Pr", "[0 0 0 0 0 0 0]", P.mu * Q.cp / Q.k)
                     + "// not used in laminar flow\n" + value("Prt", "[0 0 0 0 0 0 0]", 0.85))
        return text

    @staticmethod
    def _gravity(g, why: str = "") -> str:
        return (dicts.header("uniformDimensionedVectorField", "g", "constant") + why
                + "dimensions      [0 1 -2 0 0 0 0];\nvalue           (" + " ".join(f"{x:.15g}" for x in g) + ");\n")

    def boussinesq_scale(self, P) -> tuple[float, float]:
        """(S, M) with which a variable-density solver solves the Boussinesq equations.

        Gravity is multiplied by S and the thermal expansion divided by it: the buoyancy, their product, stays, and the
        density varies S times less everywhere else.  Heat capacity and conductivity are multiplied by M: the diffusivity
        stays, and the work of the pressure and of gravity, and the kinetic energy, vanish from the energy equation.

        S follows from the temperature difference dT of the model (P.dT): S = 1e4 beta dT lets the density vary by 1e-4.
        A fixed large S would drown a weak buoyancy in the rounding error of S g h, and the iteration would not settle."""
        if P.heat is None or not self.thermal_density:
            return 1.0, 1.0
        return max(1.0, LIGHT * abs(P.beta) * P.dT), HEAVY

    def _boussinesq_fluid(self, P, name: str) -> str:
        S, M = self.boussinesq_scale(P)
        Q = P.heat
        return (dicts.header("dictionary", name, "constant")
                + "// This solver has a variable density.  To solve the Boussinesq equations, as Elmer does, the thermal\n"
                  f"// expansion is divided by S = {S:g} and the gravity multiplied by it (constant/g), so the density varies\n"
                  f"// in the weight only; the heat capacity and the conductivity are multiplied by M = {M:g}, so the work of\n"
                  "// the pressure and the kinetic energy do not heat the fluid.  The temperature and the flow stay the same.\n"
                  "thermoType\n{\n    type            heRhoThermo;\n    mixture         pureMixture;\n"
                  "    transport       const;\n    thermo          eConst;\n    equationOfState Boussinesq;\n"
                  "    specie          specie;\n    energy          sensibleInternalEnergy;\n}\n\n"
                  "mixture\n{\n    specie\n    {\n        molWeight       28.9;\n    }\n"
                  f"    equationOfState\n    {{\n        rho0            {P.rho:.15g};\n        T0              {P.Tref:.15g};\n"
                  f"        beta            {P.beta / S:.15g};\n    }}\n"
                  f"    thermodynamics\n    {{\n        Cv              {Q.cp * M:.15g};\n        Hf              0;\n"
                  "        hf              0;\n    }\n"
                  f"    transport\n    {{\n        mu              {P.mu:.15g};\n"
                  f"        Pr              {P.mu * Q.cp / Q.k:.15g};\n    }}\n}}\n")

    # ------------------------------------------------------------------------------------------------------ heat source
    def sources(self, P) -> tuple[str, str, str] | None:
        """(folder, file name, text) of the heat sources and the volume forces of the domains, None without any."""
        Q = P.heat or P
        if self.extend:
            return None
        body, heavy = "", P.heat is not None and self.thermal_density
        for d, q in sorted(Q.sources.items()):
            if q:
                per = self.boussinesq_scale(P)[1] if heavy else 1 / (Q.rho * Q.cp)
                body += self._source(f"heatSource_dom{d}", "scalar", d, self.equation(P, "T"), f"{q * per:.15g}")
        for d, f in sorted(P.forces.items()):
            if any(f):
                value = "(" + " ".join(f"{x / (1 if heavy else P.rho):.15g}" for x in f) + ")"
                body += self._source(f"volumeForce_dom{d}", "vector", d, "U", value)
        if not body:
            return None
        folder, f = ("constant", "fvModels") if self._since(9) else ("system", "fvOptions")
        return folder, f, dicts.header("dictionary", f, folder) + body

    def _source(self, label: str, kind: str, domain: int, name: str, rate: str) -> str:
        """An explicit source per volume in the equation *name* of one domain."""
        zone = f"    cellZone        dom{domain};\n"
        if self._since(8):
            return (f"{label}\n{{\n    type            semiImplicitSource;\n"
                    + ("    selectionMode   cellZone;\n" if not self._since(13) else "") + zone
                    + f"    volumeMode      specific;\n    sources\n    {{\n        {name}\n        {{\n"
                      f"            explicit    {rate};\n            implicit    0;\n        }}\n    }}\n}}\n\n")
        entry = ("    selectionMode   cellZone;\n" + zone + "    volumeMode      specific;\n    injectionRateSuSp\n"
                 f"    {{\n        {name:<7} ({rate} 0);\n    }}\n")
        # Foundation 4 and OpenCFD v1606 and v1612 want the settings in a sub-dictionary; the later ones accept it
        if self.family == "Foundation" or self.version < 1712:
            entry = (f"    {kind}SemiImplicitSourceCoeffs\n    {{\n"
                     + "".join(f"    {line}\n" for line in entry.splitlines()) + "    }\n")
        return f"{label}\n{{\n    type            {kind}SemiImplicitSource;\n" + entry + "}\n\n"

    # ----------------------------------------------------------------------------------------- the pressure of a buoyant flow
    def pressure_unit(self, P) -> tuple[float, str]:
        """(value written for 1 m^2/s^2 of kinematic pressure, dimensions of the pressure fields)."""
        if P.heat is not None and self.thermal_density:
            return P.rho, "[1 -1 -2 0 0 0 0]"
        return 1.0, "[0 2 -2 0 0 0 0]"

    def wall_pressure(self, P) -> str:
        """The pressure condition where the velocity is given."""
        if P.heat is None:
            return "type zeroGradient;"
        if self.extend:
            return "type buoyantPressure;\nrho rhok;\nvalue uniform 0;"
        return "type fixedFluxPressure;\nvalue uniform 0;"

    @property
    def open_buoyant_flow(self) -> bool:
        """A pressure can be given on the boundary of a buoyant flow (foam-extend: where the solver solves for p itself)."""
        return not self.extend or self.version < 5

    def fixed_pressure(self, P, p, centres) -> str:
        """The condition where the kinematic pressure p, without the weight of the fluid at rest, is given at the faces."""
        unit = self.pressure_unit(P)[0]
        if P.heat is None or not any(P.g):
            return f"type fixedValue;\nvalue {dicts.field_value(p * unit, len(p))};"
        total = (p + centres @ [x * self.boussinesq_scale(P)[0] for x in P.g]) * unit
        if self.extend:
            return f"type fixedValue;\nvalue {dicts.field_value(total, len(p))};"
        # p_rgh = p - rho g.x with the density of the fluid on the boundary, which depends on its temperature
        return (f"type prghPressure;\nrho {'rho' if self.thermal_density else 'rhok'};\np {dicts.field_value(total, len(p))};\n"
                f"value {dicts.field_value(p * unit, len(p))};")

    def pressure_field(self, P) -> str:
        """The pressure field that the solver writes."""
        return "p_rgh" if P.heat is not None and self.extend and self.version >= 5 else "p"

    def kinematic_pressure(self, P, p, centres, T=None):
        """p/rho without the weight of the fluid at rest, from the solver's pressure field and temperature at the cell
        centres."""
        if P.heat is None:
            return p
        weight = centres @ [x * self.boussinesq_scale(P)[0] for x in P.g]
        if self.pressure_field(P) == "p_rgh":           # the weight of all the fluid is out of it: put the buoyancy back
            return p - P.beta * (T - P.Tref) * weight
        return p / self.pressure_unit(P)[0] - weight


OPENCFD = FoamDialect("OpenCFD", 2606)
FOUNDATION = FoamDialect("Foundation", 14)


def identify(folder: str, bashrc: str = "", api: str = "") -> tuple[str, str]:
    """(family, version) of an installation from the name of its folder, its etc/bashrc and its META-INFO/api-info
    (which only OpenCFD's versions have)."""
    def setting(key):
        m = re.search(rf"(?m)^\s*export {key}=['\"]?([\w.+-]+)", bashrc)
        return m[1] if m else ""
    version, base = setting("WM_PROJECT_VERSION"), re.split(r"[\\/]", folder.rstrip("\\/"))[-1]
    if not version:
        m = re.search(r"(?i)(?:foam(?:-extend)?-?)?(v?\d+(?:\.[\dx]+)*\+?|dev)$", base)
        version = m[1] if m else base
    if setting("WM_PROJECT") == "foam" or setting("WM_FORK") == "extend" or "extend" in base.lower():
        return "foam-extend", version
    m = re.search(r"api=(\d+)", api)
    if m or re.fullmatch(r"v?\d{4}\+?|v[\d.]+\+?", version):
        number = re.fullmatch(r"v?(\d{4})\+?", version)
        return "OpenCFD", "v" + (number[1] if number else m[1] if m else version.lstrip("v"))
    return "Foundation", version


def dialect_for(family: str, version: str) -> FoamDialect:
    m = re.match(r"v?(\d+(?:\.\d+)?)", version)
    if m is None:
        return FoamDialect(family, DEV)             # "dev", a branch name
    return FoamDialect(family, float(m[1]) if family == "foam-extend" else int(float(m[1])))
