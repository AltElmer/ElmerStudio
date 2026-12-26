"""Solvers that Elmer Studio adds to an OpenFOAM that lacks them.

foam-extend's solvers for the temperature have no source term (HEAT).  Its turbulence models write the transposed part of
the stress as grad(U) & grad(nuEff), a product of two cell gradients.  With wall functions simpleFoam then diverges, for
k-epsilon and SST, at every relaxation and with every limiter tried on 5.0; without the term it converges.  STRESS puts the divergence of nuEff dev(grad(U)^T) there, the same term in conservative form, as
OpenCFD and the Foundation have it.

The source code comes with the installation, so Studio copies the solver, changes the equation, and compiles it with
foam-extend's own ``wmake``, once per installation, into Studio's data folder.  Nothing in the installation is changed.
"""
from __future__ import annotations

import os
import re
import shlex

from ... import solvers

HEAT, STRESS = "WithHeatSource", "WithConservativeStress"
STRESS_SCHEME = "div((nuEff*dev(T(grad(U)))))"

FIELD = """
    // added by Elmer Studio: Q/(rho Cp), K/s, per cell
    volScalarField heatSource
    (
        IOobject("heatSource", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
        mesh
    );
"""


def folder(inst) -> str:
    """Where the added solvers of this installation are."""
    name = re.sub(r"[^\w.-]+", "-", f"{inst.dialect.name}-{inst.root}").strip("-").lower()
    return os.path.join(solvers.data_dir(), "solvers", "openfoam", name)


def program(inst, name: str) -> str | None:
    """The compiled solver as the OpenFOAM's shell sees it; None when it has not been compiled."""
    path = os.path.join(folder(inst), "bin", name)
    return shlex.quote(inst.posix_path(path)) if os.path.isfile(path) else None


def write_script(inst, name: str) -> str:
    """The shell script that makes *name* from the installation's own solver; the command that runs it."""
    heat, d = name.endswith(HEAT), folder(inst)
    app = name.removesuffix(HEAT).removesuffix(STRESS)
    if heat:
        what, mark = "a heat source", "- heatSource"
        edit = r"s/(- *fvm::laplacian\((DT|kappaEff), *T\))/\1 - heatSource/"
        more = f"cat >> createFields.H <<'END'\n{FIELD}END\n"
    else:
        what, mark, more = "the turbulent stress in conservative form", "fvc::div(turbulence->nuEff", ""
        edit = (r"s/turbulence->divDevReff\(\)/(- fvm::laplacian(turbulence->nuEff(), U) "
                rf'- fvc::div(turbulence->nuEff()*dev(fvc::grad(U)().T()), "{STRESS_SCHEME}"))/')
    os.makedirs(os.path.join(d, "bin"), exist_ok=True)
    text = f'''# made by Elmer Studio: {app} of this installation, with {what}
set -e
out={shlex.quote(inst.posix_path(d))}
src=$(find "$WM_PROJECT_DIR/applications/solvers" -type d -name {app} | head -1)
if [ -z "$src" ]; then echo "--> FOAM FATAL ERROR:"; echo "the source code of {app} is not in $WM_PROJECT_DIR"; echo; exit 1; fi
rm -rf "$out/{name}"
cp -r "$src" "$out/{name}"
cd "$out/{name}"
rm -rf Make/linux* Make/darwin*
sed -i -E '{edit}' *.C *.H
if ! grep -qF -- '{mark}' *.C *.H; then echo "--> FOAM FATAL ERROR:"; echo "the equation of {app} is not the expected one"; echo; exit 1; fi
{more}sed -i -E "s|^EXE *=.*|EXE = $out/bin/{name}|" Make/files
wmake
test -x "$out/bin/{name}"
'''
    path = os.path.join(d, f"{name}.sh")
    with open(path, "w", newline="\n") as f:
        f.write(text)
    return f"bash {shlex.quote(inst.posix_path(path))}"
