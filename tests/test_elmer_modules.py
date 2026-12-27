"""Which ElementAssembly library Studio uses: the one shipped with Elmer, or one compiled here."""
import os
import shutil
from types import SimpleNamespace

import pytest

from elmerstudio.core import elmer_modules as M

NAME = "ElementAssembly"


@pytest.fixture
def elmer(tmp_path, monkeypatch):
    """An Elmer that ships the module with its source, on a machine without a compiler."""
    lib, src = (tmp_path / "share" / "elmersolver" / d for d in ("lib", "src"))
    lib.mkdir(parents=True)
    src.mkdir()
    (lib / ("StatCurrentSolve" + M.SUFFIX)).write_bytes(b"")
    (lib / (NAME + M.SUFFIX)).write_bytes(b"")
    solver = tmp_path / "ElmerSolver"
    solver.write_bytes(b"")
    shutil.copy(os.path.join(M.SOURCES, NAME + ".F90"), src)
    monkeypatch.setenv("ELMERSTUDIO_DATA", str(tmp_path / "data"))
    compiled = []

    def none(name, *_):
        compiled.append(name)
        raise M.ModuleMissing("no compiler")
    monkeypatch.setattr(M, "_compile", none)
    inst = SimpleNamespace(home=str(tmp_path), bin=str(tmp_path / "bin"), solver=str(solver), build_tree=False)
    return SimpleNamespace(inst=inst, source=src / (NAME + ".F90"), lib=lib, compiled=compiled)


def edit(path, old, new):
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


def test_the_shipped_module_is_used_as_it_is(elmer):
    elmer.source.write_bytes(elmer.source.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert M.find(NAME, elmer.inst) == NAME and not elmer.compiled


def test_another_version_is_compiled_if_possible(elmer, monkeypatch):
    edit(elmer.source, "Few = 200", "Few = 100")
    assert M.find(NAME, elmer.inst) == NAME and elmer.compiled                # no compiler: it still reads the same files
    monkeypatch.setattr(M, "_compile", lambda name, src, out, inst: None)
    assert M.find(NAME, elmer.inst).endswith("/" + NAME)


def test_a_module_that_reads_other_files_is_refused(elmer):
    edit(elmer.source, "Magic = ", "Magic = 9")
    with pytest.raises(M.ModuleMissing):
        M.find(NAME, elmer.inst)


def test_without_a_shipped_module_there_is_nothing_to_fall_back_on(elmer):
    (elmer.lib / (NAME + M.SUFFIX)).unlink()
    with pytest.raises(M.ModuleMissing):
        M.find(NAME, elmer.inst)


def test_the_module_keeps_to_fortrans_line_length():
    """gfortran 11, which builds the Linux packages, refuses lines of more than 132 characters."""
    from pathlib import Path

    import elmerstudio
    for f in (Path(elmerstudio.__file__).parent / "elmer_modules").glob("*.F90"):
        assert not [k for k, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1) if len(line) > 132], f.name
