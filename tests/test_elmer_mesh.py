"""The Elmer mesh writer names the element behind every boundary face, whatever the element's order."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from elmerstudio.core.elmer_mesh import FACES, ElmerMesh  # noqa: E402

FACE_TYPE = {1: 101, 2: 202, 3: 303, 4: 404}


@pytest.mark.parametrize("code", [202, 203, 303, 306, 404, 408, 409, 504, 510, 605, 613, 706, 715, 808, 820])
def test_every_face_names_its_element(code, tmp_path):
    """A face without its element leaves Elmer to guess which way is outward, and Elmer's development version of
    12-2026 crashes on it (seen with pressure on 15-node wedges)."""
    k = code % 100
    m = ElmerMesh()
    m.nodes = np.random.default_rng(1).random((2 * k, 3))
    m.bulk = [(1, code, np.arange(1, 2 * k + 1).reshape(2, k))]             # two elements that share nothing
    faces = [(n, f) for n, fs in FACES[code // 100].items() for f in fs]
    assert len(faces) == {2: 2, 3: 3, 4: 4, 5: 4, 6: 5, 7: 5, 8: 6}[code // 100]
    m.boundary = [(1, FACE_TYPE[n], np.array([f]) + 1 + e * k) for e in (0, 1) for n, f in faces]
    m.write(str(tmp_path))
    rows = [line.split() for line in (tmp_path / "mesh.boundary").read_text().splitlines()]
    assert [r[2:4] for r in rows] == [["1", "0"]] * len(faces) + [["2", "0"]] * len(faces)
