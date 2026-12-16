"""Comparison of ``mpxa.Tpsa`` with ``pp.Tpsa`` on the matrices of the discretization,
and of the sharing of memory between the C++ output and the SciPy matrices."""

import numpy as np
import porepy as pp
import pytest
import scipy.sparse as sps

import mpxa
from mpxa import _mpxa

MATRIX_KEYS = [
    "stress",
    "stress_rotation",
    "stress_total_pressure",
    "rotation_displacement",
    "rotation_rotation",
    "solid_mass_displacement",
    "solid_mass_total_pressure",
    "bound_stress",
    "bound_rotation_displacement",
    "bound_mass_displacement",
]

# Row-relative tolerance, and noise floor relative to the largest entry of the matrix.
RTOL = 1e-12
NOISE = 1e-15


def _grids() -> dict[str, pp.Grid]:
    grids = {
        "cart_2d": pp.CartGrid([3, 2], [1.5, 1.0]),
        "cart_3d": pp.CartGrid([2, 2, 3], [1.0, 1.0, 1.5]),
        "triangle_2d": pp.StructuredTriangleGrid([2, 2], [1.0, 1.0]),
        "tetra_3d": pp.StructuredTetrahedralGrid([2, 2, 2], [1.0, 1.0, 1.0]),
    }
    for g in grids.values():
        g.compute_geometry()
    return grids


GRIDS = _grids()


def _conditions(sd: pp.Grid, kind: str) -> pp.BoundaryConditionVectorial:
    nd = sd.dim
    bc = pp.BoundaryConditionVectorial(sd)
    if kind == "dirichlet":
        bc = pp.BoundaryConditionVectorial(sd, sd.get_boundary_faces(), "dir")
    elif kind == "neumann":
        bc = pp.BoundaryConditionVectorial(sd)
    elif kind == "mixed":
        faces = sd.get_boundary_faces()
        # Dirichlet in x and Neumann in the other components on faces of even index,
        # Neumann in x and Dirichlet elsewhere on the others.
        bc = pp.BoundaryConditionVectorial(sd, faces, "dir")
        for f in faces[::2]:
            bc.is_dir[1:nd, f] = False
            bc.is_neu[1:nd, f] = True
        for f in faces[1::2]:
            bc.is_dir[0, f] = False
            bc.is_neu[0, f] = True
    elif kind == "robin":
        faces = sd.get_boundary_faces()
        bc = pp.BoundaryConditionVectorial(sd, faces, "dir")
        rob = faces[::2]
        bc.is_dir[:, rob] = False
        bc.is_rob[:, rob] = True
        rng = np.random.default_rng(3)
        for f in rob:
            bc.robin_weight[:nd, :nd, f] = np.diag(rng.uniform(0.5, 2.0, nd))
    else:
        raise ValueError(kind)
    return bc


def _discretize(cls, sd, mu, bc):
    data = {
        pp.PARAMETERS: {
            "m": {
                "fourth_order_tensor": pp.FourthOrderTensor(mu, np.ones_like(mu)),
                "bc": bc,
            }
        },
        pp.DISCRETIZATION_MATRICES: {"m": {}},
    }
    discr = cls("m")
    discr.discretize(sd, data)
    return data[pp.DISCRETIZATION_MATRICES]["m"]


def _assert_close(actual: sps.spmatrix, expected: sps.spmatrix, label: str) -> None:
    assert actual.shape == expected.shape, label
    diff = abs(actual - expected).tocsr()
    scale = max(abs(expected).max() if expected.nnz else 0.0, 1e-300)
    # Row-relative: each row against its own largest expected entry, plus a noise floor
    # relative to the largest entry of the matrix.
    row_max = abs(expected).max(axis=1).toarray().ravel()
    row_err = diff.max(axis=1).toarray().ravel()
    allowed = RTOL * row_max + NOISE * scale
    assert np.all(row_err <= allowed), f"{label}: {np.max(row_err / allowed)}"


@pytest.mark.parametrize("kind", ["dirichlet", "neumann", "mixed", "robin"])
@pytest.mark.parametrize("name", list(GRIDS))
def test_matrices_equal_pp_tpsa(name, kind):
    sd = GRIDS[name]
    rng = np.random.default_rng(7)
    mu = rng.uniform(0.5, 3.0, sd.num_cells)
    bc = _conditions(sd, kind)

    expected = _discretize(pp.Tpsa, sd, mu, bc)
    actual = _discretize(mpxa.Tpsa, sd, mu, bc)

    for key in MATRIX_KEYS:
        assert isinstance(actual[key], sps.csr_matrix), key
        _assert_close(actual[key], expected[key], f"{name} {kind} {key}")
    # The four displacement reconstruction matrices are not computed.
    assert set(actual) == set(MATRIX_KEYS)


def test_matrices_share_memory_with_raw_binding(monkeypatch):
    """The SciPy matrices wrap the arrays of ``_mpxa.tpsa`` without a copy."""
    sd = GRIDS["cart_2d"]
    captured = {}
    original = _mpxa.tpsa

    def spy(*args):
        captured.update(original(*args))
        return captured

    monkeypatch.setattr(_mpxa, "tpsa", spy)
    result = _discretize(
        mpxa.Tpsa, sd, np.ones(sd.num_cells), _conditions(sd, "dirichlet")
    )
    assert set(captured) == set(MATRIX_KEYS)
    for key in MATRIX_KEYS:
        data, indices, indptr, _ = captured[key]
        matrix = result[key]
        for wrapped, raw in ((matrix.data, data), (matrix.indices, indices),
                             (matrix.indptr, indptr)):
            # An empty array has no memory to share.
            assert wrapped.size == 0 or np.shares_memory(wrapped, raw), key
