"""Comparison of ``mpxa.Tpsa`` with ``pp.Tpsa`` on the matrices of the discretization,
and of the sharing of memory between the C++ output and the SciPy matrices."""

import numpy as np
import porepy as pp
import pytest
import scipy.sparse as sps

import mpxa
from mpxa import _mpxa
from tpsa_cases import CASES, DIRICHLET, ROBIN, boundary_conditions_of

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
        for wrapped, raw in (
            (matrix.data, data),
            (matrix.indices, indices),
            (matrix.indptr, indptr),
        ):
            # An empty array has no memory to share.
            assert wrapped.size == 0 or np.shares_memory(wrapped, raw), key


# ---------------------------------------------------------------------------
# Comparison with pp.Tpsa and properties of the matrices on the cases of tpsa_cases
# ---------------------------------------------------------------------------

DIRICHLET_KEYS = MATRIX_KEYS[:7]
CASE_IDS = [c.name for c in CASES]
# (matrix, components per face, components per cell)
PATTERNS = [
    ("stress", "nd", "nd"),
    ("stress_rotation", "nd", "nr"),
    ("stress_total_pressure", "nd", "1"),
    ("rotation_displacement", "nr", "nd"),
    ("rotation_rotation", "nr", "nr"),
    ("solid_mass_displacement", "1", "nd"),
    ("solid_mass_total_pressure", "1", "1"),
]


def _mpxa_matrices(case) -> dict[str, sps.csr_matrix]:
    sd = case.grid
    return _discretize(mpxa.Tpsa, sd, case.mu, boundary_conditions_of(case))


def _sizes(sd: pp.Grid) -> dict[str, int]:
    return {"nd": sd.dim, "nr": 1 if sd.dim == 2 else 3, "1": 1}


def _divergence(sd: pp.Grid, m: int) -> sps.csr_matrix:
    """Divergence of face quantities with m components per face: the sum over the faces
    of a cell of the face value times the sign of the face in the cell. A face quantity
    is a flux, so no face areas or volumes enter."""
    return sps.kron(sps.csr_array(sd.cell_faces).T, sps.identity(m)).tocsr()


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_matrices_equal_pp_tpsa_on_all_cases(case):
    """All entries of the seven face matrices (ten with conditions) equal PorePy's."""
    sd = case.grid
    bc = boundary_conditions_of(case)
    # A Robin weight 0 gives an infinite coefficient 1 / alpha in PorePy, which enters
    # as 2 |k| / (... + inf) = 0.
    with np.errstate(divide="ignore"):
        expected = _discretize(pp.Tpsa, sd, case.mu, bc)
        actual = _discretize(mpxa.Tpsa, sd, case.mu, bc)
    for key in MATRIX_KEYS if case.with_conditions else DIRICHLET_KEYS:
        _assert_close(actual[key], expected[key], f"{case.name} {key}")


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_face_rows_couple_only_the_cells_of_the_face(case):
    """Two-point stencil: a row of a face couples the cells of the face only, and a
    boundary matrix only the data of the same face."""
    sd = case.grid
    size = _sizes(sd)
    adjacency = sps.csr_array(abs(sd.cell_faces))
    actual = _mpxa_matrices(case)
    for key, rows, cols in PATTERNS:
        allowed = sps.kron(adjacency, np.ones((size[rows], size[cols]))).tocsr()
        pattern = (abs(actual[key]) > 0).astype(float)
        outside = pattern - pattern.multiply(allowed)
        outside.eliminate_zeros()
        assert outside.nnz == 0, key
    for key, rows in [
        ("bound_stress", "nd"),
        ("bound_rotation_displacement", "nr"),
        ("bound_mass_displacement", "1"),
    ]:
        coo = actual[key].tocoo()
        assert np.all(coo.row // size[rows] == coo.col // sd.dim), key


def _relative_difference(a, b, scale=None) -> float:
    diff = abs(a - b).max() if (a - b).nnz else 0.0
    if scale is None:
        scale = max(abs(a).max(), abs(b).max(), 1e-300)
    return diff / scale


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_couplings_are_adjoint_and_operators_symmetric_definite(case):
    """Lemma 5.9: the pressure and rotation couplings are transposed of the displacement
    couplings (5.43, 5.44), the stress operator is symmetric negative definite and the
    solid mass operator symmetric negative semidefinite."""
    sd = case.grid
    nr = _sizes(sd)["nr"]
    m = _mpxa_matrices(case)
    div_u, div_r, div_p = (
        _divergence(sd, sd.dim),
        _divergence(sd, nr),
        _divergence(sd, 1),
    )

    scale = max(
        abs(m["stress_total_pressure"]).max(), abs(m["solid_mass_displacement"]).max()
    )
    assert (
        _relative_difference(
            div_u @ m["stress_total_pressure"],
            -(div_p @ m["solid_mass_displacement"]).T,
            scale,
        )
        <= 1e-12
    )
    # In 3d, PorePy's rotation coupling is not adjoint where the conditions differ
    # between the components of a face (rollers) or carry component-wise Robin weights:
    # its filters of the conditions act per column in stress_rotation and per row in
    # rotation_displacement. mpxa reproduces PorePy; the relation is checked elsewhere.
    pp_limit = (
        sd.dim == 3
        and case.with_conditions
        and (case.name.endswith("roller") or case.name.endswith("robin"))
    )
    if not pp_limit:
        scale = max(
            abs(m["stress_rotation"]).max(), abs(m["rotation_displacement"]).max()
        )
        assert (
            _relative_difference(
                div_u @ m["stress_rotation"],
                (div_r @ m["rotation_displacement"]).T,
                scale,
            )
            <= 1e-12
        )

    stress_op = (div_u @ m["stress"]).toarray()
    mass_op = (div_p @ m["solid_mass_total_pressure"]).toarray()
    for op, definite in ((stress_op, True), (mass_op, False)):
        top = abs(op).max()
        assert abs(op - op.T).max() <= 1e-12 * top
        largest = np.linalg.eigvalsh(0.5 * (op + op.T)).max()
        if definite:
            assert largest < -1e-12 * top
        else:
            assert largest <= 1e-12 * top


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_constant_displacement_with_boundary_data_is_exact(case):
    """A constant displacement u with Dirichlet data u and Neumann data 0 has zero
    stress, the rotation flux u x N and the mass flux u . N on every face (Robin faces
    excepted: PorePy's Robin coefficient does not keep a constant displacement stress
    free)."""
    sd = case.grid
    nd, nf, nc = sd.dim, sd.num_faces, sd.num_cells
    m = _mpxa_matrices(case)
    translation = np.array([0.7, -1.3, 2.1])[:nd]
    u = np.tile(translation, nc)
    data = np.where(case.types == DIRICHLET, translation[:, None], 0.0)
    g = data.ravel("F")

    sigma = (m["stress"] @ u + m["bound_stress"] @ g).reshape(nf, nd)
    tau = m["rotation_displacement"] @ u + m["bound_rotation_displacement"] @ g
    ups = m["solid_mass_displacement"] @ u + m["bound_mass_displacement"] @ g

    normals = sd.face_normals[:nd].T
    if nd == 2:
        cross = translation[0] * normals[:, 1] - translation[1] * normals[:, 0]
        cross = cross[:, None]
    else:
        cross = np.cross(translation, normals)
    robin = np.any(case.types == ROBIN, axis=0)
    keep = ~robin
    assert keep.any()
    scale = 2.1 * abs(m["stress"]).max()
    np.testing.assert_allclose(sigma[keep], 0.0, atol=1e-12 * scale)
    face_scale = 2.1 * sd.face_areas[keep]
    nr = cross.shape[1]
    err_tau = np.abs(tau.reshape(nf, nr)[keep] - cross[keep]).max(axis=1)
    assert np.all(err_tau <= 1e-12 * face_scale)
    err_ups = np.abs(ups[keep] - normals[keep] @ translation)
    assert np.all(err_ups <= 1e-12 * face_scale)
