"""Tests of the PorePy bridge of TPSA: conversion of vectorial conditions, errors that
follow ``pp.Tpsa``, the class relations of ``mpxa.Tpsa`` and ``mpxa.TpsaAd``, and a
solved system assembled from mpxa's and from PorePy's matrices."""

import numpy as np
import porepy as pp
import pytest
import scipy.sparse as sps
import scipy.sparse.linalg as spla

import mpxa

from test_tpsa import MATRIX_KEYS, _discretize

DIRICHLET, NEUMANN, ROBIN = 0, 1, 2


def _grid(shape: list[int]) -> pp.Grid:
    sd = pp.CartGrid(shape)
    sd.compute_geometry()
    return sd


def test_conversion_of_hand_made_conditions():
    sd = _grid([2, 2])
    nd, nf = sd.dim, sd.num_faces
    boundary = sd.get_boundary_faces()
    bc = pp.BoundaryConditionVectorial(sd, boundary, "dir")
    # Face boundary[0]: Neumann in y only. Face boundary[1]: Robin in both components,
    # with different weights. The rest stays Dirichlet.
    f_neu, f_rob = boundary[0], boundary[1]
    bc.is_dir[1, f_neu] = False
    bc.is_neu[1, f_neu] = True
    bc.is_dir[:, f_rob] = False
    bc.is_rob[:, f_rob] = True
    bc.robin_weight[:, :, f_rob] = np.diag([3.0, 5.0])

    codes, weights = mpxa.convert_bc_vectorial_to_mpxa(bc, nd)

    assert codes.dtype == np.int32 and codes.shape == (nd * nf,)
    assert weights.dtype == np.float64 and weights.shape == (nd * nf,)
    expected = np.full(nd * nf, DIRICHLET, dtype=np.int32)
    expected[nd * f_neu + 1] = NEUMANN
    expected[nd * f_rob : nd * f_rob + 2] = ROBIN
    np.testing.assert_array_equal(codes, expected)
    assert weights[nd * f_rob] == 3.0 and weights[nd * f_rob + 1] == 5.0
    # PorePy's default weight is the identity; the other faces keep it.
    others = np.ones(nd * nf, dtype=bool)
    others[nd * f_rob : nd * f_rob + 2] = False
    np.testing.assert_array_equal(weights[others], 1.0)


def test_conversion_without_robin_gives_no_weights():
    sd = _grid([2, 2, 2])
    bc = pp.BoundaryConditionVectorial(sd)
    codes, weights = mpxa.convert_bc_vectorial_to_mpxa(bc, sd.dim)
    assert weights is None
    boundary = sd.get_boundary_faces()
    mask = np.zeros(sd.num_faces, dtype=bool)
    mask[boundary] = True
    np.testing.assert_array_equal(
        codes.reshape(-1, 3)[mask], np.full((boundary.size, 3), NEUMANN)
    )


def _robin_conditions(sd: pp.Grid) -> pp.BoundaryConditionVectorial:
    bc = pp.BoundaryConditionVectorial(sd, sd.get_boundary_faces(), "dir")
    f = sd.get_boundary_faces()[0]
    bc.is_dir[:, f] = False
    bc.is_rob[:, f] = True
    bc.robin_weight[:, :, f] = np.eye(sd.dim)
    return bc


def _non_trivial_basis(sd):
    bc = _robin_conditions(sd)
    bc.basis[0, 1, bc.is_rob[0].nonzero()[0][0]] = 0.5
    return bc


def _non_diagonal_weight(sd):
    bc = _robin_conditions(sd)
    bc.robin_weight[0, 1, bc.is_rob[0].nonzero()[0][0]] = 0.5
    return bc


def _mixed_robin(sd):
    bc = _robin_conditions(sd)
    bc.is_rob[1, bc.is_rob[0].nonzero()[0][0]] = False
    bc.is_dir[1, bc.is_rob[0].nonzero()[0][0]] = True
    return bc


@pytest.mark.parametrize("shape", [[2, 2], [2, 2, 2]])
@pytest.mark.parametrize(
    "make", [_non_trivial_basis, _non_diagonal_weight, _mixed_robin]
)
def test_unsupported_conditions_raise_like_pp_tpsa(shape, make):
    sd = _grid(shape)
    bc = make(sd)
    mu = np.ones(sd.num_cells)

    with pytest.raises(NotImplementedError):
        _discretize(pp.Tpsa, sd, mu, bc)
    with pytest.raises(NotImplementedError):
        _discretize(mpxa.Tpsa, sd, mu, bc)
    with pytest.raises(NotImplementedError):
        mpxa.convert_bc_vectorial_to_mpxa(bc, sd.dim)


def test_one_dimensional_grid_is_not_implemented():
    """``pp.Tpsa.ndof`` states the contract (NotImplementedError);
    ``pp.Tpsa.discretize`` fails with an incidental IndexError, which is not copied."""
    sd = pp.CartGrid([3])
    sd.compute_geometry()
    bc = pp.BoundaryConditionVectorial(sd)
    with pytest.raises(NotImplementedError):
        pp.Tpsa("m").ndof(sd)
    with pytest.raises(NotImplementedError, match="2d and 3d"):
        _discretize(mpxa.Tpsa, sd, np.ones(sd.num_cells), bc)


def test_integer_shear_modulus_is_accepted():
    sd = _grid([2, 2])
    bc = pp.BoundaryConditionVectorial(sd, sd.get_boundary_faces(), "dir")
    mu = np.arange(1, sd.num_cells + 1)
    data = {
        pp.PARAMETERS: {
            "m": {
                "fourth_order_tensor": pp.FourthOrderTensor(mu, np.ones(sd.num_cells)),
                "bc": bc,
            }
        },
        pp.DISCRETIZATION_MATRICES: {"m": {}},
    }
    # Whatever dtype PorePy keeps, the bridge converts as needed and the result matches.
    data[pp.PARAMETERS]["m"]["fourth_order_tensor"].mu = mu
    mpxa.Tpsa("m").discretize(sd, data)
    expected = _discretize(pp.Tpsa, sd, mu.astype(float), bc)
    for key in MATRIX_KEYS:
        diff = abs(data[pp.DISCRETIZATION_MATRICES]["m"][key] - expected[key])
        assert diff.max() <= 1e-12 * max(abs(expected[key]).max(), 1.0), key


@pytest.mark.parametrize("shape", [[2, 2], [2, 2, 2]])
def test_tpsa_is_a_pp_tpsa_with_the_same_entities(shape):
    sd = _grid(shape)
    nd = sd.dim
    mine, theirs = mpxa.Tpsa("m"), pp.Tpsa("m")
    assert isinstance(mine, pp.Tpsa)
    assert mine.ndof(sd) == theirs.ndof(sd)
    for key in MATRIX_KEYS:
        name = {
            "solid_mass_displacement": "mass_displacement",
            "solid_mass_total_pressure": "mass_total_pressure",
            "stress": "stress_displacement",
            "rotation_rotation": "rotation_rotation",
        }.get(key, key)
        assert mine.get_row_entities(name, nd) == theirs.get_row_entities(name, nd)
        assert mine.get_col_entities(name, nd) == theirs.get_col_entities(name, nd)
        assert getattr(mine, f"{name}_matrix_key") == getattr(
            theirs, f"{name}_matrix_key"
        )


@pytest.mark.parametrize("shape", [[2, 2], [2, 2, 2]])
def test_tpsa_ad_has_the_attributes_of_pp_tpsa_ad(shape):
    sd = _grid(shape)
    mdg = pp.MixedDimensionalGrid()
    mdg.add_subdomains(sd)
    subdomains = mdg.subdomains()
    expected = pp.ad.TpsaAd("m", subdomains, sd.dim)
    actual = mpxa.TpsaAd("m", subdomains, sd.dim)

    public = {n for n in vars(expected) if not n.startswith("_")}
    assert public <= set(vars(actual))
    assert isinstance(actual, pp.ad.TpsaAd)
    assert isinstance(actual._discretization, mpxa.Tpsa)
    for name in public:
        assert callable(getattr(actual, name)) == callable(getattr(expected, name))
        if not callable(getattr(expected, name)):
            assert getattr(actual, name) == getattr(expected, name), name
    assert actual._name == expected._name


def _solve(cls, sd: pp.Grid, mu, lmbda, bc, bc_values):
    """Assemble the system of the ``pp.Tpsa`` docstring example from the matrices of
    ``cls`` and solve it. Returns displacement, rotation and solid pressure."""
    data = {
        pp.PARAMETERS: {
            "m": {"fourth_order_tensor": pp.FourthOrderTensor(mu, lmbda), "bc": bc}
        },
        pp.DISCRETIZATION_MATRICES: {"m": {}},
    }
    cls("m").discretize(sd, data)
    matrices = data[pp.DISCRETIZATION_MATRICES]["m"]
    nd, nc = sd.dim, sd.num_cells
    nr = 1 if nd == 2 else 3
    div_scalar = sd.divergence(dim=1)
    div_vector = sd.divergence(dim=nd)
    div_rot = sd.divergence(dim=nr)
    m = matrices
    face_discr = sps.block_array(
        [
            [m["stress"], m["stress_rotation"], m["stress_total_pressure"]],
            [m["rotation_displacement"], m["rotation_rotation"], None],
            [m["solid_mass_displacement"], None, m["solid_mass_total_pressure"]],
        ],
        format="csr",
    )
    div = sps.block_diag([div_vector, div_rot, div_scalar], format="csr")
    # The boundary data of the rotation is zero, so only the displacement columns
    # remain.
    rhs_matrix = sps.vstack(
        [
            m["bound_stress"],
            m["bound_rotation_displacement"],
            m["bound_mass_displacement"],
        ],
        format="csr",
    )
    b = -div @ rhs_matrix @ bc_values.ravel("F")
    accum = sps.block_diag(
        [
            sps.csr_array((nc * nd, nc * nd)),
            sps.diags_array(np.tile(1.0 / mu, (nr, 1)).T.ravel()),
            sps.diags_array(1.0 / lmbda),
        ],
        format="csr",
    )
    x = spla.spsolve(div @ face_discr - accum, b)
    return x[: nd * nc], x[nd * nc : nd * nc + nr * nc], x[nd * nc + nr * nc :]


@pytest.mark.parametrize("shape", [[4, 3], [3, 3, 2]])
def test_assembled_system_gives_the_same_solution(shape):
    sd = _grid(shape)
    nd, nf = sd.dim, sd.num_faces
    rng = np.random.default_rng(11)
    mu = rng.uniform(0.5, 2.0, sd.num_cells)
    lmbda = rng.uniform(0.5, 2.0, sd.num_cells)

    # Dirichlet on faces with a normal in x, Neumann elsewhere, non-zero data.
    boundary = sd.get_boundary_faces()
    dirichlet = boundary[np.abs(sd.face_normals[0, boundary]) > 0]
    bc = pp.BoundaryConditionVectorial(sd, dirichlet, "dir")
    # On two Dirichlet faces only the normal component (x) stays
    # Dirichlet and the others become Neumann: components of one face with different
    # types.
    mixed = dirichlet[:2]
    bc.is_dir[1:, mixed] = False
    bc.is_neu[1:, mixed] = True
    values = np.zeros((nd, nf))
    values[:, boundary] = rng.uniform(-1.0, 1.0, (nd, boundary.size))

    expected = _solve(pp.Tpsa, sd, mu, lmbda, bc, values)
    actual = _solve(mpxa.Tpsa, sd, mu, lmbda, bc, values)
    for a, e in zip(actual, expected):
        scale = np.max(np.abs(e))
        assert scale > 0
        np.testing.assert_allclose(a, e, rtol=0, atol=1e-10 * scale)
