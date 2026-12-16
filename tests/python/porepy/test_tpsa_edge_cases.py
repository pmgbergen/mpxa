"""Edge cases of ``mpxa.Tpsa``: degenerate and unusual grids, repeated discretization in
one data dictionary, lifetime of the outputs, extreme parameters and conditions on
internal faces. Each is compared with ``pp.Tpsa`` where PorePy defines the result."""

import gc

import numpy as np
import porepy as pp
import pytest
import scipy.sparse as sps

import mpxa

from test_tpsa import MATRIX_KEYS, _assert_close, _conditions, _discretize


def _compare(sd, mu, bc, label=""):
    expected = _discretize(pp.Tpsa, sd, mu, bc)
    actual = _discretize(mpxa.Tpsa, sd, mu, bc)
    for key in MATRIX_KEYS:
        _assert_close(actual[key], expected[key], f"{label} {key}")
    return actual


def _cart(shape, physdims=None) -> pp.Grid:
    sd = pp.CartGrid(shape, physdims)
    sd.compute_geometry()
    return sd


@pytest.mark.parametrize("shape", [[1, 1], [1, 1, 1]], ids=["2d", "3d"])
@pytest.mark.parametrize("kind", ["dirichlet", "neumann", "mixed", "robin"])
def test_single_cell_grid(shape, kind):
    sd = _cart(shape, [1.0, 2.0, 3.0][: len(shape)])
    actual = _compare(sd, np.array([1.7]), _conditions(sd, kind), kind)
    # Every face is a boundary face and the cell is coupled to all of them.
    assert actual["stress"].shape == (sd.dim * sd.num_faces, sd.dim)
    assert sum(actual[key].nnz for key in MATRIX_KEYS) > 0


def _rotation(axis: int, angle: float) -> np.ndarray:
    """Rotation by ``angle`` about the x axis (0) or the y axis (1)."""
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.eye(3)
    i, j = [(1, 2), (0, 2)][axis]
    rotation[[i, i, j, j], [i, j, i, j]] = [c, -s, s, c]
    return rotation


def _grid_rotated_by(*rotations: np.ndarray) -> pp.Grid:
    sd = pp.CartGrid([3, 2], [1.5, 1.0])
    for rotation in rotations:
        sd.nodes = rotation @ sd.nodes
    sd.compute_geometry()
    return sd


@pytest.mark.parametrize("angle", [0.4, 1e-6], ids=["large", "small"])
@pytest.mark.parametrize("axis", [0, 1], ids=["about_x", "about_y"])
def test_2d_grid_tilted_out_of_the_xy_plane_is_rejected(axis, angle):
    sd = _grid_rotated_by(_rotation(axis, angle))
    mu = np.linspace(1.0, 2.0, sd.num_cells)
    with pytest.raises(ValueError, match="parallel to the xy plane"):
        _discretize(mpxa.Tpsa, sd, mu, _conditions(sd, "mixed"))


def test_2d_grid_in_a_plane_z_constant_is_accepted():
    sd = pp.CartGrid([3, 2], [1.5, 1.0])
    sd.nodes[2] += 7.0
    sd.compute_geometry()
    mu = np.linspace(1.0, 2.0, sd.num_cells)
    _compare(sd, mu, _conditions(sd, "mixed"))


def test_2d_grid_rotated_out_of_the_plane_and_back_is_accepted():
    # The z components of the normals are at round-off, not exactly zero.
    sd = _grid_rotated_by(_rotation(0, 0.4), _rotation(0, -0.4))
    mu = np.linspace(1.0, 2.0, sd.num_cells)
    _compare(sd, mu, _conditions(sd, "mixed"))


def test_rediscretization_replaces_the_matrices_in_the_same_dictionary():
    sd = _cart([3, 3])
    mu1 = np.full(sd.num_cells, 1.0)
    mu2 = np.linspace(2.0, 5.0, sd.num_cells)
    bc1 = _conditions(sd, "dirichlet")
    bc2 = _conditions(sd, "mixed")

    data = {pp.PARAMETERS: {"m": {}}, pp.DISCRETIZATION_MATRICES: {"m": {}}}
    discr = mpxa.Tpsa("m")

    def discretize(mu, bc):
        data[pp.PARAMETERS]["m"] = {
            "fourth_order_tensor": pp.FourthOrderTensor(mu, np.ones_like(mu)),
            "bc": bc,
        }
        discr.discretize(sd, data)
        return data[pp.DISCRETIZATION_MATRICES]["m"]

    first = dict(discretize(mu1, bc1))
    first_copies = {k: v.copy() for k, v in first.items()}
    second = dict(discretize(mu2, bc2))

    assert set(second) == set(first)
    for key in MATRIX_KEYS:
        # New objects; the old ones are valid and unchanged.
        assert second[key] is not first[key], key
        assert abs(first[key] - first_copies[key]).nnz == 0, key
        assert not np.shares_memory(first[key].data, second[key].data), key
    # The new matrices are PorePy's for the new data, and differ from the old ones.
    expected = _discretize(pp.Tpsa, sd, mu2, bc2)
    for key in MATRIX_KEYS:
        _assert_close(second[key], expected[key], key)
    assert abs(second["stress"] - first["stress"]).max() > 1e-3


def test_outputs_outlive_the_grid_and_the_data():
    sd = _cart([4, 3])
    mu = np.linspace(1.0, 3.0, sd.num_cells)
    bc = _conditions(sd, "robin")
    expected = _discretize(pp.Tpsa, sd, mu, bc)

    data = {
        pp.PARAMETERS: {
            "m": {
                "fourth_order_tensor": pp.FourthOrderTensor(mu, np.ones_like(mu)),
                "bc": bc,
            }
        },
        pp.DISCRETIZATION_MATRICES: {"m": {}},
    }
    mpxa.Tpsa("m").discretize(sd, data)
    matrices = data[pp.DISCRETIZATION_MATRICES]["m"]
    keep = {key: matrices[key] for key in MATRIX_KEYS}
    del matrices, data, sd, mu, bc
    gc.collect()
    # Overwrite freed memory that would otherwise be reused by a dangling view.
    junk = [np.full(10_000, -1.0) for _ in range(50)]
    for key in MATRIX_KEYS:
        _assert_close(keep[key], expected[key], key)
    del junk


@pytest.mark.parametrize("shape", [[3, 3], [2, 2, 2]], ids=["2d", "3d"])
def test_robin_weight_zero_is_neumann(shape):
    sd = _cart(shape)
    mu = np.full(sd.num_cells, 2.0)
    faces = sd.get_boundary_faces()
    robin = pp.BoundaryConditionVectorial(sd, faces, "dir")
    robin.is_dir[:, faces] = False
    robin.is_rob[:, faces] = True
    robin.robin_weight[:, :, faces] = 0.0
    neumann = pp.BoundaryConditionVectorial(sd)

    actual = _compare(sd, mu, robin, "robin_0")
    reference = _discretize(mpxa.Tpsa, sd, mu, neumann)
    for key in MATRIX_KEYS:
        _assert_close(actual[key], reference[key], key)


@pytest.mark.parametrize("shape", [[3, 3], [2, 2, 2]], ids=["2d", "3d"])
def test_huge_robin_weight_is_finite(shape):
    sd = _cart(shape)
    mu = np.full(sd.num_cells, 2.0)
    faces = sd.get_boundary_faces()
    bc = pp.BoundaryConditionVectorial(sd, faces, "dir")
    bc.is_dir[:, faces] = False
    bc.is_rob[:, faces] = True
    bc.robin_weight[:, :, faces] = 1e300 * np.eye(3)[: sd.dim, : sd.dim, None]
    actual = _discretize(mpxa.Tpsa, sd, mu, bc)
    for key in MATRIX_KEYS:
        assert np.all(np.isfinite(actual[key].data)), key
    # A very stiff Robin condition is a Dirichlet condition.
    dirichlet = _discretize(
        mpxa.Tpsa, sd, mu, pp.BoundaryConditionVectorial(sd, faces, "dir")
    )
    for key in ["stress", "stress_total_pressure", "solid_mass_displacement"]:
        _assert_close(actual[key], dirichlet[key], key)


@pytest.mark.parametrize("shape", [[3, 3], [2, 2, 2]], ids=["2d", "3d"])
def test_shear_modulus_contrast_of_1e12(shape):
    sd = _cart(shape)
    mu = np.where(np.arange(sd.num_cells) % 2 == 0, 1.0, 1e12)
    for kind in ["dirichlet", "mixed"]:
        _compare(sd, mu, _conditions(sd, kind), kind)


@pytest.mark.parametrize("shape", [[3, 3], [2, 2, 2]], ids=["2d", "3d"])
def test_conditions_on_internal_faces_are_ignored(shape):
    sd = _cart(shape)
    mu = np.linspace(1.0, 2.0, sd.num_cells)
    clean = _conditions(sd, "mixed")
    internal = np.setdiff1d(np.arange(sd.num_faces), sd.get_boundary_faces())
    assert internal.size > 0
    dirty = _conditions(sd, "mixed")
    # Neumann and Robin (with a weight) on some internal faces, mixed types on others.
    dirty.is_dir[:, internal] = False
    dirty.is_neu[:, internal] = True
    dirty.is_neu[:, internal[::3]] = False
    dirty.is_rob[:, internal[::3]] = True
    dirty.robin_weight[:, :, internal[::3]] = 7.0 * np.eye(sd.dim)[..., None]

    expected = _discretize(mpxa.Tpsa, sd, mu, clean)
    actual = _discretize(mpxa.Tpsa, sd, mu, dirty)
    for key in MATRIX_KEYS:
        assert abs(actual[key] - expected[key]).nnz == 0, key


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["dirichlet", "mixed"])
def test_large_grid_matches_pp_tpsa(kind):
    sd = _cart([300, 300])
    rng = np.random.default_rng(11)
    mu = rng.uniform(0.5, 3.0, sd.num_cells)
    bc = _conditions(sd, kind)
    expected = _discretize(pp.Tpsa, sd, mu, bc)
    actual = _discretize(mpxa.Tpsa, sd, mu, bc)
    for key in MATRIX_KEYS:
        diff = sps.linalg.norm(actual[key] - expected[key], ord="fro")
        scale = max(sps.linalg.norm(expected[key], ord="fro"), 1e-300)
        assert diff <= 1e-12 * scale, (key, diff / scale)
        assert (
            abs(actual[key] - expected[key]).max() <= 1e-12 * abs(expected[key]).max()
        )
