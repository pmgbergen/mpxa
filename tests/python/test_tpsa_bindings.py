"""Tests of the raw binding ``_mpxa.tpsa``: result layout, dtypes, ownership of the
returned arrays. Comparison with PorePy is in tests/python/porepy/test_tpsa.py.

The grids are PorePy Cartesian grids converted by the bridge, which is the only
convenient way to build a grid with geometry in Python.
"""

import gc

import numpy as np
import porepy as pp
import pytest
import scipy.sparse as sps

import mpxa
from mpxa import _mpxa

KEYS = {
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
}


def _grid(shape: list[int]) -> tuple[pp.Grid, _mpxa.Grid]:
    sd = pp.CartGrid(shape)
    sd.compute_geometry()
    return sd, mpxa.convert_grid_to_mpxa(sd)


@pytest.mark.parametrize("shape", [[3, 2], [2, 2, 2]])
def test_layout_and_dtypes(shape):
    sd, grid = _grid(shape)
    nd, nr = sd.dim, 1 if sd.dim == 2 else 3
    nc, nf = sd.num_cells, sd.num_faces
    result = _mpxa.tpsa(grid, np.ones(nc))

    assert set(result) == KEYS
    shapes = {
        "stress": (nd * nf, nd * nc),
        "stress_rotation": (nd * nf, nr * nc),
        "stress_total_pressure": (nd * nf, nc),
        "rotation_displacement": (nr * nf, nd * nc),
        "rotation_rotation": (nr * nf, nr * nc),
        "solid_mass_displacement": (nf, nd * nc),
        "solid_mass_total_pressure": (nf, nc),
        "bound_stress": (nd * nf, nd * nf),
        "bound_rotation_displacement": (nr * nf, nd * nf),
        "bound_mass_displacement": (nf, nd * nf),
    }
    for key, (data, indices, indptr, shape_) in result.items():
        assert tuple(shape_) == shapes[key], key
        assert data.dtype == np.float64 and data.ndim == 1
        assert indices.dtype == np.int32 and indptr.dtype == np.int32
        assert len(indptr) == shape_[0] + 1
        assert len(indices) == len(data) == indptr[-1]
        # The arrays form a valid CSR matrix.
        sps.csr_matrix((data, indices, indptr), shape=shape_).check_format(True)


def test_default_conditions_are_dirichlet():
    sd, grid = _grid([3, 3])
    mu = np.linspace(1, 2, sd.num_cells)
    dirichlet = np.full(
        2 * sd.num_faces, int(_mpxa.BoundaryCondition.Dirichlet), np.int32
    )
    default = _mpxa.tpsa(grid, mu)
    explicit = _mpxa.tpsa(grid, mu, dirichlet)
    for key in KEYS:
        for a, b in zip(default[key][:3], explicit[key][:3]):
            np.testing.assert_array_equal(a, b)


def test_outputs_own_their_memory():
    sd, grid = _grid([3, 3])
    mu = np.linspace(1, 2, sd.num_cells)
    result = _mpxa.tpsa(grid, mu)
    expected = {k: [a.copy() for a in v[:3]] for k, v in result.items()}

    arrays = {k: v[:3] for k, v in result.items()}
    del result, grid
    gc.collect()
    for key, triple in arrays.items():
        for array, copy in zip(triple, expected[key]):
            if array.size > 0:  # an empty array has nothing to own
                assert array.base is not None
            assert array.flags.writeable
            np.testing.assert_array_equal(array, copy)
    # The arrays are not shared between matrices or calls.
    again = _mpxa.tpsa(_grid([3, 3])[1], mu)
    assert not np.shares_memory(again["stress"][0], arrays["stress"][0])


def test_grid_is_not_modified_by_moving_outputs():
    """The output matrices are moved out of the result; a second call on the same grid
    gives the same values."""
    sd, grid = _grid([2, 2])
    mu = np.ones(sd.num_cells)
    first = _mpxa.tpsa(grid, mu)
    second = _mpxa.tpsa(grid, mu)
    for key in KEYS:
        np.testing.assert_array_equal(first[key][0], second[key][0])


def _codes(sd: pp.Grid, code: int = 0) -> np.ndarray:
    return np.full(sd.dim * sd.num_faces, code, dtype=np.int32)


@pytest.mark.parametrize(
    "make",
    [
        lambda nc: np.ones(nc, dtype=np.float32),
        lambda nc: np.ones(nc, dtype=np.int64),
        lambda nc: np.ones(2 * nc)[::2],
        lambda nc: [1.0] * nc,
    ],
    ids=["float32", "int64", "strided", "list"],
)
def test_shear_modulus_is_not_converted(make):
    sd, grid = _grid([2, 2])
    with pytest.raises(TypeError):
        _mpxa.tpsa(grid, make(sd.num_cells))


def test_conditions_and_weights_are_not_converted():
    sd, grid = _grid([2, 2])
    mu = np.ones(sd.num_cells)
    with pytest.raises(TypeError):
        _mpxa.tpsa(grid, mu, _codes(sd).astype(np.int64))
    with pytest.raises(TypeError):
        _mpxa.tpsa(grid, mu, _codes(sd, 2), np.ones(2 * 2 * sd.num_faces)[::2])
    with pytest.raises(TypeError):
        _mpxa.tpsa(grid, mu, _codes(sd, 2), np.ones(2 * sd.num_faces, np.float32))


def test_arguments_can_be_given_by_name():
    sd, grid = _grid([2, 2])
    result = _mpxa.tpsa(
        grid=grid,
        shear_modulus=np.ones(sd.num_cells),
        bc_type=_codes(sd),
        robin_weight=None,
    )
    assert set(result) == KEYS


@pytest.mark.parametrize("shape", [[3, 2], [2, 2, 2]])
def test_wrong_sizes_and_shapes_are_rejected(shape):
    sd, grid = _grid(shape)
    nc, nf, nd = sd.num_cells, sd.num_faces, sd.dim
    mu = np.ones(nc)
    with pytest.raises(ValueError):
        _mpxa.tpsa(grid, np.ones(nc + 1))
    with pytest.raises(ValueError):
        _mpxa.tpsa(grid, mu, np.zeros(nd * nf - 1, dtype=np.int32))
    with pytest.raises(ValueError):
        _mpxa.tpsa(grid, mu, _codes(sd, 2), np.ones(nd * nf - 1))
    # Right size, wrong layout: (nd, nf) arrays are not accepted.
    with pytest.raises(ValueError, match="one-dimensional"):
        _mpxa.tpsa(grid, mu, _codes(sd).reshape(nd, nf))
    with pytest.raises(ValueError, match="one-dimensional"):
        _mpxa.tpsa(grid, mu, _codes(sd, 2), np.ones((nd, nf)))
    with pytest.raises(ValueError, match="one-dimensional"):
        _mpxa.tpsa(grid, np.ones((nc, 1)))


@pytest.mark.parametrize("value", [0.0, -1.0, np.nan])
def test_non_positive_shear_modulus_is_rejected(value):
    sd, grid = _grid([2, 2])
    mu = np.ones(sd.num_cells)
    mu[1] = value
    with pytest.raises(ValueError):
        _mpxa.tpsa(grid, mu)


@pytest.mark.parametrize("code", [-1, 3, 17])
def test_unknown_codes_are_rejected(code):
    sd, grid = _grid([2, 2])
    codes = _codes(sd)
    codes[sd.get_boundary_faces()[0] * sd.dim] = code
    with pytest.raises(ValueError):
        _mpxa.tpsa(grid, np.ones(sd.num_cells), codes)


def test_robin_needs_non_negative_weights():
    sd, grid = _grid([2, 2])
    mu = np.ones(sd.num_cells)
    codes = _codes(sd, 2)
    with pytest.raises(ValueError):
        _mpxa.tpsa(grid, mu, codes)
    with pytest.raises(ValueError):
        _mpxa.tpsa(grid, mu, codes, np.full(codes.size, -1.0))
    with pytest.raises(ValueError):
        _mpxa.tpsa(grid, mu, None, np.ones(codes.size))


def test_codes_on_internal_faces_are_ignored():
    sd, grid = _grid([3, 3])
    mu = np.ones(sd.num_cells)
    codes = _codes(sd)
    expected = _mpxa.tpsa(grid, mu, codes)

    internal = np.setdiff1d(np.arange(sd.num_faces), sd.get_boundary_faces())
    garbled = codes.copy()
    garbled[(sd.dim * internal[:, None] + np.arange(sd.dim)).ravel()] = 1
    actual = _mpxa.tpsa(grid, mu, garbled)

    for key in KEYS:
        for a, b in zip(actual[key][:3], expected[key][:3]):
            np.testing.assert_array_equal(a, b)


def test_docstring_names_arguments_and_ownership():
    doc = _mpxa.tpsa.__doc__
    for word in ("shear_modulus", "bc_type", "robin_weight", "Ownership", "moved"):
        assert word in doc
