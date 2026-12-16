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
