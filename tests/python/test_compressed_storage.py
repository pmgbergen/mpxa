"""Test of the python bindings for compressed storage classes."""

import scipy.sparse as sps
import numpy as np
import pytest

from mpxa import _mpxa


@pytest.mark.parametrize("fmt", [int, float])
def test_storage(fmt):
    # Create a 4 x 3 sparse matrix with a few non-zero elements
    indptr = np.array([0, 2, 3, 3, 4], dtype=int)
    indices = np.array([0, 2, 1, 0], dtype=int)
    data = np.array([1, 2, 3, 4], dtype=fmt)

    if fmt is int:
        storage_class = _mpxa.CompressedDataStorageInt
    else:
        storage_class = _mpxa.CompressedDataStorageDouble

    num_rows = 4
    num_cols = 3
    # Do not test the case with CSC format for now (hence the last argument is False).
    cpp_mat = storage_class(num_rows, num_cols, indptr, indices, data, False)
    sps_mat = sps.csr_matrix((data, indices, indptr), shape=(num_rows, num_cols))

    row, col, val = sps.find(sps_mat)

    for r, c, v in zip(row, col, val):
        assert cpp_mat.value(r, c) == v

    # Check the number of rows and columns
    assert cpp_mat.num_rows() == num_rows
    assert cpp_mat.num_cols() == num_cols
    # Check the data array
    np.testing.assert_allclose(cpp_mat.values(), data)


def _strided(a: np.ndarray) -> np.ndarray:
    """Array with the values of a at every second position of a larger array."""
    out = np.zeros(2 * a.size, dtype=a.dtype)
    out[::2] = a
    return out[::2]


def _fortran_2d(a: np.ndarray) -> np.ndarray:
    """One-column Fortran-ordered 2d array holding a, and a flat view of the same
    values that is not C-contiguous: a row of a Fortran-ordered matrix."""
    return np.asfortranarray(np.vstack([a, a]))[0]


# Input layouts and dtypes that numpy and scipy produce and that must give the same
# result as contiguous input of the right dtype.
_LAYOUTS = {
    "contiguous": lambda a: a,
    "strided": _strided,
    "row-of-fortran-array": _fortran_2d,
    "int64-indices": lambda a: a.astype(np.int64),
    "float32-values": lambda a: a.astype(np.float32),
    "reversed-copy": lambda a: a[::-1].copy()[::-1],
}


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("fmt", [int, float])
def test_storage_independent_of_input_layout(fmt, layout):
    indptr = np.array([0, 2, 3, 3, 4], dtype=np.int32)
    indices = np.array([0, 2, 1, 0], dtype=np.int32)
    # Values exactly representable in float32.
    data = np.array([1, 2, 3, 4], dtype=fmt)
    storage_class = (
        _mpxa.CompressedDataStorageInt
        if fmt is int
        else _mpxa.CompressedDataStorageDouble
    )
    reference = storage_class(4, 3, indptr, indices, data, False)

    convert = _LAYOUTS[layout]
    if layout == "float32-values":
        # Only the values may be float32; index arrays stay integer.
        mat = storage_class(4, 3, indptr, indices, convert(data.astype(float)), False)
    elif layout == "int64-indices":
        mat = storage_class(4, 3, convert(indptr), convert(indices), data, False)
    else:
        mat = storage_class(
            4, 3, convert(indptr), convert(indices), convert(data), False
        )

    assert list(mat.row_ptr()) == list(reference.row_ptr())
    assert list(mat.col_idx()) == list(reference.col_idx())
    assert list(mat.data()) == list(reference.data())
