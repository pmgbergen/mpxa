#ifndef MPXA_BINDINGS_ARRAY_OUTPUTS_H
#define MPXA_BINDINGS_ARRAY_OUTPUTS_H

#include <pybind11/numpy.h>

#include <memory>
#include <vector>

#include "../../include/compressed_storage.h"

namespace py = pybind11;

// Output arrays for Python without a copy.
//
// move_to_numpy takes over the memory of a vector and returns a one-dimensional NumPy array
// over it. The vector is moved to the heap and owned by a capsule that is the `base` of the
// array, so the memory lives as long as the array, or any view or SciPy matrix referring to
// it, and is freed by C++ afterwards. The array is writable; nothing else refers to the
// memory.
template <typename T>
py::array_t<T> move_to_numpy(std::vector<T>&& values)
{
    auto* owner = new std::vector<T>(std::move(values));
    py::capsule base(owner, [](void* p) { delete static_cast<std::vector<T>*>(p); });
    return py::array_t<T>(static_cast<py::ssize_t>(owner->size()), owner->data(), base);
}

// A CSR matrix as returned to Python: (data, indices, indptr, shape), with `data` float64,
// `indices` and `indptr` int32, ready for scipy.sparse.csr_matrix((data, indices, indptr),
// shape=shape).
using CsrTuple = py::tuple;

// Hands the arrays of `matrix` to Python (see move_to_numpy) and leaves `matrix` empty
// (CompressedDataStorage::release_csr). If the storage object is shared (use_count > 1),
// moving the arrays out would change the other owners' matrix, so the arrays are copied.
inline CsrTuple csr_to_python(const std::shared_ptr<CompressedDataStorage<double>>& matrix)
{
    CsrArrays<double> arrays;
    if (matrix.use_count() == 1)
    {
        arrays = matrix->release_csr();
    }
    else
    {
        arrays = {matrix->num_rows(), matrix->num_cols(), matrix->row_ptr(), matrix->col_idx(),
                  matrix->data()};
    }
    auto shape = py::make_tuple(arrays.num_rows, arrays.num_cols);
    return py::make_tuple(move_to_numpy(std::move(arrays.values)),
                          move_to_numpy(std::move(arrays.col_idx)),
                          move_to_numpy(std::move(arrays.row_ptr)), shape);
}

#endif  // MPXA_BINDINGS_ARRAY_OUTPUTS_H
