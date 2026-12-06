#ifndef MPXA_BINDINGS_ARRAY_ARGUMENTS_H
#define MPXA_BINDINGS_ARRAY_ARGUMENTS_H

#include <pybind11/numpy.h>

namespace py = pybind11;

// Array argument that pybind11 converts to a C-contiguous array of the requested type
// before the data is read through a raw pointer, so strided, Fortran-ordered and other
// dtype input gives the same result as contiguous input. The conversion copies only
// when needed. `forcecast` also casts silently between types: floating point values
// passed as integers are truncated, and int64 indices beyond the int32 range wrap.
template <typename T>
using ContiguousArray = py::array_t<T, py::array::c_style | py::array::forcecast>;

#endif  // MPXA_BINDINGS_ARRAY_ARGUMENTS_H
