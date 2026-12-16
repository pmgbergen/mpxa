#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../include/discr.h"
#include "array_outputs.h"

namespace py = pybind11;

namespace
{
// Arrays that are read in place: no conversion, so a wrong dtype or layout is a TypeError
// instead of a silent copy.
template <typename T>
using SharedArray = py::array_t<T, py::array::c_style>;

// Rejects arrays that are not one-dimensional: only the size is otherwise checked, so a
// C-ordered (nd, nf) array would be read with the wrong layout without notice.
template <typename T>
void require_1d(const SharedArray<T>& array, const char* name)
{
    if (array.ndim() != 1)
    {
        throw std::invalid_argument(std::string("tpsa: ") + name +
                                    " must be one-dimensional, got " +
                                    std::to_string(array.ndim()) + " dimensions");
    }
}

std::span<const double> view_of(const SharedArray<double>& array, const char* name)
{
    require_1d(array, name);
    return {array.data(), static_cast<size_t>(array.size())};
}

// The boundary condition codes of Python (int32, the values of the BoundaryCondition enum) as
// the enum. Copied: int32 memory cannot be read through an enum pointer. Range checks are
// left to tpsa().
std::vector<BoundaryCondition> conditions_from_codes(const SharedArray<int>& codes)
{
    require_1d(codes, "bc_type");
    std::vector<BoundaryCondition> result(codes.size());
    for (py::ssize_t i = 0; i < codes.size(); ++i)
    {
        result[i] = static_cast<BoundaryCondition>(codes.data()[i]);
    }
    return result;
}

py::dict tpsa_to_python(const TpsaDiscretization& d)
{
    py::dict result;
    result["stress"] = csr_to_python(d.stress);
    result["stress_rotation"] = csr_to_python(d.stress_rotation);
    result["stress_total_pressure"] = csr_to_python(d.stress_total_pressure);
    result["rotation_displacement"] = csr_to_python(d.rotation_displacement);
    result["rotation_rotation"] = csr_to_python(d.rotation_rotation);
    result["solid_mass_displacement"] = csr_to_python(d.solid_mass_displacement);
    result["solid_mass_total_pressure"] = csr_to_python(d.solid_mass_total_pressure);
    result["bound_stress"] = csr_to_python(d.bound_stress);
    result["bound_rotation_displacement"] = csr_to_python(d.bound_rotation_displacement);
    result["bound_mass_displacement"] = csr_to_python(d.bound_mass_displacement);
    return result;
}

constexpr const char* tpsa_doc = R"doc(
Two-point stress approximation (TPSA) of a grid with geometry.

Parameters
----------
grid : Grid
    A 2d or 3d grid with cell volumes, face areas, normals and centers set. The
    geometry is read; the grid is not modified or kept.
shear_modulus : numpy.ndarray, float64, 1d, C-contiguous
    Shear modulus per cell, positive, ``num_cells`` entries. Read in place.
bc_type : numpy.ndarray, int32, 1d, C-contiguous, optional
    Boundary condition code per face and displacement component, ``dim * num_faces``
    entries; entry ``dim * f + a`` is component ``a`` of face ``f``. Codes: Dirichlet 0,
    Neumann 1, Robin 2. Entries of internal faces are ignored. A face is either
    Robin in all components or in none. None means Dirichlet on every boundary face.
    Copied into the enum type the C++ interface takes (4 bytes per entry).
robin_weight : numpy.ndarray, float64, 1d, C-contiguous, optional
    Robin weight per face and component, same layout as ``bc_type``, non-negative;
    required if any boundary face is Robin, and only allowed together with
    ``bc_type``. Read in place.

Returns
-------
dict[str, tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, tuple[int, int]]]
    Ten matrices in CSR format, ``(data, indices, indptr, shape)``: ``stress``,
    ``stress_rotation``, ``stress_total_pressure``, ``rotation_displacement``,
    ``rotation_rotation``, ``solid_mass_displacement``, ``solid_mass_total_pressure``,
    ``bound_stress``, ``bound_rotation_displacement``, ``bound_mass_displacement``.
    Rows are faces (``dim`` or, for rotations, 1 in 2d and 3 in 3d per face, face
    major); columns are cells or faces in the same layout. ``data`` is float64,
    ``indices`` and ``indptr`` int32.

Ownership
---------
Inputs ``shear_modulus`` and ``robin_weight`` are viewed during the call and not
copied; nothing refers to them afterwards. The grid geometry is held by ``grid``. The
output arrays are moved, not copied: each owns its memory and lives as long as any
array or matrix built on it. They are writable.

Raises
------
TypeError
    An array has the wrong dtype or is not C-contiguous (no silent copy is made).
ValueError
    Wrong dimensionality or size of an input, non-positive shear modulus, unknown
    code, Robin without weights, negative weights, weights without ``bc_type``,
    Robin mixed with other types on a face, or an unsupported grid dimension.
RuntimeError
    A face has a zero or non-finite cell-face distance (degenerate geometry).
)doc";
}  // namespace

void init_tpsa(py::module_& m)
{
    m.def(
        "tpsa",
        [](const Grid& grid, const SharedArray<double>& shear_modulus,
           const std::optional<SharedArray<int>>& bc_type,
           const std::optional<SharedArray<double>>& robin_weight)
        {
            const auto mu = view_of(shear_modulus, "shear_modulus");
            if (!bc_type)
            {
                if (robin_weight)
                {
                    throw std::invalid_argument(
                        "tpsa: robin_weight is given without bc_type (all Dirichlet)");
                }
                return tpsa_to_python(tpsa(grid, mu));
            }
            const auto types = conditions_from_codes(*bc_type);
            std::span<const double> weights;
            if (robin_weight)
            {
                weights = view_of(*robin_weight, "robin_weight");
            }
            return tpsa_to_python(tpsa(grid, mu, types, weights));
        },
        tpsa_doc, py::arg("grid"), py::arg("shear_modulus").noconvert(),
        py::arg("bc_type").noconvert() = py::none(),
        py::arg("robin_weight").noconvert() = py::none());
}
