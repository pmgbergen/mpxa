#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <span>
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

std::span<const double> view_of(const SharedArray<double>& array)
{
    return {array.data(), static_cast<size_t>(array.size())};
}

// The boundary condition codes of Python (int32, the values of the BoundaryCondition enum) as
// the enum. Copied: int32 memory cannot be read through an enum pointer. Range checks are
// left to tpsa().
std::vector<BoundaryCondition> conditions_from_codes(const SharedArray<int>& codes)
{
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
}  // namespace

void init_tpsa(py::module_& m)
{
    m.def(
        "tpsa",
        [](const Grid& grid, const SharedArray<double>& shear_modulus,
           const std::optional<SharedArray<int>>& bc_type,
           const std::optional<SharedArray<double>>& robin_weight)
        {
            const auto mu = view_of(shear_modulus);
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
                weights = view_of(*robin_weight);
            }
            return tpsa_to_python(tpsa(grid, mu, types, weights));
        },
        py::arg("grid"), py::arg("shear_modulus").noconvert(),
        py::arg("bc_type").noconvert() = py::none(),
        py::arg("robin_weight").noconvert() = py::none());
}
