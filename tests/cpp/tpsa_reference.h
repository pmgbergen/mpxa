// Reader of the PorePy reference data for TPSA, written by
// tests/cpp/data/tpsa/generate_reference.py.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../include/compressed_storage.h"
#include "../../include/grid.h"

namespace tpsa_reference
{
// Dense row-major matrix.
struct Dense
{
    int rows = 0, cols = 0;
    std::vector<double> data;
    double operator()(int i, int j) const
    {
        return data[static_cast<size_t>(i) * cols + j];
    }
    double& operator()(int i, int j)
    {
        return data[static_cast<size_t>(i) * cols + j];
    }
};

// Converts a CSR matrix to a dense one (duplicate entries are summed).
Dense to_dense(const CompressedDataStorage<double>& m);

// One reference case: the grid with PorePy's geometry, the shear modulus and the seven
// matrices of pp.Tpsa, keyed by their PorePy names (`stress`, `stress_rotation`, ...).
struct Case
{
    std::string porepy_version;
    std::unique_ptr<Grid> grid;
    std::vector<double> mu;
    std::map<std::string, Dense> matrices;
};

// Names of the reference cases of the data directory.
std::vector<std::string> case_names();

// Reads data/tpsa/<name>.txt from the test data directory (MPXA_TEST_DATA_DIR).
Case read_case(const std::string& name);

// Largest absolute difference |a - b| in each row, relative to the largest |b| of that row
// (plus 1e-300 for empty rows); returns the maximum over rows.
double max_row_relative_difference(const Dense& a, const Dense& b);
}  // namespace tpsa_reference
