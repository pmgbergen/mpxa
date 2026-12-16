// Dense matrices of the small CSR matrices of the TPSA tests.
#pragma once

#include <vector>

#include "../../include/compressed_storage.h"

namespace tpsa_dense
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
inline Dense to_dense(const CompressedDataStorage<double>& m)
{
    Dense d{m.num_rows(), m.num_cols(),
            std::vector<double>(static_cast<size_t>(m.num_rows()) * m.num_cols(), 0.0)};
    for (int i = 0; i < m.num_rows(); ++i)
        for (int k = m.row_ptr()[i]; k < m.row_ptr()[i + 1]; ++k)
            d(i, m.col_idx()[k]) += m.data()[k];
    return d;
}
}  // namespace tpsa_dense
