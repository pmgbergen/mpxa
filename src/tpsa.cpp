// Two-point stress approximation (TPSA) for linear elasticity, homogeneous Dirichlet
// conditions on all boundary faces. Notation and equation numbers: Nordbotten and
// Keilegavlen, CAMWA 197 (2025) 259-294.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "../include/discr.h"
#include "../include/tpsa_detail.h"

namespace
{
struct Triplet
{
    int row, col;
    double val;
};

// Collects (row, col, value) entries of one matrix and converts them to CSR with sorted
// columns. Each (row, col) is expected to occur at most once.
struct TripletMatrix
{
    int num_rows, num_cols;
    std::vector<Triplet> entries;

    std::shared_ptr<CompressedDataStorage<double>> to_csr()
    {
        std::sort(entries.begin(), entries.end(), [](const Triplet& a, const Triplet& b)
                  { return a.row != b.row ? a.row < b.row : a.col < b.col; });
        std::vector<int> row_ptr(num_rows + 1, 0), col_idx;
        std::vector<double> values;
        for (const auto& e : entries)
        {
            ++row_ptr[e.row + 1];
            col_idx.push_back(e.col);
            values.push_back(e.val);
        }
        std::partial_sum(row_ptr.begin(), row_ptr.end(), row_ptr.begin());
        return std::make_shared<CompressedDataStorage<double>>(
            num_rows, num_cols, std::move(row_ptr), std::move(col_idx), std::move(values));
    }
};
}  // namespace

namespace tpsa_detail
{

double cell_face_distance(const Grid& grid, int face, int cell)
{
    const auto& normal = grid.face_normal(face);
    const auto& face_center = grid.face_center(face);
    const auto& cell_center = grid.cell_center(cell);
    double normal_norm_squared = 0, projection = 0;
    for (int d = 0; d < grid.dim(); ++d)
    {
        normal_norm_squared += normal[d] * normal[d];
        projection += normal[d] * (face_center[d] - cell_center[d]);
    }
    return std::abs(projection) / std::sqrt(normal_norm_squared);
}

FaceCoefficients face_coefficients(double area, std::span<const double> mu,
                                   std::span<const double> delta)
{
    FaceCoefficients c{0, {0, 0}, {1, 1}, 0};
    if (mu.size() == 1)
    {
        c.transmissibility = 2 * area * mu[0] / delta[0];
        return c;
    }
    const double w0 = mu[0] / delta[0], w1 = mu[1] / delta[1];
    const double w_sum = w0 + w1;
    c.transmissibility = 2 * area / (delta[0] / mu[0] + delta[1] / mu[1]);
    c.xi = {w0 / w_sum, w1 / w_sum};
    c.xi_tilde = {w1 / w_sum, w0 / w_sum};
    c.delta_mu = 1 / (2 * w_sum);
    return c;
}

RotationBlocks rotation_blocks(int nd, std::span<const double> normal)
{
    RotationBlocks blocks{};
    if (nd == 3)
    {
        const std::array<double, 9> R{0,          -normal[2], normal[1], normal[2], 0,
                                      -normal[0], -normal[1], normal[0], 0};
        blocks.stress_rotation = R;
        blocks.rotation_displacement = R;
    }
    else
    {
        blocks.stress_rotation[0] = normal[1];
        blocks.stress_rotation[1] = -normal[0];
        blocks.rotation_displacement[0] = -normal[1];
        blocks.rotation_displacement[1] = normal[0];
    }
    return blocks;
}

}  // namespace tpsa_detail

TpsaDiscretization tpsa(const Grid& grid, std::span<const double> mu)
{
    const int nd = grid.dim();
    const int nr = nd == 3 ? 3 : 1;
    const int nf = grid.num_faces();
    const int nc = grid.num_cells();
    if (nd != 2 && nd != 3) throw std::invalid_argument("tpsa: grid dimension must be 2 or 3");
    if (static_cast<int>(mu.size()) != nc)
        throw std::invalid_argument("tpsa: one shear modulus per cell is required");

    TripletMatrix stress{nd * nf, nd * nc, {}}, stress_rot{nd * nf, nr * nc, {}},
        stress_p{nd * nf, nc, {}}, rot_disp{nr * nf, nd * nc, {}}, rot_rot{nr * nf, nr * nc, {}},
        mass_disp{nf, nd * nc, {}}, mass_p{nf, nc, {}};

    for (int f = 0; f < nf; ++f)
    {
        const auto cells = grid.cells_of_face(f);
        const int n_side = static_cast<int>(cells.size());
        if (n_side < 1 || n_side > 2)
            throw std::invalid_argument("tpsa: a face must have one or two cells");
        const auto& normal = grid.face_normal(f);
        const double area = grid.face_area(f);

        double mu_cells[2], delta[2];
        for (int s = 0; s < n_side; ++s)
        {
            mu_cells[s] = mu[cells[s]];
            delta[s] = tpsa_detail::cell_face_distance(grid, f, cells[s]);
        }
        const auto coef = tpsa_detail::face_coefficients(area, {mu_cells, size_t(n_side)},
                                                         {delta, size_t(n_side)});
        const double t = coef.transmissibility, delta_mu = coef.delta_mu;
        const auto& xi = coef.xi;
        const auto& xi_t = coef.xi_tilde;
        const auto rot = tpsa_detail::rotation_blocks(nd, normal);

        for (int s = 0; s < n_side; ++s)
        {
            const int c = cells[s];
            const double sign = grid.sign_of_face_cell(f, c);
            for (int a = 0; a < nd; ++a)
            {
                stress.entries.push_back({nd * f + a, nd * c + a, -t * sign});
                stress_p.entries.push_back({nd * f + a, c, normal[a] * xi_t[s]});
                mass_disp.entries.push_back({f, nd * c + a, normal[a] * xi[s]});
            }
            for (int a = 0; a < nd; ++a)
                for (int b = 0; b < nr; ++b)
                    stress_rot.entries.push_back(
                        {nd * f + a, nr * c + b, -rot.stress_rotation[a * nr + b] * xi_t[s]});
            for (int a = 0; a < nr; ++a)
                for (int b = 0; b < nd; ++b)
                    rot_disp.entries.push_back(
                        {nr * f + a, nd * c + b, -rot.rotation_displacement[a * nd + b] * xi[s]});
            mass_p.entries.push_back({f, c, -area * delta_mu * sign});
        }
    }

    TpsaDiscretization out;
    out.stress = stress.to_csr();
    out.stress_rotation = stress_rot.to_csr();
    out.stress_total_pressure = stress_p.to_csr();
    out.rotation_displacement = rot_disp.to_csr();
    out.rotation_rotation = rot_rot.to_csr();
    out.solid_mass_displacement = mass_disp.to_csr();
    out.solid_mass_total_pressure = mass_p.to_csr();
    return out;
}
