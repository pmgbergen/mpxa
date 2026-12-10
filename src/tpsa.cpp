// Two-point stress approximation (TPSA) for linear elasticity, homogeneous Dirichlet
// conditions on all boundary faces. Notation and equation numbers: Nordbotten and
// Keilegavlen, CAMWA 197 (2025) 259-294.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "../include/discr.h"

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

        // Normal distance of the face centre from the cell centre (2.1).
        double nn = 0;
        for (int d = 0; d < nd; ++d) nn += normal[d] * normal[d];
        nn = std::sqrt(nn);
        double delta[2];
        for (int s = 0; s < n_side; ++s)
        {
            double dot = 0;
            for (int d = 0; d < nd; ++d)
                dot += normal[d] * (grid.face_center(f)[d] - grid.cell_center(cells[s])[d]);
            delta[s] = std::abs(dot) / nn;
        }

        // Face coefficients, t = 2|face| mu_bar / delta, Xi (weight of u),
        // Xi_tilde (weight of r and p), delta_mu.
        double t, xi[2] = {0, 0}, xi_t[2] = {1, 1}, delta_mu = 0;
        if (n_side == 2)
        {
            const double w0 = mu[cells[0]] / delta[0], w1 = mu[cells[1]] / delta[1];
            t = 2 * area / (delta[0] / mu[cells[0]] + delta[1] / mu[cells[1]]);
            xi[0] = w0 / (w0 + w1);
            xi[1] = w1 / (w0 + w1);
            xi_t[0] = w1 / (w0 + w1);
            xi_t[1] = w0 / (w0 + w1);
            delta_mu = 1.0 / (2 * (w0 + w1));
        }
        else
        {
            t = 2 * area * mu[cells[0]] / delta[0];
        }

        // Rotation operators: 3d R v = N x v; 2d Rhat (column of sigma), Rbar (row of tau).
        double R[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        if (nd == 3)
        {
            R[0][1] = -normal[2];
            R[0][2] = normal[1];
            R[1][0] = normal[2];
            R[1][2] = -normal[0];
            R[2][0] = -normal[1];
            R[2][1] = normal[0];
        }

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
            if (nd == 3)
            {
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b)
                    {
                        stress_rot.entries.push_back({3 * f + a, 3 * c + b, -R[a][b] * xi_t[s]});
                        rot_disp.entries.push_back({3 * f + a, 3 * c + b, -R[a][b] * xi[s]});
                    }
            }
            else
            {
                const double rhat[2] = {normal[1], -normal[0]};
                const double rbar[2] = {-normal[1], normal[0]};
                for (int a = 0; a < 2; ++a)
                {
                    stress_rot.entries.push_back({2 * f + a, c, -rhat[a] * xi_t[s]});
                    rot_disp.entries.push_back({f, 2 * c + a, -rbar[a] * xi[s]});
                }
            }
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
