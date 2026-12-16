// Two-point stress approximation (TPSA) for linear elasticity with homogeneous Dirichlet
// conditions on all boundary faces. Notation and equation numbers: Nordbotten and
// Keilegavlen, CAMWA 197 (2025) 259-294.
//
// For each face k with area |k|, normal N_k and neighbour cells i (and j), the scheme
// gives the face stress, the face rotation and the face solid mass flux (eq. (3.7)-(3.8))
// as linear combinations of the cell displacement u, rotation r and solid pressure p of
// the neighbour cells. The coefficients are those of face_coefficients() and
// rotation_blocks() in tpsa_detail.h; the entries of cell i, with s_i the sign of the
// face in cell i, are
//   stress                    -t s_i I
//   stress_rotation           -R Xi~_i
//   stress_total_pressure      N Xi~_i
//   rotation_displacement     -R Xi_i
//   solid_mass_displacement    N^T Xi_i
//   solid_mass_total_pressure -|k| delta^mu s_i
// and the rotation-rotation block is empty: the rotation is zero on internal faces
// (eq. (A2.19)) and delta^mu vanishes on Dirichlet faces (eq. (A2.26)).
#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

#include "../include/discr.h"
#include "../include/tpsa_detail.h"

namespace tpsa_detail
{

double cell_face_distance(const Grid& grid, int face, int cell)
{
    const auto& normal = grid.face_normal(face);
    const auto& face_center = grid.face_center(face);
    const auto& cell_center = grid.cell_center(cell);
    double projection = 0;
    for (int d = 0; d < grid.dim(); ++d)
        projection += normal[d] * (face_center[d] - cell_center[d]);
    const double distance = std::abs(projection) / grid.face_area(face);
    if (!(distance > 0) || !std::isfinite(distance))
        throw std::runtime_error("tpsa: zero or non-finite cell-face distance at face " +
                                 std::to_string(face));
    return distance;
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

namespace
{
bool stores_boundary_face(BoundaryRule rule, const FaceTypes& types)
{
    switch (rule)
    {
        case BoundaryRule::Never:
            return false;
        case BoundaryRule::Always:
            return true;
        case BoundaryRule::UnlessAllNeumann:
            return types.not_all_neumann;
        case BoundaryRule::UnlessAllDirichlet:
            return types.not_all_dirichlet;
    }
    return false;
}
}  // namespace

CsrPattern build_pattern(const Grid& grid, const BlockLayout& layout,
                         std::span<const FaceTypes> types)
{
    if (static_cast<int>(types.size()) != grid.num_faces())
        throw std::invalid_argument("tpsa: one set of face types per face is required");
    const long long num_rows = static_cast<long long>(layout.rows_per_face) * grid.num_faces();
    const long long num_cols = static_cast<long long>(layout.cols_per_cell) * grid.num_cells();
    if (num_rows > INT_MAX || num_cols > INT_MAX)
        throw std::overflow_error("tpsa: matrix dimension exceeds the int range");

    // Entries of the rows of a face: each cell of the face contributes entries_per_cell.
    std::vector<int> cells_per_row(grid.num_faces());
    long long nnz = 0;
    for (int f = 0; f < grid.num_faces(); ++f)
    {
        const int n_cells = static_cast<int>(grid.cells_of_face(f).size());
        if (n_cells < 1 || n_cells > 2)
            throw std::invalid_argument("tpsa: a face must have one or two cells");
        const bool stored =
            n_cells == 2 ? layout.internal : stores_boundary_face(layout.boundary, types[f]);
        cells_per_row[f] = stored ? n_cells : 0;
        nnz += static_cast<long long>(layout.rows_per_face) * cells_per_row[f] *
               layout.entries_per_cell;
    }
    if (nnz > INT_MAX) throw std::overflow_error("tpsa: number of entries exceeds the int range");

    CsrPattern pattern;
    pattern.row_ptr.assign(num_rows + 1, 0);
    pattern.col_idx.reserve(nnz);
    for (int f = 0; f < grid.num_faces(); ++f)
    {
        const auto cells_span = grid.cells_of_face(f);
        std::array<int, 2> cells{cells_span[0], cells_span.size() == 2 ? cells_span[1] : -1};
        if (cells[1] >= 0 && cells[1] < cells[0]) std::swap(cells[0], cells[1]);
        for (int a = 0; a < layout.rows_per_face; ++a)
        {
            for (int s = 0; s < cells_per_row[f]; ++s)
                for (int b = 0; b < layout.entries_per_cell; ++b)
                    pattern.col_idx.push_back(layout.cols_per_cell * cells[s] +
                                              (layout.diagonal ? a : b));
            pattern.row_ptr[layout.rows_per_face * f + a + 1] =
                static_cast<int>(pattern.col_idx.size());
        }
    }
    return pattern;
}

}  // namespace tpsa_detail

namespace
{
using namespace tpsa_detail;

// A face matrix under construction: pattern fixed from the topology, values written in
// place.
struct FaceMatrix
{
    BlockLayout layout;
    CsrPattern pattern;
    std::vector<double> values;

    FaceMatrix(const Grid& grid, const BlockLayout& block_layout, std::span<const FaceTypes> types)
        : layout(block_layout), pattern(build_pattern(grid, block_layout, types))
    {
        values.assign(pattern.col_idx.size(), 0.0);
    }

    // Value of component b of the entry in row (face, a) for the cell of the given rank.
    double& at(int face, int a, int rank, int b)
    {
        return values[entry_position(pattern, layout, face, a, rank, b)];
    }

    std::shared_ptr<CompressedDataStorage<double>> to_storage(const Grid& grid)
    {
        return std::make_shared<CompressedDataStorage<double>>(
            layout.rows_per_face * grid.num_faces(), layout.cols_per_cell * grid.num_cells(),
            std::move(pattern.row_ptr), std::move(pattern.col_idx), std::move(values));
    }
};

void validate_input(const Grid& grid, std::span<const double> shear_modulus)
{
    if (grid.dim() != 2 && grid.dim() != 3)
        throw std::invalid_argument("tpsa: grid dimension must be 2 or 3");
    if (static_cast<int>(shear_modulus.size()) != grid.num_cells())
        throw std::invalid_argument("tpsa: one shear modulus per cell is required");
    for (double mu : shear_modulus)
        if (!(mu > 0) || !std::isfinite(mu))
            throw std::invalid_argument("tpsa: shear modulus must be finite and positive");
}
}  // namespace

TpsaDiscretization tpsa(const Grid& grid, std::span<const double> shear_modulus)
{
    validate_input(grid, shear_modulus);
    const int nd = grid.dim();
    const int nr = num_rotation_components(nd);

    // Homogeneous Dirichlet conditions on every boundary face.
    const std::vector<FaceTypes> types(grid.num_faces(), FaceTypes{false, true});

    // Layouts: {rows per face, columns per cell, entries per cell, diagonal, internal faces,
    // boundary rule}.
    using Rule = BoundaryRule;
    FaceMatrix stress(grid, {nd, nd, 1, true, true, Rule::UnlessAllNeumann}, types);
    FaceMatrix stress_rotation(grid, {nd, nr, nr, false, true, Rule::UnlessAllNeumann}, types);
    FaceMatrix stress_total_pressure(grid, {nd, 1, 1, false, true, Rule::UnlessAllNeumann}, types);
    FaceMatrix rotation_displacement(grid, {nr, nd, nd, false, true, Rule::UnlessAllDirichlet},
                                     types);
    FaceMatrix rotation_rotation(grid, {nr, nr, 0, false, false, Rule::Never}, types);
    FaceMatrix mass_displacement(grid, {1, nd, nd, false, true, Rule::UnlessAllDirichlet}, types);
    FaceMatrix mass_total_pressure(grid, {1, 1, 1, false, true, Rule::Always}, types);

    for (int f = 0; f < grid.num_faces(); ++f)
    {
        const auto cells = grid.cells_of_face(f);
        const int n_cells = static_cast<int>(cells.size());
        const auto& normal = grid.face_normal(f);
        const double area = grid.face_area(f);

        std::array<double, 2> mu{}, delta{};
        for (int s = 0; s < n_cells; ++s)
        {
            mu[s] = shear_modulus[cells[s]];
            delta[s] = cell_face_distance(grid, f, cells[s]);
        }
        const FaceCoefficients coef =
            face_coefficients(area, {mu.data(), size_t(n_cells)}, {delta.data(), size_t(n_cells)});
        const RotationBlocks rot = rotation_blocks(nd, normal);

        for (int s = 0; s < n_cells; ++s)
        {
            // Position of this cell among the sorted cells of the face.
            const int rank = (n_cells == 2 && cells[s] > cells[1 - s]) ? 1 : 0;
            const double sign = grid.sign_of_face_cell(f, cells[s]);
            const bool internal = n_cells == 2;

            for (int a = 0; a < nd; ++a)
            {
                stress.at(f, a, rank, 0) = -coef.transmissibility * sign;
                stress_total_pressure.at(f, a, rank, 0) = normal[a] * coef.xi_tilde[s];
                for (int b = 0; b < nr; ++b)
                    stress_rotation.at(f, a, rank, b) =
                        -rot.stress_rotation[a * nr + b] * coef.xi_tilde[s];
                if (internal) mass_displacement.at(f, 0, rank, a) = normal[a] * coef.xi[s];
            }
            if (internal)
                for (int a = 0; a < nr; ++a)
                    for (int b = 0; b < nd; ++b)
                        rotation_displacement.at(f, a, rank, b) =
                            -rot.rotation_displacement[a * nd + b] * coef.xi[s];
            mass_total_pressure.at(f, 0, rank, 0) = -area * coef.delta_mu * sign;
        }
    }

    TpsaDiscretization out;
    out.stress = stress.to_storage(grid);
    out.stress_rotation = stress_rotation.to_storage(grid);
    out.stress_total_pressure = stress_total_pressure.to_storage(grid);
    out.rotation_displacement = rotation_displacement.to_storage(grid);
    out.rotation_rotation = rotation_rotation.to_storage(grid);
    out.solid_mass_displacement = mass_displacement.to_storage(grid);
    out.solid_mass_total_pressure = mass_total_pressure.to_storage(grid);
    return out;
}
