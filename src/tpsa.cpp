// Two-point stress approximation (TPSA) for linear elasticity with Dirichlet, Neumann and
// Robin conditions per boundary face and component. Notation and equation numbers: Nordbotten
// and Keilegavlen, CAMWA 197 (2025) 259-294.
//
// For each face k with area |k|, normal N_k and neighbour cells i (and j), the scheme
// gives the face stress, the face rotation and the face solid mass flux (eq. (3.7)-(3.8))
// as linear combinations of the cell displacement u, rotation r and solid pressure p of
// the neighbour cells. On internal faces the coefficients are those of face_coefficients()
// and rotation_blocks() in tpsa_detail.h; the entries of cell i, with s_i the sign of the
// face in cell i, are
//   stress                    -t s_i I
//   stress_rotation           -R Xi~_i
//   stress_total_pressure      N Xi~_i
//   rotation_displacement     -R Xi_i
//   solid_mass_displacement    N^T Xi_i
//   solid_mass_total_pressure -|k| delta^mu s_i
// and the rotation-rotation block is empty: the rotation is zero on internal faces
// (eq. (A2.19)).
//
// Boundary faces follow the implementation of PorePy's `Tpsa` (eq. (A2.25)-(A2.28) with the
// per-component treatment of the conditions given there): a Dirichlet, Neumann or Robin
// condition per component enters through the coefficients of boundary_coefficients(), and
// the entries of the face are those of the table in discr.h. The boundary data are
// multiplied by the three bound_* matrices.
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
                                 std::to_string(face) + ", cell " + std::to_string(cell));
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

BoundaryCoefficients boundary_coefficients(double area, double mu, double delta,
                                           BoundaryCondition type, double alpha)
{
    const double w = 2 * mu / delta;
    switch (type)
    {
        case BoundaryCondition::Dirichlet:
        {
            const double t = 2 * area * mu / delta;
            return {t, 0, 1, w, 1, t};
        }
        case BoundaryCondition::Neumann:
            return {0, 1, 0, w, 1 / (area * w), 1};
        case BoundaryCondition::Robin:
        {
            const double m = w + alpha;
            const double xi = w / m;
            // 2 |k| alpha mu / (alpha delta + mu), written so that no intermediate overflows for
            // any finite alpha: alpha mu would for alpha near the largest double.
            const double t = alpha > 0 ? 2 * area * mu / (delta + mu / alpha) : 0.0;
            return {t, xi, alpha / m, m, 1 / (area * m) + alpha / m, xi + t};
        }
    }
    throw std::invalid_argument("tpsa: unknown boundary condition");
}

double boundary_mean_modulus(double area, double mu, double delta, std::span<const double> normal,
                             std::span<const double> robin_weight)
{
    double mean_modulus = 2 * mu / delta;
    for (size_t a = 0; a < robin_weight.size(); ++a)
        mean_modulus += robin_weight[a] * (normal[a] / area) * (normal[a] / area);
    return mean_modulus;
}

BoundaryRotationEntries boundary_rotation_entries(int nd, const RotationBlocks& blocks,
                                                  std::span<const BoundaryCondition> types,
                                                  std::span<const BoundaryCoefficients> coef,
                                                  double sign, double area, double mean_modulus)
{
    BoundaryRotationEntries out{};
    const int nr = num_rotation_components(nd);
    const double scale = -sign / (mean_modulus * area);
    for (int a = 0; a < nd; ++a)
    {
        const bool not_neumann = types[a] != BoundaryCondition::Neumann;
        const bool not_dirichlet = types[a] != BoundaryCondition::Dirichlet;
        if (nd == 3)
        {
            for (int b = 0; b < nr; ++b)
            {
                out.stress_rotation[a * nr + b] =
                    not_neumann ? -blocks.stress_rotation[a * nr + b] * coef[b].xi_tilde : 0.0;
                double rr = 0;
                for (int c = 0; c < nd; ++c)
                    rr += blocks.stress_rotation[a * nd + c] *
                          blocks.rotation_displacement[c * nd + b];
                out.rotation_rotation[a * nr + b] = not_dirichlet ? scale * rr : 0.0;
            }
        }
        else
        {
            out.stress_rotation[a] =
                not_neumann ? -blocks.stress_rotation[a] * coef[a].xi_tilde : 0.0;
            if (not_dirichlet)
                out.rotation_rotation[0] +=
                    scale * blocks.rotation_displacement[a] * blocks.stress_rotation[a];
        }
    }
    return out;
}

int closest_component(int nd, std::span<const double> normal)
{
    int best = 0;
    for (int a = 1; a < nd; ++a)
        if (std::abs(normal[a]) > std::abs(normal[best])) best = a;
    return best;
}

std::vector<FaceTypes> face_types(const Grid& grid, std::span<const BoundaryCondition> bc_type)
{
    const int nd = grid.dim();
    std::vector<FaceTypes> types(grid.num_faces(), FaceTypes{false, false});
    for (int f = 0; f < grid.num_faces(); ++f)
    {
        if (grid.cells_of_face(f).size() != 1) continue;
        for (int a = 0; a < nd; ++a)
        {
            const auto type = bc_type[nd * f + a];
            if (type != BoundaryCondition::Dirichlet) types[f].not_all_dirichlet = true;
            if (type != BoundaryCondition::Neumann) types[f].not_all_neumann = true;
        }
    }
    return types;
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
    const long long num_cols = static_cast<long long>(layout.cols_per_cell) *
                               (layout.face_columns ? grid.num_faces() : grid.num_cells());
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

    // Rows of a face without stored entries are empty; only their row pointers are set.
    CsrPattern pattern;
    pattern.row_ptr.assign(num_rows + 1, 0);
    pattern.col_idx.reserve(nnz);
    int position = 0;
    for (int f = 0; f < grid.num_faces(); ++f)
    {
        if (cells_per_row[f] > 0)
        {
            const auto cells_span = grid.cells_of_face(f);
            std::array<int, 2> cells{cells_span[0], cells_span.size() == 2 ? cells_span[1] : -1};
            if (cells[1] >= 0 && cells[1] < cells[0]) std::swap(cells[0], cells[1]);
            for (int a = 0; a < layout.rows_per_face; ++a)
            {
                for (int s = 0; s < cells_per_row[f]; ++s)
                    for (int b = 0; b < layout.entries_per_cell; ++b)
                        pattern.col_idx.push_back(layout.cols_per_cell *
                                                      (layout.face_columns ? f : cells[s]) +
                                                  (layout.diagonal ? a : b));
                position = static_cast<int>(pattern.col_idx.size());
                pattern.row_ptr[layout.rows_per_face * f + a + 1] = position;
            }
        }
        else
        {
            for (int a = 0; a < layout.rows_per_face; ++a)
                pattern.row_ptr[layout.rows_per_face * f + a + 1] = position;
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
            layout.rows_per_face * grid.num_faces(),
            layout.cols_per_cell * (layout.face_columns ? grid.num_faces() : grid.num_cells()),
            std::move(pattern.row_ptr), std::move(pattern.col_idx), std::move(values));
    }
};

// A matrix of faces whose rows are written in place; a boundary face may have no stored
// block, which stored() reports.
bool stored(const FaceMatrix& matrix, int face)
{
    const int rows = matrix.layout.rows_per_face;
    return matrix.pattern.row_ptr[rows * (face + 1)] > matrix.pattern.row_ptr[rows * face];
}

// The ten matrices of the discretization under construction. The write_* functions below
// compute the entries of one face and store them in the value arrays of these matrices, at
// the positions that the sparsity patterns reserve (FaceMatrix::at); they do not output
// anything else.
struct Matrices
{
    FaceMatrix stress, stress_rotation, stress_total_pressure, rotation_displacement,
        rotation_rotation, mass_displacement, mass_total_pressure, bound_stress,
        bound_rotation_displacement, bound_mass_displacement;

    // Layouts: {rows per face, columns per cell (face), entries per cell, diagonal, internal
    // faces, boundary rule, columns of the face}.
    Matrices(const Grid& grid, std::span<const FaceTypes> types)
        : stress(grid, {nd(grid), nd(grid), 1, true, true, Rule::UnlessAllNeumann}, types),
          stress_rotation(grid, {nd(grid), nr(grid), nr(grid), false, true, Rule::UnlessAllNeumann},
                          types),
          stress_total_pressure(grid, {nd(grid), 1, 1, false, true, Rule::UnlessAllNeumann}, types),
          rotation_displacement(
              grid, {nr(grid), nd(grid), nd(grid), false, true, Rule::UnlessAllDirichlet}, types),
          rotation_rotation(
              grid, {nr(grid), nr(grid), nr(grid), false, false, Rule::UnlessAllDirichlet}, types),
          mass_displacement(grid, {1, nd(grid), nd(grid), false, true, Rule::UnlessAllDirichlet},
                            types),
          mass_total_pressure(grid, {1, 1, 1, false, true, Rule::Always}, types),
          bound_stress(grid, {nd(grid), nd(grid), 1, true, false, Rule::Always, true}, types),
          bound_rotation_displacement(
              grid, {nr(grid), nd(grid), nd(grid), false, false, Rule::Always, true}, types),
          bound_mass_displacement(grid, {1, nd(grid), nd(grid), false, false, Rule::Always, true},
                                  types)
    {
    }

   private:
    using Rule = BoundaryRule;
    static int nd(const Grid& grid)
    {
        return grid.dim();
    }
    static int nr(const Grid& grid)
    {
        return num_rotation_components(grid.dim());
    }
};

// The coefficients of a boundary face (one cell), computed once and used by every matrix.
struct BoundaryFace
{
    int face;
    double sign;  // sign of the face in its cell
    double area;
    std::span<const double> normal;
    std::span<const BoundaryCondition> types;  // per component
    std::array<BoundaryCoefficients, 3> coef;  // per component
    double delta_mu;                           // stabilisation of the solid mass flux
    BoundaryRotationEntries rotation;
};

BoundaryFace boundary_face(const Grid& grid, int f, double mu, const RotationBlocks& rot,
                           std::span<const BoundaryCondition> bc_type,
                           std::span<const double> robin_weight)
{
    const int nd = grid.dim();
    BoundaryFace face{
        f, 0, grid.face_area(f), grid.face_normal(f), bc_type.subspan(size_t(nd) * f, nd), {},
        0, {}};
    const int cell = grid.cells_of_face(f)[0];
    face.sign = grid.sign_of_face_cell(f, cell);
    const double delta = cell_face_distance(grid, f, cell);

    // Robin weights are given for a face that has Robin conditions, which then hold in all
    // components (validate_input()).
    std::span<const double> alpha;
    if (face.types[0] == BoundaryCondition::Robin) alpha = robin_weight.subspan(size_t(nd) * f, nd);
    for (int a = 0; a < nd; ++a)
        face.coef[a] = boundary_coefficients(face.area, mu, delta, face.types[a],
                                             alpha.empty() ? 0.0 : alpha[a]);

    const double mean_modulus = boundary_mean_modulus(face.area, mu, delta, face.normal, alpha);
    // The stabilisation of the solid mass flux follows the condition of the component
    // closest to the face normal; it is absent if that component is Dirichlet.
    const bool stabilised =
        face.types[closest_component(nd, face.normal)] != BoundaryCondition::Dirichlet;
    face.delta_mu = stabilised ? 1 / mean_modulus : 0.0;
    face.rotation = boundary_rotation_entries(nd, rot, face.types, face.coef, face.sign, face.area,
                                              mean_modulus);
    return face;
}

// Entries of the stress matrices of a boundary face: stress, stress_rotation and
// stress_total_pressure, if the pattern stores the face (BoundaryRule).
void write_boundary_stress(const BoundaryFace& face, int nd, int nr, Matrices& m)
{
    const int f = face.face;
    if (!stored(m.stress, f)) return;
    for (int a = 0; a < nd; ++a)
    {
        const bool not_neumann = face.types[a] != BoundaryCondition::Neumann;
        m.stress.at(f, a, 0, 0) = -face.coef[a].transmissibility * face.sign;
        m.stress_total_pressure.at(f, a, 0, 0) =
            not_neumann ? face.normal[a] * face.coef[a].xi_tilde : 0.0;
        for (int b = 0; b < nr; ++b)
            m.stress_rotation.at(f, a, 0, b) = face.rotation.stress_rotation[a * nr + b];
    }
}

// Entries of the rotation and solid mass matrices of a boundary face that couple to the
// displacement and rotation of its cell, if the pattern stores the face.
void write_boundary_rotation_and_mass(const BoundaryFace& face, const RotationBlocks& rot, int nd,
                                      int nr, Matrices& m)
{
    const int f = face.face;
    if (stored(m.rotation_rotation, f))
        for (int a = 0; a < nr; ++a)
            for (int b = 0; b < nr; ++b)
                m.rotation_rotation.at(f, a, 0, b) = face.rotation.rotation_rotation[a * nr + b];
    if (stored(m.mass_displacement, f))
        for (int b = 0; b < nd; ++b)
            m.mass_displacement.at(f, 0, 0, b) = face.normal[b] * face.coef[b].xi;
    if (stored(m.rotation_displacement, f))
        for (int a = 0; a < nr; ++a)
            for (int b = 0; b < nd; ++b)
                m.rotation_displacement.at(f, a, 0, b) =
                    -rot.rotation_displacement[a * nd + b] * face.coef[b].xi;
}

// Entries of the three bound_* matrices, which multiply the boundary data g (columns of the
// face): stress s b g, rotation -Rd d g, solid mass N d g.
void write_bound_matrices(const BoundaryFace& face, const RotationBlocks& rot, int nd, int nr,
                          Matrices& m)
{
    const int f = face.face;
    for (int a = 0; a < nd; ++a)
        m.bound_stress.at(f, a, 0, 0) = face.sign * face.coef[a].stress_datum;
    for (int b = 0; b < nd; ++b)
    {
        m.bound_mass_displacement.at(f, 0, 0, b) = face.normal[b] * face.coef[b].data_weight;
        for (int a = 0; a < nr; ++a)
            m.bound_rotation_displacement.at(f, a, 0, b) =
                -rot.rotation_displacement[a * nd + b] * face.coef[b].data_weight;
    }
}

// Stores the entries of boundary face f (one cell, rank 0), see the table in discr.h.
void write_boundary_face(const Grid& grid, int f, double mu, const RotationBlocks& rot,
                         std::span<const BoundaryCondition> bc_type,
                         std::span<const double> robin_weight, Matrices& m)
{
    const int nd = grid.dim();
    const int nr = num_rotation_components(nd);
    const BoundaryFace face = boundary_face(grid, f, mu, rot, bc_type, robin_weight);
    // Always stored: -|k| delta^mu s, as for internal faces.
    m.mass_total_pressure.at(f, 0, 0, 0) = -face.area * face.delta_mu * face.sign;
    write_boundary_stress(face, nd, nr, m);
    write_boundary_rotation_and_mass(face, rot, nd, nr, m);
    write_bound_matrices(face, rot, nd, nr, m);
}

// Stores the entries of internal face f, with cells[0] and cells[1] its two cells.
void write_internal_face(const Grid& grid, int f, std::span<const double> shear_modulus,
                         const RotationBlocks& rot, Matrices& m)
{
    const int nd = grid.dim();
    const int nr = num_rotation_components(nd);
    const auto cells = grid.cells_of_face(f);
    const auto& normal = grid.face_normal(f);
    const double area = grid.face_area(f);

    std::array<double, 2> mu{}, delta{};
    for (int s = 0; s < 2; ++s)
    {
        mu[s] = shear_modulus[cells[s]];
        delta[s] = cell_face_distance(grid, f, cells[s]);
    }
    const FaceCoefficients coef = face_coefficients(area, mu, delta);

    for (int s = 0; s < 2; ++s)
    {
        // Position of this cell among the sorted cells of the face.
        const int rank = cells[s] > cells[1 - s] ? 1 : 0;
        const double sign = grid.sign_of_face_cell(f, cells[s]);

        for (int a = 0; a < nd; ++a)
        {
            m.stress.at(f, a, rank, 0) = -coef.transmissibility * sign;
            m.stress_total_pressure.at(f, a, rank, 0) = normal[a] * coef.xi_tilde[s];
            for (int b = 0; b < nr; ++b)
                m.stress_rotation.at(f, a, rank, b) =
                    -rot.stress_rotation[a * nr + b] * coef.xi_tilde[s];
            m.mass_displacement.at(f, 0, rank, a) = normal[a] * coef.xi[s];
        }
        for (int a = 0; a < nr; ++a)
            for (int b = 0; b < nd; ++b)
                m.rotation_displacement.at(f, a, rank, b) =
                    -rot.rotation_displacement[a * nd + b] * coef.xi[s];
        m.mass_total_pressure.at(f, 0, rank, 0) = -area * coef.delta_mu * sign;
    }
}

/// Rejects a 2d grid that is not parallel to the xy plane.
///
/// The 2d stress and rotation entries use only the x and y components of the face
/// normals. For a grid tilted out of the xy plane these entries are wrong, and so are
/// the ones PorePy computes (a relative error of 1 - cos(tilt) in stress_rotation,
/// rotation_displacement and solid_mass_displacement; PorePy raises an IndexError only
/// from 45 degrees; pmgbergen/porepy#1873). mpxa refuses such grids instead of
/// returning meaningless matrices.
///
/// A grid in a plane z = const has normals with z component exactly zero, and one that
/// was rotated and rotated back has it at round-off (about 1e-16 of the face area). The
/// tolerance of 1e-10 times the face area is far above that. A tilt it lets through is
/// below 1e-10 rad and changes the entries by less than 1e-20 relative.
void validate_planar_2d(const Grid& grid)
{
    constexpr double tolerance = 1e-10;
    for (int f = 0; f < grid.num_faces(); ++f)
    {
        const auto& normal = grid.face_normal(f);
        if (normal.size() > 2 && std::abs(normal[2]) > tolerance * grid.face_area(f))
            throw std::invalid_argument(
                "tpsa: a 2d grid must be parallel to the xy plane, face " + std::to_string(f) +
                " has a normal with a z component (see pmgbergen/porepy#1873)");
    }
}

void validate_input(const Grid& grid, std::span<const double> shear_modulus,
                    std::span<const BoundaryCondition> bc_type,
                    std::span<const double> robin_weight)
{
    if (grid.dim() != 2 && grid.dim() != 3)
        throw std::invalid_argument("tpsa: grid dimension must be 2 or 3");
    if (grid.dim() == 2) validate_planar_2d(grid);
    if (static_cast<int>(shear_modulus.size()) != grid.num_cells())
        throw std::invalid_argument("tpsa: one shear modulus per cell is required");
    for (size_t c = 0; c < shear_modulus.size(); ++c)
        if (!(shear_modulus[c] > 0) || !std::isfinite(shear_modulus[c]))
            throw std::invalid_argument(
                "tpsa: shear modulus must be finite and positive, at cell " + std::to_string(c));

    const int nd = grid.dim();
    const size_t num_entries = size_t(nd) * grid.num_faces();
    if (bc_type.size() != num_entries)
        throw std::invalid_argument("tpsa: one boundary condition per face and component");
    if (!robin_weight.empty() && robin_weight.size() != num_entries)
        throw std::invalid_argument("tpsa: one Robin weight per face and component, or none");
    for (int f = 0; f < grid.num_faces(); ++f)
    {
        if (grid.cells_of_face(f).size() != 1) continue;
        int num_robin = 0;
        for (int a = 0; a < nd; ++a)
        {
            if (bc_type[nd * f + a] != BoundaryCondition::Robin) continue;
            ++num_robin;
            const std::string where =
                " at face " + std::to_string(f) + ", component " + std::to_string(a);
            if (robin_weight.empty())
                throw std::invalid_argument("tpsa: Robin condition without Robin weights" + where);
            const double alpha = robin_weight[nd * f + a];
            if (!(alpha >= 0) || !std::isfinite(alpha))
                throw std::invalid_argument("tpsa: Robin weight must be finite and non-negative" +
                                            where);
        }
        if (num_robin != 0 && num_robin != nd)
            throw std::invalid_argument("tpsa: Robin conditions cannot be mixed with other " +
                                        std::string("conditions on a face, at face ") +
                                        std::to_string(f));
    }
}
}  // namespace

TpsaDiscretization tpsa(const Grid& grid, std::span<const double> shear_modulus)
{
    const std::vector<BoundaryCondition> bc_type(size_t(grid.dim() == 3 ? 3 : 2) * grid.num_faces(),
                                                 BoundaryCondition::Dirichlet);
    return tpsa(grid, shear_modulus, bc_type, {});
}

TpsaDiscretization tpsa(const Grid& grid, std::span<const double> shear_modulus,
                        std::span<const BoundaryCondition> bc_type,
                        std::span<const double> robin_weight)
{
    validate_input(grid, shear_modulus, bc_type, robin_weight);
    const int nd = grid.dim();

    const std::vector<FaceTypes> types = face_types(grid, bc_type);

    Matrices m(grid, types);

    for (int f = 0; f < grid.num_faces(); ++f)
    {
        const RotationBlocks rot = rotation_blocks(nd, grid.face_normal(f));
        if (grid.cells_of_face(f).size() == 1)
            write_boundary_face(grid, f, shear_modulus[grid.cells_of_face(f)[0]], rot, bc_type,
                                robin_weight, m);
        else
            write_internal_face(grid, f, shear_modulus, rot, m);
    }

    TpsaDiscretization out;
    out.stress = m.stress.to_storage(grid);
    out.stress_rotation = m.stress_rotation.to_storage(grid);
    out.stress_total_pressure = m.stress_total_pressure.to_storage(grid);
    out.rotation_displacement = m.rotation_displacement.to_storage(grid);
    out.rotation_rotation = m.rotation_rotation.to_storage(grid);
    out.solid_mass_displacement = m.mass_displacement.to_storage(grid);
    out.solid_mass_total_pressure = m.mass_total_pressure.to_storage(grid);
    out.bound_stress = m.bound_stress.to_storage(grid);
    out.bound_rotation_displacement = m.bound_rotation_displacement.to_storage(grid);
    out.bound_mass_displacement = m.bound_mass_displacement.to_storage(grid);
    return out;
}
