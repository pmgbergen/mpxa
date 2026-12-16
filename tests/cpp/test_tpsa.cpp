// Tests of the two-point stress approximation: hand-computed values on two-cell grids,
// shapes and CSR invariants, and comparison with PorePy's `Tpsa` (reference files).
#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "../../include/discr.h"
#include "../../include/tpsa_detail.h"
#include "hand_built_grids.h"
#include "tpsa_reference.h"

using tpsa_reference::Dense;
using tpsa_reference::to_dense;

namespace
{
std::vector<std::pair<std::string, std::shared_ptr<CompressedDataStorage<double>>>> blocks(
    const TpsaDiscretization& d)
{
    return {{"stress", d.stress},
            {"stress_rotation", d.stress_rotation},
            {"stress_total_pressure", d.stress_total_pressure},
            {"rotation_displacement", d.rotation_displacement},
            {"rotation_rotation", d.rotation_rotation},
            {"solid_mass_displacement", d.solid_mass_displacement},
            {"solid_mass_total_pressure", d.solid_mass_total_pressure}};
}

std::vector<std::pair<std::string, std::shared_ptr<CompressedDataStorage<double>>>> bound_blocks(
    const TpsaDiscretization& d)
{
    return {{"bound_stress", d.bound_stress},
            {"bound_rotation_displacement", d.bound_rotation_displacement},
            {"bound_mass_displacement", d.bound_mass_displacement}};
}

// The face shared by two cells.
int internal_face(const Grid& grid)
{
    for (int f = 0; f < grid.num_faces(); ++f)
        if (grid.cells_of_face(f).size() == 2) return f;
    throw std::runtime_error("no internal face");
}

// Expected entries are compared to 1e-14 relative to the largest entry of the matrix.
void expect_near_value(double actual, double expected, double scale)
{
    EXPECT_NEAR(actual, expected, 1e-14 * scale);
}

// Two cells with shear moduli (1, 4) sharing a unit-area face with cell-face distance 1/2.
// From (3.5), (2.5), (2.6) with w_i = mu_i / delta^i = (2, 8):
//   t = 2 |face| / (delta^0 / mu_0 + delta^1 / mu_1) = 2 / (1/2 + 1/8) = 3.2,
//   Xi_i = w_i / (w_0 + w_1) = (0.2, 0.8),  Xi_tilde_i = w_j / (w_0 + w_1) = (0.8, 0.2),
//   delta^mu = 1 / (2 (w_0 + w_1)) = 0.05.
// With N the face normal and s_i the sign of the face in cell i, (3.7) gives
//   stress               = -t s_i I                    (cell i, same component)
//   stress_rotation      = -R Xi_tilde_i               (R = N x in 3d; 2d: R_hat = (N_y, -N_x))
//   stress_total_pressure = N Xi_tilde_i
//   rotation_displacement = -R Xi_i                    (2d: R_bar = (-N_y, N_x))
//   solid_mass_displacement = N^T Xi_i
//   solid_mass_total_pressure = -|face| delta^mu s_i.
struct TwoCells
{
    static constexpr double t = 3.2, delta_mu = 0.05;
    static constexpr double xi[2] = {0.2, 0.8}, xi_t[2] = {0.8, 0.2};
};

void check_two_cells(const Grid& grid, int nd)
{
    const std::vector<double> mu{1.0, 4.0};
    const auto d = tpsa(grid, mu);
    const int f = internal_face(grid);
    const auto& N = grid.face_normal(f);
    const int nr = nd == 3 ? 3 : 1;

    const Dense stress = to_dense(*d.stress), srot = to_dense(*d.stress_rotation),
                sp = to_dense(*d.stress_total_pressure), rdisp = to_dense(*d.rotation_displacement),
                mdisp = to_dense(*d.solid_mass_displacement),
                mp = to_dense(*d.solid_mass_total_pressure);

    // Rotation operators: R[a][b] for 3d; for 2d R_hat[a] and R_bar[b].
    double R[3][3] = {};
    double rhat[2] = {}, rbar[2] = {};
    if (nd == 3)
    {
        R[0][1] = -N[2];
        R[0][2] = N[1];
        R[1][0] = N[2];
        R[1][2] = -N[0];
        R[2][0] = -N[1];
        R[2][1] = N[0];
    }
    else
    {
        rhat[0] = N[1];
        rhat[1] = -N[0];
        rbar[0] = -N[1];
        rbar[1] = N[0];
    }

    for (int c = 0; c < 2; ++c)
    {
        const double s = grid.sign_of_face_cell(f, c);
        for (int a = 0; a < nd; ++a)
        {
            for (int b = 0; b < nd; ++b)
                expect_near_value(stress(nd * f + a, nd * c + b), a == b ? -TwoCells::t * s : 0.0,
                                  TwoCells::t);
            expect_near_value(sp(nd * f + a, c), N[a] * TwoCells::xi_t[c], 1.0);
            expect_near_value(mdisp(f, nd * c + a), N[a] * TwoCells::xi[c], 1.0);
            for (int b = 0; b < nr; ++b)
            {
                const double r = nd == 3 ? R[a][b] : rhat[a];
                expect_near_value(srot(nd * f + a, nr * c + b), -r * TwoCells::xi_t[c], 1.0);
            }
        }
        for (int a = 0; a < nr; ++a)
            for (int b = 0; b < nd; ++b)
            {
                const double r = nd == 3 ? R[a][b] : rbar[b];
                expect_near_value(rdisp(nr * f + a, nd * c + b), -r * TwoCells::xi[c], 1.0);
            }
        expect_near_value(mp(f, c), -grid.face_area(f) * TwoCells::delta_mu * s, 1.0);
    }

    // A boundary face of cell 0 (Dirichlet): t = 2 |face| mu_0 / delta^0, Xi = 0,
    // Xi_tilde = 1, delta^mu = 0 (A2.26).
    int fb = -1;
    for (int g : grid.faces_of_cell(0))
        if (grid.cells_of_face(g).size() == 1) fb = g;
    ASSERT_GE(fb, 0);
    const auto& Nb = grid.face_normal(fb);
    const double sb = grid.sign_of_face_cell(fb, 0);
    double nn = 0, dist = 0;
    for (int a = 0; a < nd; ++a)
    {
        nn += Nb[a] * Nb[a];
        dist += Nb[a] * (grid.face_center(fb)[a] - grid.cell_center(0)[a]);
    }
    const double delta = std::abs(dist) / std::sqrt(nn);
    const double tb = 2 * grid.face_area(fb) * mu[0] / delta;
    // Xi_tilde = 1 on a Dirichlet face: the rotation block is -R itself.
    auto Rb = [&](int a, int b)
    {
        const double R[3][3] = {{0, -Nb[2], Nb[1]}, {Nb[2], 0, -Nb[0]}, {-Nb[1], Nb[0], 0}};
        return R[a][b];
    };
    const double rhat_b[2] = {Nb[1], -Nb[0]};
    for (int a = 0; a < nd; ++a)
    {
        for (int b = 0; b < nd; ++b)
            expect_near_value(stress(nd * fb + a, b), a == b ? -tb * sb : 0.0, tb);
        expect_near_value(sp(nd * fb + a, 0), Nb[a], 1.0);
        EXPECT_EQ(mdisp(fb, a), 0.0);
        for (int b = 0; b < nr; ++b)
        {
            const double r = nd == 3 ? Rb(a, b) : rhat_b[a];
            expect_near_value(srot(nd * fb + a, b), -r, 1.0);
        }
    }
    for (int a = 0; a < nr; ++a)
        for (int b = 0; b < nd; ++b) EXPECT_EQ(rdisp(nr * fb + a, b), 0.0);
    EXPECT_EQ(mp(fb, 0), 0.0);
}
}  // namespace

TEST(Tpsa, HandComputedTwoCells2d)
{
    auto grid = Grid::create_cartesian_grid(2, {2, 1}, {2.0, 1.0});
    grid->compute_geometry();
    check_two_cells(*grid, 2);
}

TEST(Tpsa, HandComputedTwoCells3d)
{
    auto grid = Grid::create_cartesian_grid(3, {1, 1, 2}, {1.0, 1.0, 2.0});
    grid->compute_geometry();
    check_two_cells(*grid, 3);
}

TEST(Tpsa, ShapesAndCsrInvariants)
{
    for (int nd : {2, 3})
    {
        auto grid = nd == 2 ? Grid::create_cartesian_grid(2, {3, 2}, {1.0, 1.0})
                            : Grid::create_cartesian_grid(3, {2, 2, 2}, {1.0, 1.0, 1.0});
        grid->compute_geometry();
        const int nr = nd == 3 ? 3 : 1, F = grid->num_faces(), C = grid->num_cells();
        const auto d = tpsa(*grid, std::vector<double>(C, 1.0));
        const std::vector<std::pair<int, int>> shapes{
            {nd * F, nd * C}, {nd * F, nr * C}, {nd * F, C}, {nr * F, nd * C},
            {nr * F, nr * C}, {F, nd * C},      {F, C}};
        int i = 0;
        for (const auto& [name, m] : blocks(d))
        {
            SCOPED_TRACE(name);
            EXPECT_EQ(m->num_rows(), shapes[i].first);
            EXPECT_EQ(m->num_cols(), shapes[i].second);
            const auto& ptr = m->row_ptr();
            const auto& col = m->col_idx();
            ASSERT_EQ(static_cast<int>(ptr.size()), m->num_rows() + 1);
            EXPECT_EQ(ptr.front(), 0);
            EXPECT_EQ(ptr.back(), static_cast<int>(col.size()));
            EXPECT_EQ(col.size(), m->data().size());
            for (int r = 0; r < m->num_rows(); ++r)
            {
                EXPECT_LE(ptr[r], ptr[r + 1]);
                for (int k = ptr[r] + 1; k < ptr[r + 1]; ++k) EXPECT_LT(col[k - 1], col[k]);
            }
            ++i;
        }
        EXPECT_EQ(d.rotation_rotation->data().size(), 0u);
    }
}

TEST(Tpsa, MatchesPorePy)
{
    for (const auto& name : tpsa_reference::case_names())
    {
        SCOPED_TRACE(name);
        auto ref = tpsa_reference::read_case(name);
        const auto d = tpsa(*ref.grid, ref.mu);
        for (const auto& [key, m] : blocks(d))
        {
            SCOPED_TRACE(key);
            EXPECT_LE(
                tpsa_reference::max_row_relative_difference(to_dense(*m), ref.matrices.at(key)),
                1e-12);
        }
    }
}

// The conditions of a reference case with boundary conditions: PorePy's types (0 Dirichlet,
// 1 Neumann, 2 Robin, -1 internal face, which has no condition) as the enum.
std::vector<BoundaryCondition> to_conditions(const std::vector<int>& types)
{
    std::vector<BoundaryCondition> bc;
    for (int t : types)
        bc.push_back(t == 1   ? BoundaryCondition::Neumann
                     : t == 2 ? BoundaryCondition::Robin
                              : BoundaryCondition::Dirichlet);
    return bc;
}

// All ten matrices, all entries, including Robin conditions (PorePy's own formulas).
TEST(Tpsa, MatchesPorePyWithBoundaryConditions)
{
    for (const auto& name : tpsa_reference::bc_case_names())
    {
        SCOPED_TRACE(name);
        auto ref = tpsa_reference::read_case(name);
        ASSERT_TRUE(ref.has_bc);
        const bool robin =
            std::find(ref.bc_type.begin(), ref.bc_type.end(), 2) != ref.bc_type.end();
        const auto bc = to_conditions(ref.bc_type);
        const auto d =
            tpsa(*ref.grid, ref.mu, bc,
                 robin ? std::span<const double>(ref.robin_weight) : std::span<const double>());
        auto all = blocks(d);
        for (const auto& b : bound_blocks(d)) all.push_back(b);
        for (const auto& [key, m] : all)
        {
            SCOPED_TRACE(key);
            EXPECT_LE(tpsa_reference::max_row_relative_difference(to_dense(*m),
                                                                  ref.matrices.at(key), 1e-15),
                      1e-12);
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers of the implementation
// ---------------------------------------------------------------------------
namespace
{
using tpsa_detail::face_coefficients;

std::unique_ptr<Grid> cartesian(int nd, std::vector<int> n)
{
    auto grid = Grid::create_cartesian_grid(nd, n, std::vector<double>(nd, 1.0));
    grid->compute_geometry();
    return grid;
}
}  // namespace

TEST(TpsaDetail, FaceCoefficientsEqualCells)
{
    // mu = 3, delta = 0.5 on both sides: w = 6, so Xi = Xi~ = 1/2, delta^mu = 1/(4 w),
    // t = 2 |k| / (2 * 0.5 / 3) = 6 |k|.
    const double mu[2] = {3, 3}, delta[2] = {0.5, 0.5};
    const auto c = face_coefficients(2.0, mu, delta);
    EXPECT_DOUBLE_EQ(c.transmissibility, 12.0);
    for (int s = 0; s < 2; ++s)
    {
        EXPECT_DOUBLE_EQ(c.xi[s], 0.5);
        EXPECT_DOUBLE_EQ(c.xi_tilde[s], 0.5);
    }
    EXPECT_DOUBLE_EQ(c.delta_mu, 1.0 / 24.0);
}

TEST(TpsaDetail, FaceCoefficientsUnequalCells)
{
    // Same data as the hand-computed grid test: mu = (1, 4), delta = 1/2, unit area.
    const double mu[2] = {1, 4}, delta[2] = {0.5, 0.5};
    const auto c = face_coefficients(1.0, mu, delta);
    EXPECT_NEAR(c.transmissibility, 3.2, 1e-15 * 3.2);
    EXPECT_NEAR(c.xi[0], 0.2, 1e-16);
    EXPECT_NEAR(c.xi[1], 0.8, 1e-16);
    EXPECT_NEAR(c.xi_tilde[0], 0.8, 1e-16);
    EXPECT_NEAR(c.xi_tilde[1], 0.2, 1e-16);
    EXPECT_NEAR(c.delta_mu, 0.05, 1e-16);

    // Different distances: w = (2/0.25, 5/1) = (8, 5).
    const double mu2[2] = {2, 5}, delta2[2] = {0.25, 1.0};
    const auto d = face_coefficients(3.0, mu2, delta2);
    EXPECT_NEAR(d.transmissibility, 2 * 3.0 / (0.125 + 0.2), 1e-14);
    EXPECT_NEAR(d.xi[0], 8.0 / 13.0, 1e-15);
    EXPECT_NEAR(d.xi_tilde[0], 5.0 / 13.0, 1e-15);
    EXPECT_NEAR(d.xi[1], 5.0 / 13.0, 1e-15);
    EXPECT_NEAR(d.xi_tilde[1], 8.0 / 13.0, 1e-15);
    EXPECT_NEAR(d.delta_mu, 1.0 / 26.0, 1e-16);
}

TEST(TpsaDetail, FaceCoefficientsDirichletFace)
{
    const double mu[1] = {2}, delta[1] = {0.25};
    const auto c = face_coefficients(3.0, mu, delta);
    EXPECT_DOUBLE_EQ(c.transmissibility, 2 * 3.0 * 2 / 0.25);
    EXPECT_EQ(c.xi[0], 0.0);
    EXPECT_EQ(c.xi_tilde[0], 1.0);
    EXPECT_EQ(c.delta_mu, 0.0);
}

TEST(TpsaDetail, FaceCoefficientsLargeContrast)
{
    // mu = (1, 1e12), equal distances: the small weights Xi_0 and Xi~_1 are 1/(1e12 + 1)
    // and must not be computed as 1 - Xi.
    const double mu[2] = {1, 1e12}, delta[2] = {1, 1};
    const auto c = face_coefficients(1.0, mu, delta);
    const double small = 1.0 / (1e12 + 1.0);
    EXPECT_NEAR(c.xi[0], small, 1e-15 * small);
    EXPECT_NEAR(c.xi_tilde[1], small, 1e-15 * small);
    for (int s = 0; s < 2; ++s)
    {
        EXPECT_TRUE(std::isfinite(c.xi[s]) && c.xi[s] >= 0 && c.xi[s] <= 1);
        EXPECT_TRUE(std::isfinite(c.xi_tilde[s]) && c.xi_tilde[s] >= 0 && c.xi_tilde[s] <= 1);
    }
    EXPECT_TRUE(std::isfinite(c.transmissibility));
    EXPECT_TRUE(std::isfinite(c.delta_mu));
    EXPECT_NEAR(c.delta_mu, 0.5 / (1e12 + 1.0), 1e-15 * c.delta_mu);
}

TEST(TpsaDetail, RotationBlocks3dIsCrossProduct)
{
    std::mt19937 gen(7);
    std::uniform_real_distribution<double> dist(-1, 1);
    for (int trial = 0; trial < 20; ++trial)
    {
        const std::vector<double> n{dist(gen), dist(gen), dist(gen)};
        const double v[3] = {dist(gen), dist(gen), dist(gen)};
        const double cross[3] = {n[1] * v[2] - n[2] * v[1], n[2] * v[0] - n[0] * v[2],
                                 n[0] * v[1] - n[1] * v[0]};
        const auto blocks = tpsa_detail::rotation_blocks(3, n);
        for (int a = 0; a < 3; ++a)
        {
            double r = 0, r2 = 0;
            for (int b = 0; b < 3; ++b)
            {
                r += blocks.stress_rotation[3 * a + b] * v[b];
                r2 += blocks.rotation_displacement[3 * a + b] * v[b];
            }
            EXPECT_NEAR(r, cross[a], 1e-15);
            EXPECT_NEAR(r2, cross[a], 1e-15);
        }
    }
}

TEST(TpsaDetail, RotationBlocks2d)
{
    // R_hat = (N_y, -N_x)^T (column of the stress), R_bar = (-N_y, N_x) (row of the
    // rotation equation), eq. (A4.6), (A4.7).
    const std::vector<double> n{0.3, -1.7};
    const auto blocks = tpsa_detail::rotation_blocks(2, n);
    EXPECT_EQ(blocks.stress_rotation[0], -1.7);
    EXPECT_EQ(blocks.stress_rotation[1], -0.3);
    EXPECT_EQ(blocks.rotation_displacement[0], 1.7);
    EXPECT_EQ(blocks.rotation_displacement[1], 0.3);
}

TEST(TpsaDetail, CellFaceDistanceOnRotatedFace)
{
    auto grid = cartesian(2, {1, 1});
    auto normals = grid->face_normals();
    auto centers = grid->face_centers();
    auto cell_centers = grid->cell_centers();
    auto areas = grid->face_areas();
    normals[0] = {1.2, 1.6};  // length 2, direction (0.6, 0.8)
    areas[0] = 2.0;
    centers[0] = {1.0, 1.0};
    cell_centers[0] = {0.0, 0.0};
    grid->set_face_normals(normals);
    grid->set_face_centers(centers);
    grid->set_cell_centers(cell_centers);
    grid->set_face_areas(areas);
    // |N . (x_f - x_c)| / |k| = (0.6 + 0.8) = 1.4.
    EXPECT_NEAR(tpsa_detail::cell_face_distance(*grid, 0, 0), 1.4, 1e-15);

    // A face whose area vector is shorter than its area (non-planar face): the normal is
    // divided by the area. |N| = 2, |k| = 2.5: 2.8 / 2.5 = 1.12.
    areas[0] = 2.5;
    grid->set_face_areas(areas);
    EXPECT_NEAR(tpsa_detail::cell_face_distance(*grid, 0, 0), 1.12, 1e-15);
}

TEST(TpsaDetail, BuildPatternOnTwoByTwoGrid)
{
    auto grid = cartesian(2, {2, 2});
    ASSERT_EQ(grid->num_faces(), 12);
    // Faces between cells 0 and 1, and a boundary face of cell 0.
    int internal = -1, boundary = -1;
    for (int f = 0; f < grid->num_faces(); ++f)
    {
        const auto cells = grid->cells_of_face(f);
        if (cells.size() == 2 && std::min(cells[0], cells[1]) == 0 &&
            std::max(cells[0], cells[1]) == 1)
            internal = f;
        if (cells.size() == 1 && cells[0] == 0) boundary = f;
    }
    ASSERT_GE(internal, 0);
    ASSERT_GE(boundary, 0);
    using tpsa_detail::BoundaryRule;
    // Homogeneous Dirichlet conditions on the boundary faces.
    const std::vector<tpsa_detail::FaceTypes> types(grid->num_faces(), {false, true});
    auto row = [](const tpsa_detail::CsrPattern& p, int r)
    {
        return std::vector<int>(p.col_idx.begin() + p.row_ptr[r],
                                p.col_idx.begin() + p.row_ptr[r + 1]);
    };

    // stress: one entry per cell and component; row 2 f + a holds columns 2 c + a.
    const auto stress =
        tpsa_detail::build_pattern(*grid, {2, 2, 1, true, true, BoundaryRule::Always}, types);
    EXPECT_EQ(row(stress, 2 * internal + 1), (std::vector<int>{1, 3}));
    EXPECT_EQ(row(stress, 2 * boundary), (std::vector<int>{0}));
    EXPECT_EQ(stress.col_idx.size(), size_t(2 * (4 * 2 + 8 * 1)));

    // rotation_displacement (nr = 1): nd entries per cell, internal faces only.
    const auto rdisp =
        tpsa_detail::build_pattern(*grid, {1, 2, 2, false, true, BoundaryRule::Never}, types);
    EXPECT_EQ(row(rdisp, internal), (std::vector<int>{0, 1, 2, 3}));
    EXPECT_TRUE(row(rdisp, boundary).empty());
    EXPECT_EQ(rdisp.col_idx.size(), size_t(4 * 4));

    // stress_total_pressure: one column per cell, all faces.
    const auto sp =
        tpsa_detail::build_pattern(*grid, {2, 1, 1, false, true, BoundaryRule::Always}, types);
    EXPECT_EQ(row(sp, 2 * internal), (std::vector<int>{0, 1}));
    EXPECT_EQ(row(sp, 2 * boundary + 1), (std::vector<int>{0}));

    // An empty matrix still has its shape.
    const auto empty =
        tpsa_detail::build_pattern(*grid, {1, 1, 0, false, false, BoundaryRule::Never}, types);
    EXPECT_TRUE(empty.col_idx.empty());
    EXPECT_EQ(empty.row_ptr.size(), size_t(grid->num_faces() + 1));
}

// A boundary face is stored according to the rule of the matrix and the types of the face;
// the whole block of the face is stored, and internal faces follow `internal` alone.
TEST(TpsaDetail, BuildPatternAppliesBoundaryRules)
{
    using tpsa_detail::BoundaryRule;
    auto grid = cartesian(2, {2, 2});
    std::vector<int> boundary_faces;
    for (int f = 0; f < grid->num_faces(); ++f)
        if (grid->cells_of_face(f).size() == 1) boundary_faces.push_back(f);
    ASSERT_GE(boundary_faces.size(), 3u);
    // Face 0: all Dirichlet; face 1: all Neumann; face 2: mixed or Robin; others Dirichlet.
    // FaceTypes is {not all Dirichlet, not all Neumann}.
    std::vector<tpsa_detail::FaceTypes> types(grid->num_faces(), {false, true});
    types[boundary_faces[1]] = {true, false};
    types[boundary_faces[2]] = {true, true};

    auto count = [&](BoundaryRule rule, bool internal)
    {
        const auto p = tpsa_detail::build_pattern(*grid, {1, 1, 1, false, internal, rule}, types);
        std::vector<size_t> per_face;
        for (int f : boundary_faces) per_face.push_back(p.row_ptr[f + 1] - p.row_ptr[f]);
        return std::make_pair(per_face, p.col_idx.size());
    };
    const size_t n_boundary = boundary_faces.size();
    auto [never, never_total] = count(BoundaryRule::Never, false);
    EXPECT_EQ(never_total, 0u);
    auto [always, always_total] = count(BoundaryRule::Always, true);
    EXPECT_EQ(always[1], 1u);
    EXPECT_EQ(always_total, 4u * 2 + n_boundary);
    auto [not_neu, not_neu_total] = count(BoundaryRule::UnlessAllNeumann, false);
    EXPECT_EQ(not_neu[0], 1u);
    EXPECT_EQ(not_neu[1], 0u);
    EXPECT_EQ(not_neu[2], 1u);
    EXPECT_EQ(not_neu_total, n_boundary - 1);
    auto [not_dir, not_dir_total] = count(BoundaryRule::UnlessAllDirichlet, false);
    EXPECT_EQ(not_dir[0], 0u);
    EXPECT_EQ(not_dir[1], 1u);
    EXPECT_EQ(not_dir[2], 1u);
    EXPECT_EQ(not_dir_total, 2u);
}

TEST(TpsaDetail, PatternIsSortedAndIndependentOfMaterial)
{
    auto grid = cartesian(3, {2, 2, 2});
    const auto a = tpsa(*grid, std::vector<double>(8, 1.0));
    std::vector<double> mu{1, 5, 2, 9, 3, 7, 4, 1e3};
    const auto b = tpsa(*grid, mu);
    EXPECT_EQ(a.stress->col_idx(), b.stress->col_idx());
    EXPECT_EQ(a.rotation_displacement->row_ptr(), b.rotation_displacement->row_ptr());
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------
TEST(Tpsa, RejectsInvalidInput)
{
    auto grid = cartesian(2, {2, 2});
    EXPECT_THROW(tpsa(*grid, std::vector<double>(3, 1.0)), std::invalid_argument);
    EXPECT_THROW(tpsa(*grid, std::vector<double>(5, 1.0)), std::invalid_argument);
    for (double bad : {0.0, -1.0, std::nan(""), HUGE_VAL})
    {
        std::vector<double> mu(4, 1.0);
        mu[2] = bad;
        EXPECT_THROW(tpsa(*grid, mu), std::invalid_argument) << "mu = " << bad;
    }
    auto line = Grid::create_cartesian_grid(1, {3}, {1.0});
    line->compute_geometry();
    EXPECT_THROW(tpsa(*line, std::vector<double>(3, 1.0)), std::invalid_argument);
}

TEST(Tpsa, ThrowsForZeroCellFaceDistance)
{
    auto grid = cartesian(2, {2, 1});
    auto cell_centers = grid->cell_centers();
    const int f = grid->faces_of_cell(0)[0];
    cell_centers[0] = grid->face_center(f);  // cell centre on one of its faces
    grid->set_cell_centers(cell_centers);
    EXPECT_THROW(tpsa(*grid, std::vector<double>(2, 1.0)), std::runtime_error);
}

// Three triangles that all contain the face (0, 0)-(1, 0): not a valid grid for a
// finite volume method, which tpsa() must report instead of dropping a cell.
TEST(Tpsa, RejectsFaceWithMoreThanTwoCells)
{
    const std::vector<test_grids::Vec> nodes = {{0, 0}, {1, 0}, {0.5, 1}, {0.5, -1}, {0.5, 2}};
    const std::vector<std::vector<int>> face_nodes = {{0, 1}, {0, 2}, {1, 2}, {0, 3},
                                                      {1, 3}, {0, 4}, {1, 4}};
    auto grid = test_grids::build_grid(2, nodes, face_nodes, {{0, 1, 2}, {0, 3, 4}, {0, 5, 6}});
    EXPECT_THROW(tpsa(*grid, std::vector<double>(3, 1.0)), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Boundary conditions
// ---------------------------------------------------------------------------
namespace
{
using BC = BoundaryCondition;
constexpr BC D = BC::Dirichlet, N = BC::Neumann, R = BC::Robin;

// Conditions of every face and component: `types` on the boundary face `face`, Dirichlet
// elsewhere.
std::vector<BC> conditions_on_face(const Grid& grid, int face, std::vector<BC> types)
{
    const int nd = grid.dim();
    std::vector<BC> bc(size_t(nd) * grid.num_faces(), D);
    for (int a = 0; a < nd; ++a) bc[nd * face + a] = types[a];
    return bc;
}

// The face of a single-cell grid on the high (or low) side in direction `axis`.
int face_on_side(const Grid& grid, int axis, bool high)
{
    for (int f : grid.faces_of_cell(0))
        if ((grid.face_center(f)[axis] > grid.cell_center(0)[axis]) == high &&
            std::abs(grid.face_normal(f)[axis]) > 0)
            return f;
    throw std::runtime_error("no such face");
}

// The entries of the rows of one face in all ten matrices of a single-cell grid, row-major
// blocks as in the matrix (rows of the face x columns of the cell, or of the face for the
// boundary matrices): the stress is the diagonal of an nd x nd block.
struct FaceBlocks
{
    std::vector<double> stress, stress_rotation, stress_total_pressure, rotation_displacement,
        rotation_rotation, mass_displacement, mass_total_pressure, bound_stress,
        bound_rotation_displacement, bound_mass_displacement;
};

// Compares the rows of `face` of `m` (columns [col0, col0 + cols)) with `expected` to 1e-14
// relative to the largest expected entry (or 1); all other columns must be zero.
void expect_rows(const Dense& m, int rows_per_face, int face, int col0, int cols,
                 const std::vector<double>& expected, const std::string& name)
{
    SCOPED_TRACE(name);
    ASSERT_EQ(expected.size(), size_t(rows_per_face) * cols);
    double scale = 1.0;
    for (double x : expected) scale = std::max(scale, std::abs(x));
    for (int a = 0; a < rows_per_face; ++a)
        for (int j = 0; j < m.cols; ++j)
        {
            const bool inside = j >= col0 && j < col0 + cols;
            const double want = inside ? expected[a * cols + (j - col0)] : 0.0;
            EXPECT_NEAR(m(rows_per_face * face + a, j), want, 1e-14 * scale)
                << "row " << a << ", column " << j;
        }
}

void expect_face(const Grid& grid, const TpsaDiscretization& d, int face, const FaceBlocks& e)
{
    const int nd = grid.dim(), nr = nd == 3 ? 3 : 1;
    expect_rows(to_dense(*d.stress), nd, face, 0, nd, e.stress, "stress");
    expect_rows(to_dense(*d.stress_rotation), nd, face, 0, nr, e.stress_rotation,
                "stress_rotation");
    expect_rows(to_dense(*d.stress_total_pressure), nd, face, 0, 1, e.stress_total_pressure,
                "stress_total_pressure");
    expect_rows(to_dense(*d.rotation_displacement), nr, face, 0, nd, e.rotation_displacement,
                "rotation_displacement");
    expect_rows(to_dense(*d.rotation_rotation), nr, face, 0, nr, e.rotation_rotation,
                "rotation_rotation");
    expect_rows(to_dense(*d.solid_mass_displacement), 1, face, 0, nd, e.mass_displacement,
                "solid_mass_displacement");
    expect_rows(to_dense(*d.solid_mass_total_pressure), 1, face, 0, 1, e.mass_total_pressure,
                "solid_mass_total_pressure");
    expect_rows(to_dense(*d.bound_stress), nd, face, nd * face, nd, e.bound_stress, "bound_stress");
    expect_rows(to_dense(*d.bound_rotation_displacement), nr, face, nd * face, nd,
                e.bound_rotation_displacement, "bound_rotation_displacement");
    expect_rows(to_dense(*d.bound_mass_displacement), 1, face, nd * face, nd,
                e.bound_mass_displacement, "bound_mass_displacement");
}

std::unique_ptr<Grid> single_cell(std::vector<int> n, std::vector<double> size)
{
    auto grid = Grid::create_cartesian_grid(int(n.size()), n, size);
    grid->compute_geometry();
    return grid;
}
}  // namespace

// Coefficients of one component (area 2, mu 3, delta 1/2, so w = 2 mu / delta = 12):
//   Dirichlet: t = 2 * 2 * 3 / (1/2) = 24, Xi = 0, Xi~ = 1, m = 12, d = 1, b = t;
//   Neumann:   t = 0, Xi = 1, Xi~ = 0, m = 12, d = 1 / (2 * 12), b = 1;
//   Robin alpha = 6: m = 18, Xi = 12/18, Xi~ = 6/18, t = 2 * 2 * 6 * 3 / (6/2 + 3) = 12,
//              d = 1 / (2 * 18) + 6 / 18 = 13/36, b = Xi + t.
TEST(TpsaDetail, BoundaryCoefficientsHandValues)
{
    using tpsa_detail::boundary_coefficients;
    const auto dir = boundary_coefficients(2, 3, 0.5, D, 0);
    EXPECT_EQ(dir.transmissibility, 24.0);
    EXPECT_EQ(dir.xi, 0.0);
    EXPECT_EQ(dir.xi_tilde, 1.0);
    EXPECT_EQ(dir.weight, 12.0);
    EXPECT_EQ(dir.data_weight, 1.0);
    EXPECT_EQ(dir.stress_datum, 24.0);

    const auto neu = boundary_coefficients(2, 3, 0.5, N, 0);
    EXPECT_EQ(neu.transmissibility, 0.0);
    EXPECT_EQ(neu.xi, 1.0);
    EXPECT_EQ(neu.xi_tilde, 0.0);
    EXPECT_EQ(neu.weight, 12.0);
    EXPECT_NEAR(neu.data_weight, 1.0 / 24, 1e-16);
    EXPECT_EQ(neu.stress_datum, 1.0);

    const auto rob = boundary_coefficients(2, 3, 0.5, R, 6);
    EXPECT_NEAR(rob.transmissibility, 12.0, 1e-14);
    EXPECT_NEAR(rob.xi, 2.0 / 3, 1e-16);
    EXPECT_NEAR(rob.xi_tilde, 1.0 / 3, 1e-16);
    EXPECT_EQ(rob.weight, 18.0);
    EXPECT_NEAR(rob.data_weight, 13.0 / 36, 1e-16);
    EXPECT_NEAR(rob.stress_datum, 2.0 / 3 + 12, 1e-14);
}

TEST(TpsaDetail, RobinWithZeroWeightIsNeumannBitwise)
{
    using tpsa_detail::boundary_coefficients;
    for (double mu : {1e-12, 0.3, 7.0, 1e12})
    {
        const auto neu = boundary_coefficients(0.7, mu, 0.45, N, 0);
        const auto rob = boundary_coefficients(0.7, mu, 0.45, R, 0.0);
        EXPECT_EQ(rob.transmissibility, neu.transmissibility);
        EXPECT_EQ(rob.xi, neu.xi);
        EXPECT_EQ(rob.xi_tilde, neu.xi_tilde);
        EXPECT_EQ(rob.weight, neu.weight);
        EXPECT_EQ(rob.data_weight, neu.data_weight);
        EXPECT_EQ(rob.stress_datum, neu.stress_datum);
    }
}

TEST(TpsaDetail, BoundaryCoefficientsStayFinite)
{
    using tpsa_detail::boundary_coefficients;
    // Large Robin weights approach Dirichlet, large and small moduli stay finite.
    for (double mu : {1e-12, 1.0, 1e12})
        for (double scale : {1e-12, 1.0, 1e12})
            for (BC type : {D, N, R})
            {
                const double w = 2 * mu / 0.5;
                const auto c = boundary_coefficients(0.3, mu, 0.5, type, scale * w);
                for (double x : {c.transmissibility, c.xi, c.xi_tilde, c.weight, c.data_weight,
                                 c.stress_datum})
                    EXPECT_TRUE(std::isfinite(x)) << "mu " << mu << " scale " << scale;
                EXPECT_NEAR(c.xi + c.xi_tilde, 1.0, 1e-15);
            }
    const auto stiff = boundary_coefficients(1.0, 1.0, 1.0, R, 1e12 * 2.0);
    EXPECT_NEAR(stiff.xi_tilde, 1.0, 1e-11);
    EXPECT_NEAR(stiff.transmissibility, 2.0, 1e-10);
}

TEST(TpsaDetail, ClosestComponentTakesFirstOnTies)
{
    using tpsa_detail::closest_component;
    EXPECT_EQ(closest_component(2, std::vector<double>{0.3, -0.8}), 1);
    EXPECT_EQ(closest_component(2, std::vector<double>{-0.9, 0.8}), 0);
    EXPECT_EQ(closest_component(2, std::vector<double>{0.5, -0.5}), 0);
    EXPECT_EQ(closest_component(3, std::vector<double>{0.1, 0.5, -0.5}), 1);
    EXPECT_EQ(closest_component(3, std::vector<double>{0.1, 0.2, -0.5}), 2);
}

// A 2 x 1 cell with mu = 3. Face x+ has area 1, N = (1, 0), s = +1, delta = 1, so w = 6.
// Dirichlet in x, Neumann in y (t = (6, 0), Xi = (0, 1), Xi~ = (1, 0), d = (1, 1/6),
// b = (6, 1)); A = w = 6; the closest component x is Dirichlet, so P = 0.
// R_hat = (N_y, -N_x) = (0, -1), R_bar = (-N_y, N_x) = (0, 1). The table of
// boundary entries in discr.h gives
//   stress -s t = (-6, 0); stress_rotation -[a != N] R_hat_a Xi~_a = (0, 0);
//   stress_total_pressure [a != N] N_a Xi~_a = (1, 0); rotation_displacement -R_bar_b Xi_b =
//   (0, -1); rotation_rotation -s sum_a [a != D] R_bar_a R_hat_a / (A |k|) = 1/6;
//   solid_mass_displacement N_b Xi_b = (0, 0); solid_mass_total_pressure -s P |k| / A = 0;
//   bound_stress s b = (6, 1); bound_rotation_displacement -R_bar_b d_b = (0, -1/6);
//   bound_mass_displacement N_b d_b = (1, 0).
TEST(Tpsa, HandComputedMixedFace2dPositiveSign)
{
    auto grid = single_cell({1, 1}, {2.0, 1.0});
    const int f = face_on_side(*grid, 0, true);
    ASSERT_EQ(grid->sign_of_face_cell(f, 0), 1);
    const auto bc = conditions_on_face(*grid, f, {D, N});
    const auto d = tpsa(*grid, std::vector<double>{3.0}, bc, {});
    FaceBlocks e;
    e.stress = {-6, 0, 0, 0};
    e.stress_rotation = {0, 0};
    e.stress_total_pressure = {1, 0};
    e.rotation_displacement = {0, -1};
    e.rotation_rotation = {1.0 / 6};
    e.mass_displacement = {0, 0};
    e.mass_total_pressure = {0};
    e.bound_stress = {6, 0, 0, 1};
    e.bound_rotation_displacement = {0, -1.0 / 6};
    e.bound_mass_displacement = {1, 0};
    expect_face(*grid, d, f, e);
}

// Face y- of the same cell: area 2, N = (0, 2), s = -1, delta = 1/2, w = 12; Dirichlet in x,
// Neumann in y: t = (24, 0), Xi = (0, 1), Xi~ = (1, 0), d = (1, 1/24), b = (24, 1); A = 12;
// the closest component y is Neumann, so P = 1. R_hat = (2, 0), R_bar = (-2, 0).
//   stress -s t = (24, 0); stress_rotation = (-R_hat_0 Xi~_0, 0) = (-2, 0);
//   stress_total_pressure = (0, 0); rotation_displacement = (0, 0); rotation_rotation = 0;
//   solid_mass_displacement N_b Xi_b = (0, 2); solid_mass_total_pressure = -s P |k| / A = 1/6;
//   bound_stress s b = (-24, -1); bound_rotation_displacement = (2, 0);
//   bound_mass_displacement = (0, 2/24).
TEST(Tpsa, HandComputedMixedFace2dNegativeSign)
{
    auto grid = single_cell({1, 1}, {2.0, 1.0});
    const int f = face_on_side(*grid, 1, false);
    ASSERT_EQ(grid->sign_of_face_cell(f, 0), -1);
    const auto bc = conditions_on_face(*grid, f, {D, N});
    const auto d = tpsa(*grid, std::vector<double>{3.0}, bc, {});
    FaceBlocks e;
    e.stress = {24, 0, 0, 0};
    e.stress_rotation = {-2, 0};
    e.stress_total_pressure = {0, 0};
    e.rotation_displacement = {0, 0};
    e.rotation_rotation = {0};
    e.mass_displacement = {0, 2};
    e.mass_total_pressure = {1.0 / 6};
    e.bound_stress = {-24, 0, 0, -1};
    e.bound_rotation_displacement = {2, 0};
    e.bound_mass_displacement = {0, 2.0 / 24};
    expect_face(*grid, d, f, e);
}

// Face x+ with Robin weights alpha = (6, 3) (A2 form: sigma_a + alpha_a u_a = g_a), mu = 3,
// delta = 1, |k| = 1, w = 6:
//   x: m = 12, Xi = 1/2, Xi~ = 1/2, t = 2 * 6 * 3 / (6 + 3) = 4, d = 1/12 + 6/12 = 7/12,
//      b = Xi + t = 9/2;
//   y: m = 9, Xi = 2/3, Xi~ = 1/3, t = 2 * 3 * 3 / (3 + 3) = 3, d = 1/9 + 3/9 = 4/9,
//      b = 2/3 + 3 = 11/3.
// A = w + sum alpha_a N_a^2 / |k|^2 = 12; the closest component x is not Dirichlet: P = 1.
// R_hat = (0, -1), R_bar = (0, 1), s = +1:
//   stress (-4, -3); stress_rotation -R_hat_a Xi~_a = (0, 1/3);
//   stress_total_pressure N_a Xi~_a = (1/2, 0); rotation_displacement -R_bar_b Xi_b = (0, -2/3);
//   rotation_rotation -sum_a R_bar_a R_hat_a / (A |k|) = 1/12;
//   solid_mass_displacement N_b Xi_b = (1/2, 0); solid_mass_total_pressure -s P |k| / A = -1/12;
//   bound_stress (9/2, 11/3); bound_rotation_displacement -R_bar_b d_b = (0, -4/9);
//   bound_mass_displacement N_b d_b = (7/12, 0).
TEST(Tpsa, HandComputedRobinFace2d)
{
    auto grid = single_cell({1, 1}, {2.0, 1.0});
    const int f = face_on_side(*grid, 0, true);
    const auto bc = conditions_on_face(*grid, f, {R, R});
    std::vector<double> alpha(bc.size(), 0.0);
    alpha[2 * f] = 6;
    alpha[2 * f + 1] = 3;
    const auto d = tpsa(*grid, std::vector<double>{3.0}, bc, alpha);
    FaceBlocks e;
    e.stress = {-4, 0, 0, -3};
    e.stress_rotation = {0, 1.0 / 3};
    e.stress_total_pressure = {0.5, 0};
    e.rotation_displacement = {0, -2.0 / 3};
    e.rotation_rotation = {1.0 / 12};
    e.mass_displacement = {0.5, 0};
    e.mass_total_pressure = {-1.0 / 12};
    e.bound_stress = {4.5, 0, 0, 11.0 / 3};
    e.bound_rotation_displacement = {0, -4.0 / 9};
    e.bound_mass_displacement = {7.0 / 12, 0};
    expect_face(*grid, d, f, e);
}

// A 3d cell of size 2 x 1 x 1/2, mu = 3. Face x+: |k| = 1/2, N = (1/2, 0, 0), s = +1,
// delta = 1, w = 6, A = 6, R = [[0, 0, 0], [0, 0, -1/2], [0, 1/2, 0]] (rows N x e_b),
// R R = diag(0, -1/4, -1/4).
//
// Normal Neumann, tangential Dirichlet (types N, D, D): t = (0, 3, 3), Xi = (1, 0, 0),
// Xi~ = (0, 1, 1), d = (1/3, 1, 1), b = (1, 3, 3); P = 1 (x is not Dirichlet).
//   stress -s t = (0, -3, -3); stress_rotation -[a != N] R_ab Xi~_b has the entries
//   (1, 2) = 1/2 and (2, 1) = -1/2; stress_total_pressure = 0; rotation_displacement
//   -R_ab Xi_b = 0 (column x of R is zero); rotation_rotation -s [a != D] (R R)_ab / (A |k|)
//   = 0 (row x of R R is zero); solid_mass_displacement N_b Xi_b = (1/2, 0, 0);
//   solid_mass_total_pressure = -s P |k| / A = -1/12; bound_stress (1, 3, 3);
//   bound_rotation_displacement -R_ab d_b: (1, 2) = 1/2, (2, 1) = -1/2;
//   bound_mass_displacement N_b d_b = (1/6, 0, 0).
TEST(Tpsa, HandComputedRollerFace3d)
{
    auto grid = single_cell({1, 1, 1}, {2.0, 1.0, 0.5});
    const int f = face_on_side(*grid, 0, true);
    ASSERT_EQ(grid->sign_of_face_cell(f, 0), 1);
    const auto d =
        tpsa(*grid, std::vector<double>{3.0}, conditions_on_face(*grid, f, {N, D, D}), {});
    FaceBlocks e;
    e.stress = {0, 0, 0, 0, -3, 0, 0, 0, -3};
    e.stress_rotation = {0, 0, 0, 0, 0, 0.5, 0, -0.5, 0};
    e.stress_total_pressure = {0, 0, 0};
    e.rotation_displacement = std::vector<double>(9, 0.0);
    e.rotation_rotation = std::vector<double>(9, 0.0);
    e.mass_displacement = {0.5, 0, 0};
    e.mass_total_pressure = {-1.0 / 12};
    e.bound_stress = {1, 0, 0, 0, 3, 0, 0, 0, 3};
    e.bound_rotation_displacement = {0, 0, 0, 0, 0, 0.5, 0, -0.5, 0};
    e.bound_mass_displacement = {1.0 / 6, 0, 0};
    expect_face(*grid, d, f, e);
}

// The same face with Dirichlet in x and z and Neumann in y: the tangential components have
// different types. t = (3, 0, 3), Xi = (0, 1, 0), Xi~ = (1, 0, 1), d = (1, 1/3, 1),
// b = (3, 1, 3); the closest component x is Dirichlet, so P = 0.
// PorePy's filters give stress_rotation = 0: the rows of Dirichlet components x and z
// keep only the columns whose component is not Neumann, and R_ab is non-zero only for
// (a, b) = (1, 2), (2, 1), where the row is Neumann or the column is. (A per-row weight
// -Xi~_a R_ab would give (2, 1) = -1/2 instead.) The zeros are stored.
//   stress (-3, 0, -3); stress_total_pressure (1/2, 0, 0); rotation_displacement
//   -R_ab Xi_b: (2, 1) = -1/2; rotation_rotation -s [a != D] (R R)_ab / (A |k|): the only
//   row that is not Dirichlet is y, (1, 1) = 1/4 / 3 = 1/12; solid_mass_displacement
//   N_b Xi_b = 0; solid_mass_total_pressure = -0 (P = 0); bound_stress (3, 1, 3);
//   bound_rotation_displacement -R_ab d_b: (1, 2) = 1/2, (2, 1) = -1/6;
//   bound_mass_displacement N_b d_b = (1/2, 0, 0).
TEST(Tpsa, HandComputedMixedTangentialFace3d)
{
    auto grid = single_cell({1, 1, 1}, {2.0, 1.0, 0.5});
    const int f = face_on_side(*grid, 0, true);
    const auto d =
        tpsa(*grid, std::vector<double>{3.0}, conditions_on_face(*grid, f, {D, N, D}), {});
    FaceBlocks e;
    e.stress = {-3, 0, 0, 0, 0, 0, 0, 0, -3};
    e.stress_rotation = std::vector<double>(9, 0.0);
    e.stress_total_pressure = {0.5, 0, 0};
    e.rotation_displacement = {0, 0, 0, 0, 0, 0, 0, -0.5, 0};
    e.rotation_rotation = {0, 0, 0, 0, 1.0 / 12, 0, 0, 0, 0};
    e.mass_displacement = {0, 0, 0};
    e.mass_total_pressure = {0};
    e.bound_stress = {3, 0, 0, 0, 1, 0, 0, 0, 3};
    e.bound_rotation_displacement = {0, 0, 0, 0, 0, 0.5, 0, -1.0 / 6, 0};
    e.bound_mass_displacement = {0.5, 0, 0};
    expect_face(*grid, d, f, e);
    // The block of the stress rotation is stored, with its zeros.
    EXPECT_EQ(d.stress_rotation->row_ptr()[3 * (f + 1)] - d.stress_rotation->row_ptr()[3 * f], 9);
}

// The face x- (N = (1/2, 0, 0), s = -1) with types (N, D, D): as for x+ with the sign of the
// stress, the solid mass stabilisation and the rotation-rotation entries reversed:
// stress (0, 3, 3), solid_mass_total_pressure +1/12, bound_stress (-1, -3, -3).
TEST(Tpsa, HandComputedFace3dNegativeSign)
{
    auto grid = single_cell({1, 1, 1}, {2.0, 1.0, 0.5});
    const int f = face_on_side(*grid, 0, false);
    ASSERT_EQ(grid->sign_of_face_cell(f, 0), -1);
    ASSERT_EQ(grid->face_normal(f)[0], 0.5);
    const auto d =
        tpsa(*grid, std::vector<double>{3.0}, conditions_on_face(*grid, f, {N, D, D}), {});
    FaceBlocks e;
    e.stress = {0, 0, 0, 0, 3, 0, 0, 0, 3};
    e.stress_rotation = {0, 0, 0, 0, 0, 0.5, 0, -0.5, 0};
    e.stress_total_pressure = {0, 0, 0};
    e.rotation_displacement = std::vector<double>(9, 0.0);
    e.rotation_rotation = std::vector<double>(9, 0.0);
    e.mass_displacement = {0.5, 0, 0};
    e.mass_total_pressure = {1.0 / 12};
    e.bound_stress = {-1, 0, 0, 0, -3, 0, 0, 0, -3};
    e.bound_rotation_displacement = {0, 0, 0, 0, 0, 0.5, 0, -0.5, 0};
    e.bound_mass_displacement = {1.0 / 6, 0, 0};
    expect_face(*grid, d, f, e);
}

// A face that is Neumann in every component, on the 2 x 1 cell of the tests above (face x+:
// area 1, N = (1, 0), s = +1, delta = 1, mu = 3, w = 6): t = 0, Xi = (1, 1), Xi~ = (0, 0),
// d = 1/w = 1/6, b = 1; A = 6, the closest component x is Neumann, so P = 1.
// R_hat = (0, -1), R_bar = (0, 1).
//   stress 0; stress_rotation 0; stress_total_pressure 0; rotation_displacement
//   -R_bar_b Xi_b = (0, -1); rotation_rotation -s sum_a R_bar_a R_hat_a / (A |k|) = 1/6;
//   solid_mass_displacement N_b Xi_b = (1, 0); solid_mass_total_pressure -s P |k| / A = -1/6;
//   bound_stress s b = (1, 1); bound_rotation_displacement -R_bar_b d_b = (0, -1/6);
//   bound_mass_displacement N_b d_b = (1/6, 0).
// The matrices that a Dirichlet condition needs are not stored; the others are.
TEST(Tpsa, HandComputedNeumannFace2d)
{
    auto grid = single_cell({1, 1}, {2.0, 1.0});
    const int f = face_on_side(*grid, 0, true);
    const auto d = tpsa(*grid, std::vector<double>{3.0}, conditions_on_face(*grid, f, {N, N}), {});
    FaceBlocks e;
    e.stress = {0, 0, 0, 0};
    e.stress_rotation = {0, 0};
    e.stress_total_pressure = {0, 0};
    e.rotation_displacement = {0, -1};
    e.rotation_rotation = {1.0 / 6};
    e.mass_displacement = {1, 0};
    e.mass_total_pressure = {-1.0 / 6};
    e.bound_stress = {1, 0, 0, 1};
    e.bound_rotation_displacement = {0, -1.0 / 6};
    e.bound_mass_displacement = {1.0 / 6, 0};
    expect_face(*grid, d, f, e);
    EXPECT_EQ(d.stress->row_ptr()[2 * (f + 1)] - d.stress->row_ptr()[2 * f], 0);
}

// The same in 3d (cell 2 x 1 x 1/2, face x+: |k| = 1/2, N = (1/2, 0, 0), s = +1, delta = 1,
// w = 6, A = 6, P = 1): Xi = (1, 1, 1), Xi~ = 0, d = 1 / (w |k|) = 1/3, b = 1; R R = diag(0, -1/4,
// -1/4).
//   stress, stress_rotation, stress_total_pressure 0; rotation_displacement -R_ab Xi_b: (1, 2)
//   = 1/2, (2, 1) = -1/2; rotation_rotation -s (R R)_ab / (A |k|) = diag(0, 1/12, 1/12);
//   solid_mass_displacement N_b Xi_b = (1/2, 0, 0); solid_mass_total_pressure = -1/12;
//   bound_stress (1, 1, 1); bound_rotation_displacement -R_ab d_b: (1, 2) = 1/6,
//   (2, 1) = -1/6; bound_mass_displacement N_b d_b = (1/6, 0, 0).
TEST(Tpsa, HandComputedNeumannFace3d)
{
    auto grid = single_cell({1, 1, 1}, {2.0, 1.0, 0.5});
    const int f = face_on_side(*grid, 0, true);
    const auto d =
        tpsa(*grid, std::vector<double>{3.0}, conditions_on_face(*grid, f, {N, N, N}), {});
    FaceBlocks e;
    e.stress = std::vector<double>(9, 0.0);
    e.stress_rotation = std::vector<double>(9, 0.0);
    e.stress_total_pressure = {0, 0, 0};
    e.rotation_displacement = {0, 0, 0, 0, 0, 0.5, 0, -0.5, 0};
    e.rotation_rotation = {0, 0, 0, 0, 1.0 / 12, 0, 0, 0, 1.0 / 12};
    e.mass_displacement = {0.5, 0, 0};
    e.mass_total_pressure = {-1.0 / 12};
    e.bound_stress = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    e.bound_rotation_displacement = {0, 0, 0, 0, 0, 1.0 / 6, 0, -1.0 / 6, 0};
    e.bound_mass_displacement = {1.0 / 6, 0, 0};
    expect_face(*grid, d, f, e);
    EXPECT_EQ(d.stress->row_ptr()[3 * (f + 1)] - d.stress->row_ptr()[3 * f], 0);
}

// Oblique face of a triangle (0, 0), (4, 0), (0, 3), mu = 1: the hypotenuse has N = (3, 4),
// |k| = 5, s = +1 and, from the centroid (4/3, 1) to its centre (2, 3/2), delta =
// (3 * 2/3 + 4 * 1/2) / 5 = 4/5, so w = 5/2 = A. R_hat = (N_y, -N_x) = (4, -3), R_bar = (-4, 3).
// The closest component to N is y. With types (D, N) it is Neumann, so P = 1; with (N, D) it
// is Dirichlet, so P = 0 although x is Neumann.
// Types (D, N): t = (2 |k| mu / delta, 0) = (25/2, 0), Xi = (0, 1), Xi~ = (1, 0), d = (1, 1/(w
// |k|)) = (1, 2/25), b = (25/2, 1):
//   stress (-25/2, 0); stress_rotation -[a != N] R_hat_a Xi~_a = (-4, 0);
//   stress_total_pressure (3, 0); rotation_displacement -R_bar_b Xi_b = (0, -3);
//   rotation_rotation -s [a != D] R_bar_a R_hat_a / (A |k|) = 9 / (25/2) = 18/25;
//   solid_mass_displacement N_b Xi_b = (0, 4); solid_mass_total_pressure -s P |k| / A = -2;
//   bound_stress (25/2, 1); bound_rotation_displacement -R_bar_b d_b = (4, -6/25);
//   bound_mass_displacement N_b d_b = (3, 8/25).
TEST(Tpsa, HandComputedObliqueFace2dClosestComponent)
{
    auto grid =
        test_grids::build_grid(2, {{0, 0}, {4, 0}, {0, 3}}, {{0, 1}, {1, 2}, {0, 2}}, {{0, 1, 2}});
    int f = -1;
    for (int g = 0; g < grid->num_faces(); ++g)
        if (grid->face_normal(g)[0] != 0 && grid->face_normal(g)[1] != 0) f = g;
    ASSERT_GE(f, 0);
    ASSERT_EQ(grid->sign_of_face_cell(f, 0), 1);
    ASSERT_NEAR(grid->face_normal(f)[0], 3.0, 1e-14);
    ASSERT_NEAR(grid->face_normal(f)[1], 4.0, 1e-14);
    const auto d = tpsa(*grid, std::vector<double>{1.0}, conditions_on_face(*grid, f, {D, N}), {});
    FaceBlocks e;
    e.stress = {-12.5, 0, 0, 0};
    e.stress_rotation = {-4, 0};
    e.stress_total_pressure = {3, 0};
    e.rotation_displacement = {0, -3};
    e.rotation_rotation = {18.0 / 25};
    e.mass_displacement = {0, 4};
    e.mass_total_pressure = {-2};
    e.bound_stress = {12.5, 0, 0, 1};
    e.bound_rotation_displacement = {4, -6.0 / 25};
    e.bound_mass_displacement = {3, 8.0 / 25};
    expect_face(*grid, d, f, e);

    // Types (N, D): the closest component is Dirichlet, so no solid mass stabilisation.
    const auto swapped =
        tpsa(*grid, std::vector<double>{1.0}, conditions_on_face(*grid, f, {N, D}), {});
    const auto mass = to_dense(*swapped.solid_mass_total_pressure);
    EXPECT_EQ(mass(f, 0), 0.0);
}

// Oblique face, 2d: N = (0.6, -0.8) * 2 (|k| = 2), s = +1, with types (D, N) and
// coefficients t = (6, 0), Xi~ = (1, 0), Xi = (0, 1), A = 4: R_hat = (N_y, -N_x) =
// (-1.6, -1.2), R_bar = (1.6, 1.2). Entries of boundary_rotation_entries (3.1):
//   stress_rotation_a = -[a != N] R_hat_a Xi~_a = (1.6, 0);
//   rotation_rotation = -s sum_a [a != D] R_bar_a R_hat_a / (A |k|) = -(1.2 * -1.2) / 8 = 0.18.
TEST(TpsaDetail, BoundaryRotationEntriesOblique2d)
{
    using namespace tpsa_detail;
    const std::vector<double> normal{1.2, -1.6};
    const auto blocks = rotation_blocks(2, normal);
    const std::vector<BC> types{D, N};
    const std::vector<BoundaryCoefficients> coef{boundary_coefficients(2, 1.5, 0.5, D, 0),
                                                 boundary_coefficients(2, 1.5, 0.5, N, 0)};
    const auto e = boundary_rotation_entries(2, blocks, types, coef, 1.0, 2.0, 4.0);
    EXPECT_NEAR(e.stress_rotation[0], 1.6, 1e-15);
    EXPECT_EQ(e.stress_rotation[1], 0.0);
    EXPECT_NEAR(e.rotation_rotation[0], 0.18, 1e-15);
    const auto negative = boundary_rotation_entries(2, blocks, types, coef, -1.0, 2.0, 4.0);
    EXPECT_NEAR(negative.rotation_rotation[0], -0.18, 1e-15);
}

// 3d: N = (0, 0.6, 0.8), types (D, N, D) with Xi~ = (1, 0, 1), Xi = (0, 1, 0), s = +1, |k| = 1,
// A = 2. R = [[0, -0.8, 0.6], [0.8, 0, 0], [-0.6, 0, 0]],
// R R = [[-1, 0, 0], [0, -0.64, 0.48], [0, 0.48, -0.36]].
//   stress_rotation -[a != N] R_ab Xi~_b: row 0: (0, 0, -0.6); row 1 filtered; row 2: (0.6, 0, 0)
//   (the column filter removes R_01 and R_21; a per-row weight Xi~_a would differ);
//   rotation_rotation -s [a != D] (R R)_ab / (A |k|): only row 1: (0, 0.32, -0.24).
TEST(TpsaDetail, BoundaryRotationEntriesOblique3d)
{
    using namespace tpsa_detail;
    const std::vector<double> normal{0, 0.6, 0.8};
    const auto blocks = rotation_blocks(3, normal);
    const std::vector<BC> types{D, N, D};
    std::vector<BoundaryCoefficients> coef;
    for (BC type : types) coef.push_back(boundary_coefficients(1, 1.5, 0.5, type, 0));
    const auto e = boundary_rotation_entries(3, blocks, types, coef, 1.0, 1.0, 2.0);
    const double stress_rotation[9] = {0, 0, -0.6, 0, 0, 0, 0.6, 0, 0};
    const double rotation_rotation[9] = {0, 0, 0, 0, 0.32, -0.24, 0, 0, 0};
    for (int k = 0; k < 9; ++k)
    {
        EXPECT_NEAR(e.stress_rotation[k], stress_rotation[k], 1e-15) << k;
        EXPECT_NEAR(e.rotation_rotation[k], rotation_rotation[k], 1e-15) << k;
    }
}

// Pattern rules: a block is stored by a boundary face if one of its entries can be non-zero
// for the types of the face; mixed and Robin faces store everything, with explicit zeros.
TEST(Tpsa, PatternFollowsConditionTypes)
{
    auto grid = cartesian(2, {2, 1});
    // The boundary faces of cell 0 in a 2 x 1 grid: x- (0), y- and y+.
    std::vector<int> boundary;
    for (int f = 0; f < grid->num_faces(); ++f)
        if (grid->cells_of_face(f).size() == 1) boundary.push_back(f);
    ASSERT_EQ(boundary.size(), 6u);
    const int dir = boundary[0], neu = boundary[1], mixed = boundary[2], rob = boundary[3];
    std::vector<BC> bc(2 * grid->num_faces(), D);
    bc[2 * neu] = bc[2 * neu + 1] = N;
    bc[2 * mixed] = D;
    bc[2 * mixed + 1] = N;
    bc[2 * rob] = bc[2 * rob + 1] = R;
    std::vector<double> alpha(bc.size(), 2.0);
    const auto d = tpsa(*grid, std::vector<double>{1.0, 2.0}, bc, alpha);

    auto count = [&](const std::shared_ptr<CompressedDataStorage<double>>& m, int rows, int f)
    { return m->row_ptr()[rows * (f + 1)] - m->row_ptr()[rows * f]; };
    // Columns per face: one cell, so entries are one block of the face.
    EXPECT_EQ(count(d.stress, 2, dir), 2);
    EXPECT_EQ(count(d.stress_rotation, 2, dir), 2);
    EXPECT_EQ(count(d.rotation_displacement, 1, dir), 0);
    EXPECT_EQ(count(d.solid_mass_displacement, 1, dir), 0);
    EXPECT_EQ(count(d.rotation_rotation, 1, dir), 0);
    EXPECT_EQ(count(d.solid_mass_total_pressure, 1, dir), 1);

    EXPECT_EQ(count(d.stress, 2, neu), 0);
    EXPECT_EQ(count(d.stress_rotation, 2, neu), 0);
    EXPECT_EQ(count(d.stress_total_pressure, 2, neu), 0);
    EXPECT_EQ(count(d.rotation_displacement, 1, neu), 2);
    EXPECT_EQ(count(d.solid_mass_displacement, 1, neu), 2);
    EXPECT_EQ(count(d.rotation_rotation, 1, neu), 1);

    for (int f : {mixed, rob})
    {
        EXPECT_EQ(count(d.stress, 2, f), 2);
        EXPECT_EQ(count(d.stress_rotation, 2, f), 2);
        EXPECT_EQ(count(d.stress_total_pressure, 2, f), 2);
        EXPECT_EQ(count(d.rotation_displacement, 1, f), 2);
        EXPECT_EQ(count(d.solid_mass_displacement, 1, f), 2);
        EXPECT_EQ(count(d.rotation_rotation, 1, f), 1);
    }
    // Internal faces keep their pattern: no rotation-rotation entries.
    for (int f = 0; f < grid->num_faces(); ++f)
        if (grid->cells_of_face(f).size() == 2) EXPECT_EQ(count(d.rotation_rotation, 1, f), 0);
    // Boundary matrices: one block per boundary face, none on internal faces.
    for (int f = 0; f < grid->num_faces(); ++f)
    {
        const bool boundary_face = grid->cells_of_face(f).size() == 1;
        EXPECT_EQ(count(d.bound_stress, 2, f), boundary_face ? 2 : 0);
        EXPECT_EQ(count(d.bound_rotation_displacement, 1, f), boundary_face ? 2 : 0);
        EXPECT_EQ(count(d.bound_mass_displacement, 1, f), boundary_face ? 2 : 0);
    }

    // The pattern does not depend on shear modulus or Robin weights, only on the types.
    std::vector<double> other_alpha(bc.size(), 0.5);
    const auto e = tpsa(*grid, std::vector<double>{4.0, 0.1}, bc, other_alpha);
    EXPECT_EQ(d.stress_rotation->col_idx(), e.stress_rotation->col_idx());
    EXPECT_EQ(d.rotation_rotation->row_ptr(), e.rotation_rotation->row_ptr());
    EXPECT_EQ(d.bound_stress->col_idx(), e.bound_stress->col_idx());
    std::vector<BC> other = bc;
    other[2 * neu] = D;
    const auto g = tpsa(*grid, std::vector<double>{1.0, 2.0}, other, alpha);
    EXPECT_NE(d.stress->row_ptr(), g.stress->row_ptr());
}

TEST(Tpsa, AllDirichletOverloadsAgreeBitwise)
{
    for (int nd : {2, 3})
    {
        auto grid = nd == 2 ? cartesian(2, {3, 2}) : cartesian(3, {2, 2, 2});
        std::vector<double> mu(grid->num_cells());
        for (size_t c = 0; c < mu.size(); ++c) mu[c] = 1.0 + 0.37 * c;
        const std::vector<BC> bc(size_t(nd) * grid->num_faces(), D);
        const auto a = tpsa(*grid, mu);
        const auto b = tpsa(*grid, mu, bc, {});
        auto ba = blocks(a), bb = blocks(b);
        for (size_t k = 0; k < ba.size(); ++k)
        {
            EXPECT_EQ(ba[k].second->row_ptr(), bb[k].second->row_ptr()) << ba[k].first;
            EXPECT_EQ(ba[k].second->col_idx(), bb[k].second->col_idx()) << ba[k].first;
            EXPECT_EQ(ba[k].second->data(), bb[k].second->data()) << ba[k].first;
        }
        // Dirichlet data: bound_stress equals the transmissibility, minus the sign.
        const auto stress = to_dense(*a.stress), bound = to_dense(*a.bound_stress);
        for (int f = 0; f < grid->num_faces(); ++f)
            if (grid->cells_of_face(f).size() == 1)
            {
                const int c = grid->cells_of_face(f)[0];
                for (int k = 0; k < nd; ++k)
                    EXPECT_EQ(bound(nd * f + k, nd * f + k), -stress(nd * f + k, nd * c + k));
            }
    }
}

TEST(Tpsa, ShapesOfBoundaryMatrices)
{
    for (int nd : {2, 3})
    {
        auto grid = nd == 2 ? cartesian(2, {3, 2}) : cartesian(3, {2, 2, 2});
        const int nr = nd == 3 ? 3 : 1, F = grid->num_faces();
        const auto d = tpsa(*grid, std::vector<double>(grid->num_cells(), 1.0));
        const std::vector<std::pair<int, int>> shapes{
            {nd * F, nd * F}, {nr * F, nd * F}, {F, nd * F}};
        int i = 0;
        for (const auto& [name, m] : bound_blocks(d))
        {
            SCOPED_TRACE(name);
            EXPECT_EQ(m->num_rows(), shapes[i].first);
            EXPECT_EQ(m->num_cols(), shapes[i].second);
            const auto& ptr = m->row_ptr();
            const auto& col = m->col_idx();
            ASSERT_EQ(static_cast<int>(ptr.size()), m->num_rows() + 1);
            EXPECT_EQ(ptr.back(), static_cast<int>(col.size()));
            for (int r = 0; r < m->num_rows(); ++r)
                for (int k = ptr[r] + 1; k < ptr[r + 1]; ++k) EXPECT_LT(col[k - 1], col[k]);
            ++i;
        }
    }
}

TEST(Tpsa, RejectsInvalidBoundaryInput)
{
    auto grid = cartesian(2, {2, 1});
    const std::vector<double> mu{1.0, 1.0};
    const size_t n = 2 * grid->num_faces();
    int boundary = -1, internal = -1;
    for (int f = 0; f < grid->num_faces(); ++f)
        (grid->cells_of_face(f).size() == 1 ? boundary : internal) = f;
    const std::vector<BC> dirichlet(n, D);
    EXPECT_THROW(tpsa(*grid, mu, std::vector<BC>(n - 1, D), {}), std::invalid_argument);
    EXPECT_THROW(tpsa(*grid, mu, std::vector<BC>(n + 2, D), {}), std::invalid_argument);
    EXPECT_THROW(tpsa(*grid, mu, dirichlet, std::vector<double>(n - 1, 1.0)),
                 std::invalid_argument);

    // Robin without weights, with a negative, infinite or NaN weight.
    auto robin = dirichlet;
    robin[2 * boundary] = robin[2 * boundary + 1] = R;
    EXPECT_THROW(tpsa(*grid, mu, robin, {}), std::invalid_argument);
    for (double bad : {-1.0, std::nan(""), HUGE_VAL})
    {
        std::vector<double> alpha(n, 1.0);
        alpha[2 * boundary + 1] = bad;
        EXPECT_THROW(tpsa(*grid, mu, robin, alpha), std::invalid_argument) << bad;
    }
    // Robin with Dirichlet or Neumann on the same face.
    for (BC other : {D, N})
    {
        auto mixed = robin;
        mixed[2 * boundary + 1] = other;
        EXPECT_THROW(tpsa(*grid, mu, mixed, std::vector<double>(n, 1.0)), std::invalid_argument);
    }
    // Robin conditions with weight 0 and entries on internal faces are fine.
    EXPECT_NO_THROW(tpsa(*grid, mu, robin, std::vector<double>(n, 0.0)));
    auto on_internal = dirichlet;
    on_internal[2 * internal] = R;
    EXPECT_NO_THROW(tpsa(*grid, mu, on_internal, {}));
}
