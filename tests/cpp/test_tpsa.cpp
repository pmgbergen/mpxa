// Tests of the two-point stress approximation: hand-computed values on two-cell grids,
// shapes and CSR invariants, and comparison with PorePy's `Tpsa` (reference files).
#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "../../include/discr.h"
#include "../../include/tpsa_detail.h"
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
    normals[0] = {1.2, 1.6};  // length 2, direction (0.6, 0.8)
    centers[0] = {1.0, 1.0};
    cell_centers[0] = {0.0, 0.0};
    grid->set_face_normals(normals);
    grid->set_face_centers(centers);
    grid->set_cell_centers(cell_centers);
    // |N . (x_f - x_c)| / |N| = (0.6 + 0.8) = 1.4.
    EXPECT_NEAR(tpsa_detail::cell_face_distance(*grid, 0, 0), 1.4, 1e-15);
}
