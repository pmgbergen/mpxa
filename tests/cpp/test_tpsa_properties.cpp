// Properties of the two-point stress approximation that need no reference solution: the
// two-point stencil, the symmetries of Lemma 5.9, translation invariance, exactness for
// linear displacements (including rigid rotations) on face-orthogonal grids and across a
// material jump. The face matrices are assembled into the cell system (3.9) with the
// divergence of the grid. All tests run on every grid of the PorePy reference data and on
// grids built in C++.
#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <random>

#include "../../include/discr.h"
#include "../../include/tpsa_detail.h"
#include "hand_built_grids.h"
#include "tpsa_reference.h"

namespace
{
using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;

Mat dense(const CompressedDataStorage<double>& m)
{
    const auto d = tpsa_reference::to_dense(m);
    Mat out(d.rows, d.cols);
    for (int i = 0; i < d.rows; ++i)
        for (int j = 0; j < d.cols; ++j) out(i, j) = d(i, j);
    return out;
}

int num_rotation_components(int nd)
{
    return nd == 3 ? 3 : 1;
}

// A grid with the shear modulus of a test case.
struct Source
{
    std::string name;
    std::unique_ptr<Grid> grid;
    std::vector<double> mu;
};

// Divergence of face quantities with `m` components per face, giving cell quantities with
// `m` components per cell: sum over the faces of a cell of the face value times the sign
// of the face in the cell. A face quantity is a flux through the face (it contains the face
// area), so no division by the cell volume is involved.
Mat divergence(const Grid& grid, int m)
{
    Mat div = Mat::Zero(m * grid.num_cells(), m * grid.num_faces());
    for (int f = 0; f < grid.num_faces(); ++f)
    {
        for (int c : grid.cells_of_face(f))
            for (int k = 0; k < m; ++k) div(m * c + k, m * f + k) = grid.sign_of_face_cell(f, c);
    }
    return div;
}

// The face matrices of a discretization as dense matrices, with the operators needed to
// assemble the cell system (3.9):
//   div sigma - (nothing)            = f^u,  sigma = stress u + stress_rotation r
//                                              + stress_total_pressure p,
//   div tau   - |w| mu^-1 r          = f^r,  tau   = rotation_displacement u
//                                              + rotation_rotation r,
//   div ups   - |w| lambda^-1 p      = f^p,  ups   = solid_mass_displacement u
//                                              + solid_mass_total_pressure p.
struct CellSystem
{
    const Grid& grid;
    const std::vector<double>& mu;
    int nd, nr;
    Mat stress, stress_rotation, stress_total_pressure, rotation_displacement, rotation_rotation,
        solid_mass_displacement, solid_mass_total_pressure;
    Mat div_u, div_r, div_p;

    CellSystem(const Grid& g, const std::vector<double>& shear_modulus)
        : grid(g), mu(shear_modulus), nd(g.dim()), nr(num_rotation_components(g.dim()))
    {
        const auto d = tpsa(g, mu);
        stress = dense(*d.stress);
        stress_rotation = dense(*d.stress_rotation);
        stress_total_pressure = dense(*d.stress_total_pressure);
        rotation_displacement = dense(*d.rotation_displacement);
        rotation_rotation = dense(*d.rotation_rotation);
        solid_mass_displacement = dense(*d.solid_mass_displacement);
        solid_mass_total_pressure = dense(*d.solid_mass_total_pressure);
        div_u = divergence(g, nd);
        div_r = divergence(g, nr);
        div_p = divergence(g, 1);
    }

    Vec sigma(const Vec& u, const Vec& r, const Vec& p) const
    {
        return stress * u + stress_rotation * r + stress_total_pressure * p;
    }
    Vec tau(const Vec& u, const Vec& r) const
    {
        return rotation_displacement * u + rotation_rotation * r;
    }
    Vec upsilon(const Vec& u, const Vec& p) const
    {
        return solid_mass_displacement * u + solid_mass_total_pressure * p;
    }

    // Left-hand sides of the three cell equations (3.9) for the given cell values.
    std::array<Vec, 3> residuals(const Vec& u, const Vec& r, const Vec& p, double lambda) const
    {
        Vec rot = div_r * tau(u, r), mass = div_p * upsilon(u, p);
        for (int c = 0; c < grid.num_cells(); ++c)
        {
            for (int k = 0; k < nr; ++k)
                rot(nr * c + k) -= grid.cell_volume(c) / mu[c] * r(nr * c + k);
            mass(c) -= grid.cell_volume(c) / lambda * p(c);
        }
        return {div_u * sigma(u, r, p), rot, mass};
    }
};

double max_abs(const Mat& m)
{
    return m.size() == 0 ? 0.0 : m.cwiseAbs().maxCoeff();
}

// Largest entry of a - b relative to `scale`; by default the largest entry of a and b.
double relative_difference(const Mat& a, const Mat& b, double scale = 0.0)
{
    if (scale == 0.0) scale = std::max({max_abs(a), max_abs(b), 1e-300});
    return max_abs(a - b) / scale;
}

// The same grid with the cells of every face listed in decreasing order in `cell_faces`
// (the signs stay with their cells), and the same geometry.
std::unique_ptr<Grid> with_reversed_cell_order(const Grid& grid)
{
    const auto& cf = grid.cell_faces();
    std::vector<int> idx(cf.col_idx()), val(cf.data());
    for (int f = 0; f < cf.num_rows(); ++f)
    {
        std::reverse(idx.begin() + cf.row_ptr()[f], idx.begin() + cf.row_ptr()[f + 1]);
        std::reverse(val.begin() + cf.row_ptr()[f], val.begin() + cf.row_ptr()[f + 1]);
    }
    const auto& fn = grid.face_nodes();
    auto cell_faces = std::make_shared<CompressedDataStorage<int>>(cf.num_rows(), cf.num_cols(),
                                                                   cf.row_ptr(), idx, val, true);
    auto face_nodes = std::make_shared<CompressedDataStorage<int>>(
        fn.num_rows(), fn.num_cols(), fn.row_ptr(), fn.col_idx(), fn.data(), true);
    auto out = std::make_unique<Grid>(grid.dim(), grid.nodes(), cell_faces, face_nodes);
    out->set_cell_volumes(grid.cell_volumes());
    out->set_face_areas(grid.face_areas());
    out->set_face_normals(grid.face_normals());
    out->set_face_centers(grid.face_centers());
    out->set_cell_centers(grid.cell_centers());
    return out;
}

std::vector<double> random_mu(int n, unsigned seed, bool contrast)
{
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<double> mu(n);
    for (auto& m : mu) m = contrast ? (u(gen) < 0.5 ? 1.0 : 1e6) : 3.0;
    return mu;
}

// Every grid of the reference data (PorePy geometry, 21 cases) and the grids built in C++
// (geometry from compute_geometry; the perturbed hexahedra have non-planar faces), each
// with a constant and a contrasting shear modulus.
std::vector<Source> all_sources()
{
    std::vector<Source> sources;
    for (const auto& name : tpsa_reference::case_names())
    {
        auto c = tpsa_reference::read_case(name);
        sources.push_back({"reference " + name, std::move(c.grid), std::move(c.mu)});
    }
    for (bool contrast : {false, true})
    {
        const std::string tag = contrast ? " (contrast)" : " (constant)";
        auto add = [&](const std::string& name, std::unique_ptr<Grid> g)
        {
            auto mu = random_mu(g->num_cells(), 5, contrast);
            sources.push_back({name + tag, std::move(g), std::move(mu)});
        };
        add("two prisms", test_grids::build_two_prisms());
        add("stretched 5x4", test_grids::stretched_cartesian({5, 4}));
        add("stretched 4x3x4", test_grids::stretched_cartesian({4, 3, 4}));
        add("perturbed hexahedra 3x3x3", test_grids::perturbed_hexahedra(3));
    }
    return sources;
}

// Cross product of 3-vectors; in 2d the vectors are embedded with zero third component.
std::array<double, 3> cross(const std::array<double, 3>& a, const std::array<double, 3>& b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

std::array<double, 3> embed(const std::vector<double>& v)
{
    return {v[0], v[1], v.size() > 2 ? v[2] : 0.0};
}
}  // namespace

// ---------------------------------------------------------------------------
// The perturbed hexahedral grid is a valid grid with non-planar faces
// ---------------------------------------------------------------------------
// Positive volumes that sum to the volume of the unit cube, positive cell-face distances,
// closed cells (sum of the outward normals is zero), and at least one face whose nodes lie
// away from the plane through the face centre with the face normal, so that the tests that
// use the grid do probe non-planar faces.
TEST(TpsaProperties, PerturbedHexahedralGridIsValidAndNonPlanar)
{
    const int n = 3;
    const double h = 1.0 / n;
    auto grid = test_grids::perturbed_hexahedra(n);
    ASSERT_EQ(grid->num_cells(), 27);

    double volume = 0;
    for (int c = 0; c < grid->num_cells(); ++c)
    {
        EXPECT_GT(grid->cell_volume(c), 0) << "cell " << c;
        volume += grid->cell_volume(c);
    }
    EXPECT_NEAR(volume, 1.0, 1e-14);

    double largest_area = 0;
    for (double a : grid->face_areas()) largest_area = std::max(largest_area, a);
    for (int c = 0; c < grid->num_cells(); ++c)
    {
        std::array<double, 3> sum{0, 0, 0};
        for (int f : grid->faces_of_cell(c))
        {
            EXPECT_GT(tpsa_detail::cell_face_distance(*grid, f, c), 0)
                << "face " << f << " cell " << c;
            for (int d = 0; d < 3; ++d)
                sum[d] += grid->sign_of_face_cell(f, c) * grid->face_normal(f)[d];
        }
        for (int d = 0; d < 3; ++d)
            EXPECT_LT(std::abs(sum[d]), 1e-14 * largest_area) << "cell " << c;
    }

    double deviation = 0;
    for (int f = 0; f < grid->num_faces(); ++f)
    {
        const auto& N = grid->face_normal(f);
        const auto& xf = grid->face_center(f);
        for (int node : grid->nodes_of_face(f))
        {
            double dist = 0;
            for (int d = 0; d < 3; ++d) dist += N[d] * (grid->nodes()[node][d] - xf[d]);
            deviation = std::max(deviation, std::abs(dist) / grid->face_area(f));
        }
    }
    std::cout << "largest out-of-plane deviation of a face node: " << deviation / h << " h\n";
    EXPECT_GT(deviation, 1e-2 * h);
}

// ---------------------------------------------------------------------------
// Two-point stencil, Definition 3.1
// ---------------------------------------------------------------------------
TEST(TpsaProperties, FaceRowsOnlyCoupleTheCellsOfTheFace)
{
    for (const auto& s : all_sources())
    {
        SCOPED_TRACE(s.name);
        const int nd = s.grid->dim(), nr = num_rotation_components(nd);
        const auto d = tpsa(*s.grid, s.mu);
        // {matrix, components per face, components per cell}
        const std::vector<std::tuple<const CompressedDataStorage<double>*, int, int>> mats{
            {d.stress.get(), nd, nd},
            {d.stress_rotation.get(), nd, nr},
            {d.stress_total_pressure.get(), nd, 1},
            {d.rotation_displacement.get(), nr, nd},
            {d.rotation_rotation.get(), nr, nr},
            {d.solid_mass_displacement.get(), 1, nd},
            {d.solid_mass_total_pressure.get(), 1, 1}};
        for (const auto& [m, row_comp, col_comp] : mats)
            for (int row = 0; row < m->num_rows(); ++row)
            {
                const auto cells = s.grid->cells_of_face(row / row_comp);
                for (int k = m->row_ptr()[row]; k < m->row_ptr()[row + 1]; ++k)
                    EXPECT_NE(std::find(cells.begin(), cells.end(), m->col_idx()[k] / col_comp),
                              cells.end())
                        << "row " << row << " has an entry in column " << m->col_idx()[k];
            }
    }
}

// ---------------------------------------------------------------------------
// The matrix of the elastic system is symmetric (Lemma 5.9)
// ---------------------------------------------------------------------------
TEST(TpsaProperties, CouplingsOfInternalFacesAreAdjoint)
{
    for (const auto& s : all_sources())
    {
        SCOPED_TRACE(s.name);
        const CellSystem sys(*s.grid, s.mu);
        const Mat& div_u = sys.div_u;
        const Mat& div_r = sys.div_r;
        const Mat& div_p = sys.div_p;
        // (5.43): the solid pressure in the momentum balance and the displacement in the
        // mass balance are coupled by transposed operators, with opposite signs. The
        // diagonal blocks cancel because sum_k s_k N_k = 0 over the faces of a cell, with
        // Xi~ = 1 and Xi = 0 on Dirichlet faces.
        // The tolerance is relative to the face matrices, since a block can vanish up to
        // round-off (a single cell).
        const double scale =
            std::max(max_abs(sys.stress_total_pressure), max_abs(sys.solid_mass_displacement));
        EXPECT_LE(relative_difference(div_u * sys.stress_total_pressure,
                                      -(div_p * sys.solid_mass_displacement).transpose(), scale),
                  1e-12);
        // (5.44): the same for rotation in the momentum balance and displacement in the
        // balance of angular momentum.
        const double scale_r =
            std::max(max_abs(sys.stress_rotation), max_abs(sys.rotation_displacement));
        EXPECT_LE(relative_difference(div_u * sys.stress_rotation,
                                      (div_r * sys.rotation_displacement).transpose(), scale_r),
                  1e-12);
    }
}

TEST(TpsaProperties, StressOperatorIsSymmetricNegativeDefinite)
{
    for (const auto& s : all_sources())
    {
        SCOPED_TRACE(s.name);
        const CellSystem sys(*s.grid, s.mu);
        const Mat a = sys.div_u * sys.stress;
        EXPECT_LE(relative_difference(a, a.transpose()), 1e-12);
        const Eigen::SelfAdjointEigenSolver<Mat> eig(0.5 * (a + a.transpose()));
        EXPECT_LT(eig.eigenvalues().maxCoeff(), -1e-12 * max_abs(a));
    }
}

TEST(TpsaProperties, SolidMassOperatorIsSymmetricNegativeSemidefinite)
{
    for (const auto& s : all_sources())
    {
        SCOPED_TRACE(s.name);
        const CellSystem sys(*s.grid, s.mu);
        const Mat a = sys.div_p * sys.solid_mass_total_pressure;
        EXPECT_LE(relative_difference(a, a.transpose()), 1e-12);
        const Eigen::SelfAdjointEigenSolver<Mat> eig(0.5 * (a + a.transpose()));
        EXPECT_LE(eig.eigenvalues().maxCoeff(), 1e-12 * max_abs(a));
    }
}

// ---------------------------------------------------------------------------
// Rigid translation
// ---------------------------------------------------------------------------
// A constant displacement with zero rotation and pressure leaves all three cell equations
// of a cell without boundary faces with zero residual: the face values of the stress and of
// the mass flux cancel between neighbours, and the face rotation sums to
// (sum_k s_k N_k) x u = 0 over the closed surface of the cell.
TEST(TpsaProperties, ConstantDisplacementHasZeroResidualInInteriorCells)
{
    int interior_cells_2d = 0, interior_cells_3d = 0;
    for (const auto& s : all_sources())
    {
        SCOPED_TRACE(s.name);
        const CellSystem sys(*s.grid, s.mu);
        const int nc = s.grid->num_cells();
        Vec u(sys.nd * nc), r = Vec::Zero(sys.nr * nc), p = Vec::Zero(nc);
        const double translation[3] = {0.7, -1.3, 2.1};
        for (int c = 0; c < nc; ++c)
            for (int k = 0; k < sys.nd; ++k) u(sys.nd * c + k) = translation[k];
        const auto res = sys.residuals(u, r, p, 1.0);
        const double scale =
            2.1 * std::max({max_abs(sys.stress), max_abs(sys.rotation_displacement),
                            max_abs(sys.solid_mass_displacement)});
        for (int c = 0; c < nc; ++c)
        {
            bool interior = true;
            for (int f : s.grid->faces_of_cell(c))
                if (s.grid->cells_of_face(f).size() < 2) interior = false;
            if (!interior) continue;
            (sys.nd == 2 ? interior_cells_2d : interior_cells_3d)++;
            for (int k = 0; k < sys.nd; ++k)
                EXPECT_NEAR(res[0](sys.nd * c + k), 0.0, 1e-12 * scale);
            for (int k = 0; k < sys.nr; ++k)
                EXPECT_NEAR(res[1](sys.nr * c + k), 0.0, 1e-12 * scale);
            EXPECT_NEAR(res[2](c), 0.0, 1e-12 * scale);
        }
    }
    // The test is empty if no grid has a cell without boundary faces.
    EXPECT_GT(interior_cells_2d, 0);
    EXPECT_GT(interior_cells_3d, 0);
}

// ---------------------------------------------------------------------------
// The order of the cells of a face does not matter
// ---------------------------------------------------------------------------
TEST(TpsaProperties, ListingTheCellsOfFacesInReverseOrderGivesTheSameMatrices)
{
    for (const auto& s : all_sources())
    {
        SCOPED_TRACE(s.name);
        const auto reversed = with_reversed_cell_order(*s.grid);
        const auto a = tpsa(*s.grid, s.mu), b = tpsa(*reversed, s.mu);
        EXPECT_LE(relative_difference(dense(*a.stress), dense(*b.stress)), 1e-14);
        EXPECT_LE(relative_difference(dense(*a.stress_rotation), dense(*b.stress_rotation)), 1e-14);
        EXPECT_LE(
            relative_difference(dense(*a.stress_total_pressure), dense(*b.stress_total_pressure)),
            1e-14);
        EXPECT_LE(
            relative_difference(dense(*a.rotation_displacement), dense(*b.rotation_displacement)),
            1e-14);
        EXPECT_LE(relative_difference(dense(*a.solid_mass_displacement),
                                      dense(*b.solid_mass_displacement)),
                  1e-14);
        EXPECT_LE(relative_difference(dense(*a.solid_mass_total_pressure),
                                      dense(*b.solid_mass_total_pressure)),
                  1e-14);
    }
}

// ---------------------------------------------------------------------------
// Consistency on face-orthogonal grids (Definition 2.3), constant shear modulus
// ---------------------------------------------------------------------------
namespace
{
// A displacement u(x) = A x + b with constant rotation variable r (one component in 2d, a
// vector in 3d) and constant solid pressure p.
struct LinearField
{
    Mat A;
    std::vector<double> b;
    std::array<double, 3> r;
    double p;
};

// Compares the face values of the discretization, for cell values of the field at the cell
// centres, with the exact fluxes of (1.15), (A2.1) through the faces for which `use` is
// true:
//   sigma_k = 2 mu A N_k + (S* r) N_k + p N_k,  with (S* r) N = r x N (A1.6),
//   tau_k   = (S* u) N_k = u(x_k) x N_k,         upsilon_k = u(x_k) . N_k.
// In 2d the rotation variable and tau are the third components of the embedded vectors.
// The tolerance is relative to the largest exact value of each quantity; for the stress at
// least 2 mu |A| |k|, which is the scale of its terms when they cancel (rigid rotation).
void expect_exact_fluxes(const Grid& grid, double mu, const LinearField& field,
                         const std::function<bool(int)>& use, double tolerance)
{
    const std::vector<double> mus(grid.num_cells(), mu);
    const CellSystem sys(grid, mus);
    const int nd = sys.nd, nr = sys.nr, nc = grid.num_cells(), nf = grid.num_faces();
    auto displacement = [&](const std::vector<double>& x)
    {
        Vec u(nd);
        for (int i = 0; i < nd; ++i)
        {
            u(i) = field.b[i];
            for (int j = 0; j < nd; ++j) u(i) += field.A(i, j) * x[j];
        }
        return u;
    };
    Vec u(nd * nc), r(nr * nc), p = Vec::Constant(nc, field.p);
    for (int c = 0; c < nc; ++c)
    {
        u.segment(nd * c, nd) = displacement(grid.cell_center(c));
        for (int k = 0; k < nr; ++k) r(nr * c + k) = field.r[nd == 3 ? k : 2];
    }
    const Vec sigma = sys.sigma(u, r, p), tau = sys.tau(u, r), ups = sys.upsilon(u, p);

    struct Exact
    {
        std::vector<double> sigma, tau;
        double ups;
    };
    std::vector<std::pair<int, Exact>> exact;
    double scale_sigma = 1e-300, scale_tau = 1e-300, scale_ups = 1e-300;
    for (int f = 0; f < nf; ++f)
        if (use(f))
            scale_sigma = std::max(scale_sigma, 2 * mu * max_abs(field.A) * grid.face_area(f));
    for (int f = 0; f < nf; ++f)
    {
        if (!use(f)) continue;
        const auto N = embed(grid.face_normal(f));
        const Vec uf = displacement(grid.face_center(f));
        const auto rxN = cross(field.r, N);
        const auto uxN = cross(embed(std::vector<double>(uf.data(), uf.data() + nd)), N);
        Exact e;
        for (int i = 0; i < nd; ++i)
        {
            double an = 0;
            for (int j = 0; j < nd; ++j) an += field.A(i, j) * N[j];
            e.sigma.push_back(2 * mu * an + rxN[i] + field.p * N[i]);
            scale_sigma = std::max(scale_sigma, std::abs(e.sigma.back()));
        }
        for (int k = 0; k < nr; ++k)
        {
            e.tau.push_back(uxN[nd == 3 ? k : 2]);
            scale_tau = std::max(scale_tau, std::abs(e.tau.back()));
        }
        e.ups = uf.dot(Eigen::Map<const Vec>(N.data(), nd));
        scale_ups = std::max(scale_ups, std::abs(e.ups));
        exact.emplace_back(f, std::move(e));
    }
    ASSERT_FALSE(exact.empty());
    for (const auto& [f, e] : exact)
    {
        for (int i = 0; i < nd; ++i)
            EXPECT_NEAR(sigma(nd * f + i), e.sigma[i], tolerance * scale_sigma)
                << "sigma, face " << f << " component " << i;
        for (int k = 0; k < nr; ++k)
            EXPECT_NEAR(tau(nr * f + k), e.tau[k], tolerance * scale_tau)
                << "tau, face " << f << " component " << k;
        EXPECT_NEAR(ups(f), e.ups, tolerance * scale_ups) << "upsilon, face " << f;
    }
}

bool is_internal(const Grid& grid, int f)
{
    return grid.cells_of_face(f).size() == 2;
}

std::vector<std::unique_ptr<Grid>> face_orthogonal_grids()
{
    std::vector<std::unique_ptr<Grid>> grids;
    for (const std::vector<int>& n :
         std::vector<std::vector<int>>{{5, 4}, {3, 6}, {4, 3, 4}, {2, 3, 5}})
        grids.push_back(test_grids::stretched_cartesian(n));
    auto uniform = Grid::create_cartesian_grid(3, {3, 3, 3}, {1.0, 2.0, 0.5});
    uniform->compute_geometry();
    grids.push_back(std::move(uniform));
    return grids;
}
}  // namespace

TEST(TpsaProperties, ExactFluxesOfLinearDisplacementOnInternalFaces)
{
    const double mu = 2.5;
    for (const auto& grid : face_orthogonal_grids())
    {
        const int nd = grid->dim();
        SCOPED_TRACE("dimension " + std::to_string(nd) + ", " + std::to_string(grid->num_cells()) +
                     " cells");
        LinearField field{Mat(nd, nd), std::vector<double>(nd), {0.4, -0.9, 1.7}, 0.6};
        std::mt19937 gen(11);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        for (int i = 0; i < nd; ++i)
        {
            field.b[i] = dist(gen);
            for (int j = 0; j < nd; ++j) field.A(i, j) = dist(gen);
        }
        expect_exact_fluxes(*grid, mu, field, [&](int f) { return is_internal(*grid, f); }, 1e-12);
    }
}

// u = a x_1 c vanishes on the boundary faces at x_1 = 0, where Dirichlet conditions with
// zero data are exact; r and p are constants.
TEST(TpsaProperties, ExactFluxesOnDirichletFacesWhereDisplacementVanishes)
{
    const double mu = 2.5;
    for (const auto& grid : face_orthogonal_grids())
    {
        const int nd = grid->dim();
        SCOPED_TRACE("dimension " + std::to_string(nd));
        LinearField field{Mat::Zero(nd, nd), std::vector<double>(nd, 0.0), {0.3, 1.1, -0.5}, 0.8};
        const double c[3] = {0.7, -0.4, 1.3};
        for (int i = 0; i < nd; ++i) field.A(i, 0) = 1.9 * c[i];
        int boundary_faces = 0;
        auto use = [&](int f)
        {
            const bool at_zero = std::abs(grid->face_center(f)[0]) < 1e-12;
            if (at_zero && !is_internal(*grid, f)) ++boundary_faces;
            return is_internal(*grid, f) || at_zero;
        };
        expect_exact_fluxes(*grid, mu, field, use, 1e-12);
        EXPECT_GT(boundary_faces, 0);
    }
}

// Rigid rotation u = omega x x (2d: u = omega (-x_2, x_1)) with p = 0 and the constant
// rotation variable r = -2 mu omega, for which the exact stress sigma = 2 mu grad u + S* r
// vanishes: grad u = S* omega by (A1.6), so 2 mu S* omega + S* r = 0 (r is the rotation
// stress of (1.10)). The exact tau_k = (S* u) N_k is not zero.
TEST(TpsaProperties, RigidRotationHasZeroStressAndExactRotationFlux)
{
    const double mu = 2.5;
    for (const auto& grid : face_orthogonal_grids())
    {
        const int nd = grid->dim();
        SCOPED_TRACE("dimension " + std::to_string(nd));
        const std::array<double, 3> omega =
            nd == 3 ? std::array<double, 3>{0.6, -1.1, 0.8} : std::array<double, 3>{0, 0, 0.8};
        LinearField field{Mat::Zero(nd, nd),
                          std::vector<double>(nd, 0.0),
                          {-2 * mu * omega[0], -2 * mu * omega[1], -2 * mu * omega[2]},
                          0.0};
        // grad u = S* omega, (A1.6).
        field.A(0, 1) = -omega[2];
        field.A(1, 0) = omega[2];
        if (nd == 3)
        {
            field.A(0, 2) = omega[1];
            field.A(2, 0) = -omega[1];
            field.A(1, 2) = -omega[0];
            field.A(2, 1) = omega[0];
        }
        expect_exact_fluxes(*grid, mu, field, [&](int f) { return is_internal(*grid, f); }, 1e-12);

        // The exact stress vanishes (the premise of the test), and so does the discrete one.
        const std::vector<double> mus(grid->num_cells(), mu);
        const CellSystem sys(*grid, mus);
        const int nc = grid->num_cells(), nr = sys.nr;
        Vec u(nd * nc), r(nr * nc);
        for (int c = 0; c < nc; ++c)
        {
            const auto& x = grid->cell_center(c);
            u(nd * c) = -omega[2] * x[1] + (nd == 3 ? omega[1] * x[2] : 0.0);
            u(nd * c + 1) = omega[2] * x[0] - (nd == 3 ? omega[0] * x[2] : 0.0);
            if (nd == 3) u(nd * c + 2) = -omega[1] * x[0] + omega[0] * x[1];
            for (int k = 0; k < nr; ++k) r(nr * c + k) = -2 * mu * omega[nd == 3 ? k : 2];
        }
        const Vec sigma = sys.sigma(u, r, Vec::Zero(nc));
        double scale = 0;
        for (int f = 0; f < grid->num_faces(); ++f)
            if (is_internal(*grid, f))
                for (int i = 0; i < nd; ++i)
                {
                    scale = std::max(scale, 2 * mu * grid->face_area(f) * 0.8);
                    EXPECT_NEAR(sigma(nd * f + i), 0.0, 1e-12 * scale);
                }
    }
}

// ---------------------------------------------------------------------------
// Material jump
// ---------------------------------------------------------------------------
// Layers in x with shear moduli 1 and 1e6, and u = (u_x(x), 0, ...) piecewise linear with
// slope T / (2 mu) in each layer, so that the traction 2 mu u_x' = T is continuous. The
// exact stress through a face is T N_1 e_1; it is reproduced because the transmissibility
// (3.5) uses the harmonic mean of mu. u_x is measured from the interface, to avoid a large
// offset next to the small displacement gradient in the stiff layer.
TEST(TpsaProperties, StressAcrossMaterialJumpIsExact)
{
    const double T = 1.0;
    for (const auto& n : std::vector<std::vector<int>>{{6, 3}, {5, 2, 3}})
    {
        auto grid = test_grids::stretched_cartesian(n);
        const int nd = grid->dim(), nc = grid->num_cells();
        SCOPED_TRACE("dimension " + std::to_string(nd));
        std::vector<double> mu(nc);
        for (int c = 0; c < nc; ++c) mu[c] = grid->cell_center(c)[0] < 0.5 ? 1.0 : 1e6;

        // The interface is the x-coordinate of the faces between cells of the two layers.
        double interface = -1;
        for (int f = 0; f < grid->num_faces(); ++f)
        {
            const auto cells = grid->cells_of_face(f);
            if (cells.size() == 2 && mu[cells[0]] != mu[cells[1]])
            {
                const double x = grid->face_center(f)[0];
                if (interface >= 0) ASSERT_NEAR(x, interface, 1e-14);
                interface = x;
            }
        }
        ASSERT_GE(interface, 0);

        const CellSystem sys(*grid, mu);
        Vec u = Vec::Zero(nd * nc);
        for (int c = 0; c < nc; ++c)
            u(nd * c) = (grid->cell_center(c)[0] - interface) * T / (2 * mu[c]);
        const Vec sigma = sys.sigma(u, Vec::Zero(sys.nr * nc), Vec::Zero(nc));
        int x_faces = 0;
        for (int f = 0; f < grid->num_faces(); ++f)
        {
            if (!is_internal(*grid, f)) continue;
            const auto& N = grid->face_normal(f);
            for (int i = 0; i < nd; ++i)
                EXPECT_NEAR(sigma(nd * f + i), i == 0 ? T * N[0] : 0.0,
                            1e-10 * T * grid->face_area(f))
                    << "face " << f << " component " << i;
            if (std::abs(N[0]) > 0) ++x_faces;
        }
        EXPECT_GT(x_faces, 0);
    }
}
