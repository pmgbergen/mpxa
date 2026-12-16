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

using tpsa_detail::num_rotation_components;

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
    Mat bound_stress, bound_rotation_displacement, bound_mass_displacement;
    Mat div_u, div_r, div_p;

    // Homogeneous Dirichlet conditions, or the given conditions per face and component
    // (and Robin weights).
    CellSystem(const Grid& g, const std::vector<double>& shear_modulus,
               const std::vector<BoundaryCondition>& bc = {},
               const std::vector<double>& robin_weight = {})
        : grid(g), mu(shear_modulus), nd(g.dim()), nr(num_rotation_components(g.dim()))
    {
        const auto d = bc.empty() ? tpsa(g, mu) : tpsa(g, mu, bc, robin_weight);
        bound_stress = dense(*d.bound_stress);
        bound_rotation_displacement = dense(*d.bound_rotation_displacement);
        bound_mass_displacement = dense(*d.bound_mass_displacement);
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

    // The face fluxes for cell values u, r, p and boundary data g (nd per face, as the
    // matrices of the discretization; zero by default).
    Vec sigma(const Vec& u, const Vec& r, const Vec& p, const Vec& g = Vec()) const
    {
        Vec out = stress * u + stress_rotation * r + stress_total_pressure * p;
        if (g.size() > 0) out += bound_stress * g;
        return out;
    }
    Vec tau(const Vec& u, const Vec& r, const Vec& g = Vec()) const
    {
        Vec out = rotation_displacement * u + rotation_rotation * r;
        if (g.size() > 0) out += bound_rotation_displacement * g;
        return out;
    }
    Vec upsilon(const Vec& u, const Vec& p, const Vec& g = Vec()) const
    {
        Vec out = solid_mass_displacement * u + solid_mass_total_pressure * p;
        if (g.size() > 0) out += bound_mass_displacement * g;
        return out;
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
bool is_internal(const Grid& grid, int f)
{
    return grid.cells_of_face(f).size() == 2;
}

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
//
// With `bc` (a condition per face and component, Dirichlet or Neumann), the boundary data are
// taken from the field: u(x_k) for Dirichlet and s_k sigma_k for Neumann, the outward
// traction through the face (the sign s_k of the face in its cell, sigma_k as above).
void expect_exact_fluxes(const Grid& grid, double mu, const LinearField& field,
                         const std::function<bool(int)>& use, double tolerance,
                         const std::vector<BoundaryCondition>& bc = {})
{
    const std::vector<double> mus(grid.num_cells(), mu);
    const CellSystem sys(grid, mus, bc);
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
    // Boundary data from the field.
    Vec g;
    if (!bc.empty())
    {
        g = Vec::Zero(nd * nf);
        for (int f = 0; f < nf; ++f)
        {
            if (is_internal(grid, f)) continue;
            const double s = grid.sign_of_face_cell(f, grid.cells_of_face(f)[0]);
            const auto N = embed(grid.face_normal(f));
            const Vec uf = displacement(grid.face_center(f));
            const auto rxN = cross(field.r, N);
            for (int i = 0; i < nd; ++i)
            {
                double an = 0;
                for (int j = 0; j < nd; ++j) an += field.A(i, j) * N[j];
                const double sigma_i = 2 * mu * an + rxN[i] + field.p * N[i];
                g(nd * f + i) =
                    bc[nd * f + i] == BoundaryCondition::Dirichlet ? uf(i) : s * sigma_i;
            }
        }
    }
    const Vec sigma = sys.sigma(u, r, p, g), tau = sys.tau(u, r, g), ups = sys.upsilon(u, p, g);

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

// ---------------------------------------------------------------------------
// Boundary conditions
// ---------------------------------------------------------------------------
namespace
{
using BC = BoundaryCondition;

// Conditions per face and component chosen pseudo-randomly: Dirichlet, Neumann (and Robin)
// per face; with `mixed`, a different type for each component of a boundary face. Robin
// weights are positive and differ between components. At least one boundary face is
// Dirichlet in all components, so that the operators are definite.
struct Conditions
{
    std::vector<BC> type;
    std::vector<double> robin_weight;
};

Conditions random_conditions(const Grid& grid, unsigned seed, bool mixed, bool robin)
{
    const int nd = grid.dim();
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> pick(0, robin ? 2 : 1);
    std::uniform_real_distribution<double> weight(0.1, 10.0);
    Conditions c{std::vector<BC>(size_t(nd) * grid.num_faces(), BC::Dirichlet),
                 std::vector<double>(size_t(nd) * grid.num_faces(), 0.0)};
    const BC types[3] = {BC::Dirichlet, BC::Neumann, BC::Robin};
    bool first = true;
    for (int f = 0; f < grid.num_faces(); ++f)
    {
        if (is_internal(grid, f)) continue;
        if (first)
        {
            first = false;
            continue;  // Dirichlet
        }
        const BC face_type = types[pick(gen)];
        for (int a = 0; a < nd; ++a)
        {
            // Robin is all or nothing on a face.
            const BC type = (mixed && face_type != BC::Robin) ? types[pick(gen) % 2] : face_type;
            c.type[nd * f + a] = type;
            if (type == BC::Robin) c.robin_weight[nd * f + a] = weight(gen);
        }
    }
    if (!robin) c.robin_weight.clear();
    return c;
}
// A constant displacement u with Dirichlet data u and Neumann data 0 gives zero stress on
// every face, and the exact rotation flux tau = u x N and mass flux upsilon = u . N: on each
// component the face value of the displacement is u, whatever the condition. The faces with
// a Robin condition are skipped (a constant displacement is not stress free there).
void expect_constant_displacement_is_exact(const Grid& grid, const CellSystem& sys,
                                           const std::vector<BC>& type)
{
    const int nd = grid.dim(), nc = grid.num_cells(), nf = grid.num_faces();
    const double translation[3] = {0.7, -1.3, 2.1};
    Vec u(nd * nc), g = Vec::Zero(nd * nf);
    for (int c = 0; c < nc; ++c)
        for (int k = 0; k < nd; ++k) u(nd * c + k) = translation[k];
    for (int f = 0; f < nf; ++f)
        for (int k = 0; k < nd; ++k)
            if (!is_internal(grid, f) && type[nd * f + k] == BC::Dirichlet)
                g(nd * f + k) = translation[k];
    const Vec sigma = sys.sigma(u, Vec::Zero(sys.nr * nc), Vec::Zero(nc), g);
    const Vec tau = sys.tau(u, Vec::Zero(sys.nr * nc), g);
    const Vec ups = sys.upsilon(u, Vec::Zero(nc), g);
    const double stress_scale = 2.1 * max_abs(sys.stress);
    for (int f = 0; f < nf; ++f)
    {
        const auto N = embed(grid.face_normal(f));
        const auto uxN = cross(embed(std::vector<double>(translation, translation + nd)), N);
        const double scale = 2.1 * grid.face_area(f);
        const bool robin = !is_internal(grid, f) && type[nd * f] == BC::Robin;
        for (int k = 0; k < nd && !robin; ++k)
            EXPECT_NEAR(sigma(nd * f + k), 0.0, 1e-12 * stress_scale) << "face " << f;
        if (robin) continue;
        for (int k = 0; k < sys.nr; ++k)
            EXPECT_NEAR(tau(sys.nr * f + k), uxN[nd == 3 ? k : 2], 1e-12 * scale) << "face " << f;
        EXPECT_NEAR(
            ups(f),
            translation[0] * N[0] + translation[1] * N[1] + (nd == 3 ? translation[2] * N[2] : 0.0),
            1e-12 * scale)
            << "face " << f;
    }
}
}  // namespace

// A constant displacement u with Dirichlet data u and Neumann data 0 gives zero stress on
// every face, and the exact rotation flux tau = u x N and mass flux upsilon = u . N: on each
// component the face value of the displacement is u, whatever the condition. This holds for
// any grid and any mix of Dirichlet and Neumann components, also for oblique faces, mixed
// faces and non-planar faces (it is an algebraic identity of the entries).
TEST(TpsaProperties, ConstantDisplacementWithBoundaryDataIsExactOnEveryFace)
{
    for (const auto& s : all_sources())
    {
        SCOPED_TRACE(s.name);
        const auto cond = random_conditions(*s.grid, 17, true, false);
        const CellSystem sys(*s.grid, s.mu, cond.type);
        expect_constant_displacement_is_exact(*s.grid, sys, cond.type);
    }
}

namespace
{
// Conditions for a grid with axis-aligned faces for which PorePy's scheme reproduces a linear
// displacement exactly (see discr.h): one type per face and component in 2d; in 3d
// the two tangential components of a face have the same type, the normal component any.
std::vector<BC> exact_conditions_axis_aligned(const Grid& grid, unsigned seed)
{
    const int nd = grid.dim();
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> pick(0, 1);
    const BC types[2] = {BC::Dirichlet, BC::Neumann};
    std::vector<BC> bc(size_t(nd) * grid.num_faces(), BC::Dirichlet);
    for (int f = 0; f < grid.num_faces(); ++f)
    {
        if (is_internal(grid, f)) continue;
        const auto& N = grid.face_normal(f);
        const int normal = int(std::max_element(N.begin(), N.begin() + nd, [](double a, double b)
                                                { return std::abs(a) < std::abs(b); }) -
                               N.begin());
        const BC tangential = types[pick(gen)];
        for (int a = 0; a < nd; ++a) bc[nd * f + a] = a == normal ? types[pick(gen)] : tangential;
        if (nd == 2) bc[nd * f + (1 - normal)] = types[pick(gen)];
    }
    return bc;
}

// The same conditions for all components of a face (valid for oblique faces too).
std::vector<BC> one_type_per_face(const Grid& grid, unsigned seed)
{
    const int nd = grid.dim();
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> pick(0, 1);
    std::vector<BC> bc(size_t(nd) * grid.num_faces(), BC::Dirichlet);
    for (int f = 0; f < grid.num_faces(); ++f)
    {
        if (is_internal(grid, f)) continue;
        const BC type = pick(gen) ? BC::Neumann : BC::Dirichlet;
        for (int a = 0; a < nd; ++a) bc[nd * f + a] = type;
    }
    return bc;
}

LinearField random_linear_field(int nd, unsigned seed)
{
    LinearField field{Mat(nd, nd), std::vector<double>(nd), {0.4, -0.9, 1.7}, 0.6};
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (int i = 0; i < nd; ++i)
    {
        field.b[i] = dist(gen);
        for (int j = 0; j < nd; ++j) field.A(i, j) = dist(gen);
    }
    return field;
}
}  // namespace

// A linear displacement with constant r and p, with Dirichlet data u and Neumann data from
// the exact stress, is reproduced on all faces by the stress, rotation and solid mass
// fluxes, in the cases where PorePy's scheme is exact for it: axis-aligned faces with mixed
// conditions in 2d, and in 3d with the same type in the two tangential components (rollers,
// normal Neumann with tangential Dirichlet), and one type per face on oblique faces.
// Not tested, because the scheme (PorePy's) is not exact there: oblique faces with mixed
// conditions, and axis-aligned 3d faces whose tangential components mix Dirichlet and
// Neumann (see discr.h; these are limits of PorePy's scheme, which this one reproduces).
TEST(TpsaProperties, ExactFluxesWithMixedConditionsOnAxisAlignedFaces)
{
    const double mu = 2.5;
    unsigned seed = 3;
    for (const auto& grid : face_orthogonal_grids())
    {
        const int nd = grid->dim();
        SCOPED_TRACE("dimension " + std::to_string(nd) + ", " + std::to_string(grid->num_cells()) +
                     " cells");
        const auto field = random_linear_field(nd, 11);
        const auto bc = exact_conditions_axis_aligned(*grid, seed++);
        int dirichlet = 0, neumann = 0, mixed_faces = 0;
        for (int f = 0; f < grid->num_faces(); ++f)
        {
            if (is_internal(*grid, f)) continue;
            bool has_d = false, has_n = false;
            for (int a = 0; a < nd; ++a)
            {
                has_d = has_d || bc[nd * f + a] == BC::Dirichlet;
                has_n = has_n || bc[nd * f + a] == BC::Neumann;
            }
            dirichlet += has_d;
            neumann += has_n;
            mixed_faces += has_d && has_n;
        }
        EXPECT_GT(dirichlet, 0);
        EXPECT_GT(neumann, 0);
        EXPECT_GT(mixed_faces, 0);
        expect_exact_fluxes(*grid, mu, field, [](int) { return true; }, 1e-12, bc);
    }
}

TEST(TpsaProperties, ExactFluxesWithOneTypePerFaceOnObliqueFaces)
{
    const double mu = 2.5;
    unsigned seed = 5;
    for (const auto& n : std::vector<std::vector<int>>{{5, 4}, {4, 3, 4}})
    {
        const auto grid = test_grids::rotated_stretched_cartesian(n);
        const int nd = grid->dim();
        SCOPED_TRACE("dimension " + std::to_string(nd));
        const auto field = random_linear_field(nd, 12);
        const auto bc = one_type_per_face(*grid, seed++);
        expect_exact_fluxes(*grid, mu, field, [](int) { return true; }, 1e-12, bc);
    }
}

// Lemma 5.9 with Neumann and Robin faces: the divergence of the stress is symmetric and
// negative definite (some face is Dirichlet), the divergence of the solid mass flux
// symmetric and negative semi-definite, and, with the same type in all components of a face,
// the divergence of the rotation-rotation flux symmetric.
TEST(TpsaProperties, OperatorsAreSymmetricWithNeumannAndRobinFaces)
{
    for (const auto& s : all_sources())
    {
        SCOPED_TRACE(s.name);
        for (bool mixed : {false, true})
        {
            SCOPED_TRACE(mixed ? "mixed" : "one type per face");
            const auto cond = random_conditions(*s.grid, 29, mixed, !mixed);
            const CellSystem sys(*s.grid, s.mu, cond.type, cond.robin_weight);
            const Mat a = sys.div_u * sys.stress;
            EXPECT_LE(relative_difference(a, a.transpose()), 1e-12);
            const Eigen::SelfAdjointEigenSolver<Mat> eig(0.5 * (a + a.transpose()));
            EXPECT_LT(eig.eigenvalues().maxCoeff(), -1e-12 * max_abs(a));

            const Mat m = sys.div_p * sys.solid_mass_total_pressure;
            EXPECT_LE(relative_difference(m, m.transpose()), 1e-12);
            const Eigen::SelfAdjointEigenSolver<Mat> eig_m(0.5 * (m + m.transpose()));
            EXPECT_LE(eig_m.eigenvalues().maxCoeff(), 1e-12 * max_abs(m));

            if (!mixed)
            {
                const Mat rr = sys.div_r * sys.rotation_rotation;
                EXPECT_LE(relative_difference(rr, rr.transpose()), 1e-12);
            }
        }
    }
}

// Robin with weight 0 is the Neumann condition: the same entries in all ten matrices (the
// pattern differs: Robin faces store all blocks).
TEST(TpsaProperties, RobinWithZeroWeightGivesTheNeumannMatrices)
{
    for (const auto& s : all_sources())
    {
        SCOPED_TRACE(s.name);
        const int nd = s.grid->dim();
        const auto neumann = random_conditions(*s.grid, 31, false, false);
        auto robin = neumann;
        robin.robin_weight.assign(neumann.type.size(), 0.0);
        for (auto& t : robin.type)
            if (t == BC::Neumann) t = BC::Robin;
        // Robin faces must have Robin in all components: one type per face above.
        for (int f = 0; f < s.grid->num_faces(); ++f)
            if (!is_internal(*s.grid, f))
                for (int a = 1; a < nd; ++a) ASSERT_EQ(robin.type[nd * f], robin.type[nd * f + a]);
        const CellSystem a(*s.grid, s.mu, neumann.type),
            b(*s.grid, s.mu, robin.type, robin.robin_weight);
        EXPECT_EQ(relative_difference(a.stress, b.stress, 1.0), 0.0);
        EXPECT_EQ(relative_difference(a.stress_rotation, b.stress_rotation, 1.0), 0.0);
        EXPECT_EQ(relative_difference(a.stress_total_pressure, b.stress_total_pressure, 1.0), 0.0);
        EXPECT_EQ(relative_difference(a.rotation_displacement, b.rotation_displacement, 1.0), 0.0);
        EXPECT_EQ(relative_difference(a.rotation_rotation, b.rotation_rotation, 1.0), 0.0);
        EXPECT_EQ(relative_difference(a.solid_mass_displacement, b.solid_mass_displacement, 1.0),
                  0.0);
        EXPECT_EQ(
            relative_difference(a.solid_mass_total_pressure, b.solid_mass_total_pressure, 1.0),
            0.0);
        EXPECT_EQ(relative_difference(a.bound_stress, b.bound_stress, 1.0), 0.0);
        EXPECT_EQ(
            relative_difference(a.bound_rotation_displacement, b.bound_rotation_displacement, 1.0),
            0.0);
        EXPECT_EQ(relative_difference(a.bound_mass_displacement, b.bound_mass_displacement, 1.0),
                  0.0);
    }
}

TEST(TpsaProperties, ListingTheCellsInReverseOrderGivesTheSameMatricesWithConditions)
{
    for (const auto& s : all_sources())
    {
        SCOPED_TRACE(s.name);
        const auto reversed = with_reversed_cell_order(*s.grid);
        const auto cond = random_conditions(*s.grid, 41, true, false);
        const auto robin = random_conditions(*s.grid, 43, false, true);
        for (const Conditions* c : {&cond, &robin})
        {
            const CellSystem a(*s.grid, s.mu, c->type, c->robin_weight);
            const CellSystem b(*reversed, s.mu, c->type, c->robin_weight);
            for (const auto& [x, y] : std::vector<std::pair<const Mat*, const Mat*>>{
                     {&a.stress, &b.stress},
                     {&a.stress_rotation, &b.stress_rotation},
                     {&a.stress_total_pressure, &b.stress_total_pressure},
                     {&a.rotation_displacement, &b.rotation_displacement},
                     {&a.rotation_rotation, &b.rotation_rotation},
                     {&a.solid_mass_displacement, &b.solid_mass_displacement},
                     {&a.solid_mass_total_pressure, &b.solid_mass_total_pressure},
                     {&a.bound_stress, &b.bound_stress},
                     {&a.bound_rotation_displacement, &b.bound_rotation_displacement},
                     {&a.bound_mass_displacement, &b.bound_mass_displacement}})
                EXPECT_LE(relative_difference(*x, *y), 1e-14);
        }
    }
}

// ---------------------------------------------------------------------------
// Edge cases of the boundary conditions
// ---------------------------------------------------------------------------
namespace
{
std::unique_ptr<Grid> single_cell_grid(int nd)
{
    auto grid = Grid::create_cartesian_grid(
        nd, nd == 2 ? std::vector<int>{1, 1} : std::vector<int>{1, 1, 1},
        nd == 2 ? std::vector<double>{2.0, 0.5} : std::vector<double>{2.0, 0.5, 3.0});
    grid->compute_geometry();
    return grid;
}

// The face of a single-cell grid on the high (or low) side in direction `axis`.
int side_face(const Grid& grid, int axis, bool high)
{
    for (int f : grid.faces_of_cell(0))
        if (std::abs(grid.face_normal(f)[axis]) > 0 &&
            (grid.face_center(f)[axis] > grid.cell_center(0)[axis]) == high)
            return f;
    throw std::runtime_error("no such face");
}

bool all_finite(const Mat& m)
{
    return m.allFinite();
}

std::vector<const Mat*> all_matrices(const CellSystem& s)
{
    return {&s.stress,
            &s.stress_rotation,
            &s.stress_total_pressure,
            &s.rotation_displacement,
            &s.rotation_rotation,
            &s.solid_mass_displacement,
            &s.solid_mass_total_pressure,
            &s.bound_stress,
            &s.bound_rotation_displacement,
            &s.bound_mass_displacement};
}
}  // namespace

// A grid with one cell, every type combination (Dirichlet or Neumann per component, and
// Robin in all components) on every side, Dirichlet on the other faces. The entries are
// finite, the bound matrices of a face only use the data of that face, and for the
// conditions that are not Robin a constant displacement is exact.
TEST(TpsaEdgeCases, SingleCellWithEveryTypeOnEverySide)
{
    for (int nd : {2, 3})
    {
        const auto grid = single_cell_grid(nd);
        const std::vector<double> mu{3.0};
        ASSERT_EQ(grid->num_cells(), 1);
        for (int axis = 0; axis < nd; ++axis)
            for (bool high : {false, true})
                for (int code = 0; code < (1 << nd) + 1; ++code)
                {
                    const int face = side_face(*grid, axis, high);
                    SCOPED_TRACE("dimension " + std::to_string(nd) + ", axis " +
                                 std::to_string(axis) + (high ? " high" : " low") + ", code " +
                                 std::to_string(code));
                    const bool robin = code == (1 << nd);
                    std::vector<BC> type(size_t(nd) * grid->num_faces(), BC::Dirichlet);
                    std::vector<double> weight;
                    if (robin) weight.assign(type.size(), 0.0);
                    for (int a = 0; a < nd; ++a)
                    {
                        type[nd * face + a] =
                            robin ? BC::Robin : ((code >> a) & 1 ? BC::Neumann : BC::Dirichlet);
                        if (robin) weight[nd * face + a] = 0.3 + 2.0 * a;
                    }
                    const CellSystem sys(*grid, mu, type, weight);
                    for (const Mat* m : all_matrices(sys)) EXPECT_TRUE(all_finite(*m));
                    for (int f = 0; f < grid->num_faces(); ++f)
                        for (int k = 0; k < nd * grid->num_faces(); ++k)
                        {
                            if (k / nd == f) continue;
                            for (int r = 0; r < nd; ++r)
                                EXPECT_EQ(sys.bound_stress(nd * f + r, k), 0.0);
                            for (int r = 0; r < sys.nr; ++r)
                                EXPECT_EQ(sys.bound_rotation_displacement(sys.nr * f + r, k), 0.0);
                            EXPECT_EQ(sys.bound_mass_displacement(f, k), 0.0);
                        }
                    if (!robin) expect_constant_displacement_is_exact(*grid, sys, type);
                }
    }
}

// One Dirichlet face, Neumann on all other boundary faces (a pure traction problem with
// one clamped face): the stress and solid mass operators are symmetric and a constant
// displacement is exact.
TEST(TpsaEdgeCases, OneDirichletFaceAndNeumannElsewhere)
{
    for (const auto& s : all_sources())
    {
        SCOPED_TRACE(s.name);
        const int nd = s.grid->dim();
        std::vector<BC> type(size_t(nd) * s.grid->num_faces(), BC::Neumann);
        bool first = true;
        for (int f = 0; f < s.grid->num_faces(); ++f)
        {
            if (is_internal(*s.grid, f)) continue;
            if (first)
                for (int a = 0; a < nd; ++a) type[nd * f + a] = BC::Dirichlet;
            first = false;
        }
        const CellSystem sys(*s.grid, s.mu, type);
        for (const Mat* m : all_matrices(sys)) EXPECT_TRUE(all_finite(*m));
        const Mat a = sys.div_u * sys.stress;
        EXPECT_LE(relative_difference(a, a.transpose()), 1e-12);
        const Mat m = sys.div_p * sys.solid_mass_total_pressure;
        EXPECT_LE(relative_difference(m, m.transpose()), 1e-12);
        expect_constant_displacement_is_exact(*s.grid, sys, type);
    }
}

// Robin conditions on every boundary face with weight 0 are the Neumann conditions, and
// with a very large weight the Dirichlet conditions, in all ten matrices. Weights of 1e300
// give finite entries.
TEST(TpsaEdgeCases, RobinOverTheWholeBoundaryApproachesNeumannAndDirichlet)
{
    for (const auto& s : all_sources())
    {
        SCOPED_TRACE(s.name);
        const int nd = s.grid->dim();
        const size_t n = size_t(nd) * s.grid->num_faces();
        std::vector<BC> robin(n, BC::Robin), neumann(n, BC::Neumann), dirichlet(n, BC::Dirichlet);
        const double mu_max = *std::max_element(s.mu.begin(), s.mu.end());

        const CellSystem a(*s.grid, s.mu, neumann);
        const CellSystem b(*s.grid, s.mu, robin, std::vector<double>(n, 0.0));
        const auto ma = all_matrices(a), mb = all_matrices(b);
        for (size_t i = 0; i < ma.size(); ++i)
            EXPECT_EQ(relative_difference(*ma[i], *mb[i], 1.0), 0.0);

        const CellSystem c(*s.grid, s.mu, dirichlet);
        const CellSystem d(*s.grid, s.mu, robin, std::vector<double>(n, 1e12 * mu_max));
        const auto mc = all_matrices(c), md = all_matrices(d);
        for (size_t i = 0; i < mc.size(); ++i)
        {
            EXPECT_TRUE(all_finite(*md[i]));
            // Entries that vanish for Dirichlet are of the order of 1e-12 for Robin; the
            // scale is at least 1, the order of the geometric coefficients.
            EXPECT_LE(relative_difference(*mc[i], *md[i], std::max(max_abs(*mc[i]), 1.0)), 1e-9)
                << "matrix " << i;
        }

        // Weights near the largest double give finite entries.
        const CellSystem e(*s.grid, s.mu, robin, std::vector<double>(n, 1e300));
        for (const Mat* m : all_matrices(e)) EXPECT_TRUE(all_finite(*m));
    }
}

// A contrast of 1e12 in mu between two unit cells, each next to Neumann faces: the small
// weights of the internal face keep their relative accuracy, and the Neumann faces are finite
// with the datum weight d = delta / (2 |k| mu) of the cell's own modulus (here delta = 1/2,
// |k| = 1). With w_i = 2 mu_i the weights of the internal face are
// Xi_0 = Xi~_1 = 1 / (1e12 + 1) and Xi_1 = Xi~_0 = 1e12 / (1e12 + 1).
TEST(TpsaEdgeCases, ContrastInShearModulusNextToNeumannFaces)
{
    for (int nd : {2, 3})
    {
        SCOPED_TRACE("dimension " + std::to_string(nd));
        auto grid = Grid::create_cartesian_grid(
            nd, nd == 2 ? std::vector<int>{2, 1} : std::vector<int>{2, 1, 1},
            nd == 2 ? std::vector<double>{2.0, 1.0} : std::vector<double>{2.0, 1.0, 1.0});
        grid->compute_geometry();
        const std::vector<double> mu{1.0, 1e12};
        std::vector<BC> type(size_t(nd) * grid->num_faces(), BC::Dirichlet);
        for (int f = 0; f < grid->num_faces(); ++f)
            if (!is_internal(*grid, f))
                for (int a = 0; a < nd; ++a) type[nd * f + a] = BC::Neumann;
        const CellSystem sys(*grid, mu, type);
        for (const Mat* m : all_matrices(sys)) EXPECT_TRUE(all_finite(*m));

        const double small = 1.0 / (1e12 + 1.0), large = 1e12 / (1e12 + 1.0);
        const double xi[2] = {small, large}, xi_tilde[2] = {large, small};
        auto expect_rel = [](double actual, double expected)
        { EXPECT_NEAR(actual, expected, 1e-14 * std::abs(expected)); };
        for (int f = 0; f < grid->num_faces(); ++f)
        {
            const auto& N = grid->face_normal(f);
            if (is_internal(*grid, f))
            {
                for (int c = 0; c < 2; ++c)
                {
                    expect_rel(sys.solid_mass_displacement(f, nd * c), N[0] * xi[c]);
                    expect_rel(sys.stress_total_pressure(nd * f, c), N[0] * xi_tilde[c]);
                }
                continue;
            }
            const int c = grid->cells_of_face(f)[0];
            const double s = grid->sign_of_face_cell(f, c);
            for (int a = 0; a < nd; ++a)
            {
                EXPECT_EQ(sys.stress_total_pressure(nd * f + a, c), 0.0);
                EXPECT_EQ(sys.stress(nd * f + a, nd * c + a), 0.0);
                EXPECT_EQ(sys.bound_stress(nd * f + a, nd * f + a), s);
                if (N[a] != 0.0)
                    expect_rel(sys.bound_mass_displacement(f, nd * f + a), N[a] * 0.25 / mu[c]);
            }
        }
    }
}

// The types on internal faces are ignored: any types there (also Robin, with zero weights or
// with no weight vector at all) give the same ten matrices, bit for bit, as Dirichlet. With any
// conditions on the boundary, the rows of internal faces are those of the all-Dirichlet
// discretization.
TEST(TpsaEdgeCases, TypesOnInternalFacesAreIgnoredAndInternalRowsDoNotDependOnConditions)
{
    for (const auto& s : all_sources())
    {
        SCOPED_TRACE(s.name);
        const int nd = s.grid->dim(), nr = num_rotation_components(nd);
        auto cond = random_conditions(*s.grid, 53, true, true);
        auto noisy = cond;
        std::mt19937 gen(7);
        const BC types[3] = {BC::Dirichlet, BC::Neumann, BC::Robin};
        for (int f = 0; f < s.grid->num_faces(); ++f)
            if (is_internal(*s.grid, f))
                for (int a = 0; a < nd; ++a) noisy.type[nd * f + a] = types[gen() % 3];
        const CellSystem a(*s.grid, s.mu, cond.type, cond.robin_weight);
        const CellSystem b(*s.grid, s.mu, noisy.type, noisy.robin_weight);
        const auto ma = all_matrices(a), mb = all_matrices(b);
        for (size_t i = 0; i < ma.size(); ++i)
            EXPECT_EQ(relative_difference(*ma[i], *mb[i], 1.0), 0.0);

        // Robin only on internal faces, and no weight vector.
        auto plain = random_conditions(*s.grid, 59, true, false);
        auto plain_noisy = plain;
        for (int f = 0; f < s.grid->num_faces(); ++f)
            if (is_internal(*s.grid, f))
                for (int a = 0; a < nd; ++a) plain_noisy.type[nd * f + a] = BC::Robin;
        const CellSystem c(*s.grid, s.mu, plain.type);
        const CellSystem d(*s.grid, s.mu, plain_noisy.type);
        const auto mc = all_matrices(c), md = all_matrices(d);
        for (size_t i = 0; i < mc.size(); ++i)
            EXPECT_EQ(relative_difference(*mc[i], *md[i], 1.0), 0.0);

        const CellSystem dirichlet(*s.grid, s.mu);
        // Matrix and rows per face of the seven face-cell matrices.
        const std::vector<std::tuple<const Mat*, const Mat*, int>> rows{
            {&a.stress, &dirichlet.stress, nd},
            {&a.stress_rotation, &dirichlet.stress_rotation, nd},
            {&a.stress_total_pressure, &dirichlet.stress_total_pressure, nd},
            {&a.rotation_displacement, &dirichlet.rotation_displacement, nr},
            {&a.rotation_rotation, &dirichlet.rotation_rotation, nr},
            {&a.solid_mass_displacement, &dirichlet.solid_mass_displacement, 1},
            {&a.solid_mass_total_pressure, &dirichlet.solid_mass_total_pressure, 1}};
        for (const auto& [x, y, per_face] : rows)
            for (int f = 0; f < s.grid->num_faces(); ++f)
                if (is_internal(*s.grid, f))
                    EXPECT_EQ((x->middleRows(per_face * f, per_face) -
                               y->middleRows(per_face * f, per_face))
                                  .cwiseAbs()
                                  .maxCoeff(),
                              0.0)
                        << "face " << f;
    }
}

// With random types per component (Dirichlet, Neumann, or Robin in all components of a
// face), the rows of a face couple only the cells of the face and the bound matrices only
// the data of the face; a constant displacement is exact on the faces without Robin.
TEST(TpsaEdgeCases, RandomPerComponentConditionsKeepTheStencilsAndConsistency)
{
    for (const auto& s : all_sources())
    {
        SCOPED_TRACE(s.name);
        const int nd = s.grid->dim(), nr = num_rotation_components(nd);
        const auto cond = random_conditions(*s.grid, 61, true, true);
        const CellSystem sys(*s.grid, s.mu, cond.type, cond.robin_weight);
        const std::vector<std::tuple<const Mat*, int, int>> face_cell{
            {&sys.stress, nd, nd},
            {&sys.stress_rotation, nd, nr},
            {&sys.stress_total_pressure, nd, 1},
            {&sys.rotation_displacement, nr, nd},
            {&sys.rotation_rotation, nr, nr},
            {&sys.solid_mass_displacement, 1, nd},
            {&sys.solid_mass_total_pressure, 1, 1}};
        for (const auto& [m, row_comp, col_comp] : face_cell)
            for (int row = 0; row < m->rows(); ++row)
            {
                const auto cells = s.grid->cells_of_face(row / row_comp);
                for (int col = 0; col < m->cols(); ++col)
                    if ((*m)(row, col) != 0.0)
                        EXPECT_NE(std::find(cells.begin(), cells.end(), col / col_comp),
                                  cells.end())
                            << "row " << row << " column " << col;
            }
        const std::vector<std::pair<const Mat*, int>> bound{{&sys.bound_stress, nd},
                                                            {&sys.bound_rotation_displacement, nr},
                                                            {&sys.bound_mass_displacement, 1}};
        for (const auto& [m, row_comp] : bound)
            for (int row = 0; row < m->rows(); ++row)
                for (int col = 0; col < m->cols(); ++col)
                    if ((*m)(row, col) != 0.0) EXPECT_EQ(col / nd, row / row_comp);
        expect_constant_displacement_is_exact(*s.grid, sys, cond.type);
    }
}
