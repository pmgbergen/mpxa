// Property tests for TPFA and MPFA.
//
// The tests check properties that the discretizations must have on any grid,
// without a reference implementation:
//
//  P1 Consistency: for a linear pressure p(x) = a.x + c, with boundary data taken from
//     p, the discrete flux equals the exact flux -n_f^T K a on every face.
//  P2 Boundary pressure reconstruction: the reconstructed pressure on a boundary face
//     equals p(x_f).
//  P3 Hydrostatic equilibrium: with p = b.x and the vector source b, the total flux is
//     zero, and the reconstructed boundary pressure is p(x_f).
//  P4 (TPFA) The matrix div * flux is symmetric positive semi-definite, with the
//     constants in the null space if all boundaries are Neumann.
//
// MPFA is consistent on any grid and tensor. TPFA is consistent only if the grid is
// K-orthogonal (Cartesian grid, diagonal tensor), so P1-P3 use such cases for TPFA.
// The exact flux of a linear field is continuous across a face only if K is the same in
// both cells, so P1 and P2 use a tensor that is constant in space; P3 holds for any
// tensor and uses cell-wise varying ones.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../include/compressed_storage.h"
#include "../../include/discr.h"
#include "../../include/grid.h"
#include "../../include/tensor.h"
#include "hand_built_grids.h"

namespace
{

using Matrix = CompressedDataStorage<double>;
using Vec = std::vector<double>;
using BcMap = std::unordered_map<int, BoundaryCondition>;

// The vector source matrices have this many columns per cell (x, y, z), also in 2d.
constexpr int kVectorSourceDim = 3;

// ---------------------------------------------------------------------------------
// Linear algebra helpers
// ---------------------------------------------------------------------------------

// y = A x for a matrix in CSR format.
Vec multiply(const Matrix& A, const Vec& x)
{
    EXPECT_EQ(static_cast<size_t>(A.num_cols()), x.size());
    Vec y(A.num_rows(), 0.0);
    const auto& row_ptr = A.row_ptr();
    const auto& col_idx = A.col_idx();
    const auto& data = A.data();
    for (int i = 0; i < A.num_rows(); ++i)
    {
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k)
        {
            y[i] += data[k] * x[col_idx[k]];
        }
    }
    return y;
}

// Dense representation, for the small matrices of the structure test.
std::vector<Vec> to_dense(const Matrix& A)
{
    std::vector<Vec> dense(A.num_rows(), Vec(A.num_cols(), 0.0));
    for (int i = 0; i < A.num_rows(); ++i)
    {
        for (int k = A.row_ptr()[i]; k < A.row_ptr()[i + 1]; ++k)
        {
            dense[i][A.col_idx()[k]] += A.data()[k];
        }
    }
    return dense;
}

double max_abs(const Vec& v)
{
    double m = 0.0;
    for (double x : v) m = std::max(m, std::abs(x));
    return m;
}

// ---------------------------------------------------------------------------------
// Grids
// ---------------------------------------------------------------------------------

std::unique_ptr<Grid> cartesian_grid(const std::vector<int>& num_cells,
                                     const std::vector<double>& lengths)
{
    auto grid = Grid::create_cartesian_grid(static_cast<int>(num_cells.size()), num_cells, lengths);
    grid->compute_geometry();
    return grid;
}

// A 2d grid with the topology of a Cartesian grid and randomly moved interior nodes, so
// that the cells are general convex quadrilaterals. The boundary nodes stay on the
// boundary of the box. The displacement is at most `amplitude` times the mesh size.
std::unique_ptr<Grid> perturbed_grid_2d(const std::vector<int>& num_cells,
                                        const std::vector<double>& lengths, double amplitude,
                                        unsigned seed)
{
    auto cart = Grid::create_cartesian_grid(2, num_cells, lengths);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);

    auto nodes = cart->nodes();
    for (auto& node : nodes)
    {
        for (int d = 0; d < 2; ++d)
        {
            const double h = lengths[d] / num_cells[d];
            const bool on_boundary =
                std::abs(node[d]) < 1e-12 || std::abs(node[d] - lengths[d]) < 1e-12;
            // Always draw, so that the sequence does not depend on which nodes are interior.
            const double shift = amplitude * h * uniform(gen);
            // A node on the boundary in one coordinate keeps that coordinate.
            if (!on_boundary)
            {
                node[d] += shift;
            }
        }
    }

    const auto& cf = cart->cell_faces();
    const auto& fn = cart->face_nodes();
    auto cell_faces = std::make_shared<CompressedDataStorage<int>>(
        cf.num_rows(), cf.num_cols(), cf.row_ptr(), cf.col_idx(), cf.data(), true);
    auto face_nodes = std::make_shared<CompressedDataStorage<int>>(
        fn.num_rows(), fn.num_cols(), fn.row_ptr(), fn.col_idx(), fn.data(), true);
    auto grid = std::make_unique<Grid>(2, nodes, cell_faces, face_nodes);
    grid->compute_geometry();
    return grid;
}

// ---------------------------------------------------------------------------------
// Tensors
// ---------------------------------------------------------------------------------

enum class Kind
{
    Isotropic,
    Diagonal,
    Full
};

// A symmetric positive definite tensor of the given kind. With `contrast` > 1 the
// tensor of cell c is scaled by a factor between 1 and `contrast`, drawn at random;
// otherwise it is the same in all cells.
SecondOrderTensor make_tensor(const Grid& grid, Kind kind, double contrast = 1.0)
{
    const int dim = grid.dim();
    const int n = grid.num_cells();
    std::mt19937 gen(17);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    Vec scale(n, 1.0);
    if (contrast > 1.0)
    {
        for (auto& s : scale) s = std::pow(contrast, uniform(gen));
    }
    auto component = [&](double value)
    {
        Vec v(n);
        for (int i = 0; i < n; ++i) v[i] = value * scale[i];
        return v;
    };

    SecondOrderTensor K(dim, n, component(2.0));
    if (kind == Kind::Isotropic) return K;
    K.with_kyy(component(3.0));
    if (dim == 3) K.with_kzz(component(5.0));
    if (kind == Kind::Diagonal) return K;
    // Off-diagonal entries small enough that the tensor is diagonally dominant.
    K.with_kxy(component(0.7));
    if (dim == 3)
    {
        K.with_kxz(component(0.5));
        K.with_kyz(component(-0.9));
    }
    return K;
}

// Full 3x3 matrix of the tensor in a cell, from the layout [xx, yy, zz, xy, xz, yz].
std::array<std::array<double, 3>, 3> tensor_matrix(const SecondOrderTensor& K, int cell)
{
    const auto d = K.full_data(cell);
    return {{{d[0], d[3], d[4]}, {d[3], d[1], d[5]}, {d[4], d[5], d[2]}}};
}

// ---------------------------------------------------------------------------------
// Boundary conditions
// ---------------------------------------------------------------------------------

enum class BcMix
{
    Dirichlet,
    Neumann,
    Mixed
};

// Boundary condition for every boundary face. In the mixed case every second boundary
// face is Dirichlet.
BcMap make_bc(const Grid& grid, BcMix mix)
{
    BcMap bc;
    int counter = 0;
    for (int face : grid.boundary_faces())
    {
        const bool dirichlet = mix == BcMix::Dirichlet || (mix == BcMix::Mixed && counter % 2 == 0);
        bc[face] = dirichlet ? BoundaryCondition::Dirichlet : BoundaryCondition::Neumann;
        ++counter;
    }
    return bc;
}

// ---------------------------------------------------------------------------------
// Fields
// ---------------------------------------------------------------------------------

// A linear field p(x) = slope . x + offset.
struct LinearField
{
    std::array<double, 3> slope;
    double offset;

    double operator()(const std::vector<double>& x) const
    {
        double p = offset;
        for (size_t d = 0; d < x.size(); ++d) p += slope[d] * x[d];
        return p;
    }
};

const LinearField kField{{1.3, -0.7, 0.4}, 0.5};

Vec cell_values(const Grid& grid, const LinearField& p)
{
    Vec v(grid.num_cells());
    for (int c = 0; c < grid.num_cells(); ++c) v[c] = p(grid.cell_center(c));
    return v;
}

// Exact flux of p across face f in the direction of the stored face normal,
// -n_f^T K a, with K taken from the first cell of the face.
double exact_flux(const Grid& grid, const SecondOrderTensor& K, const LinearField& p, int face)
{
    const int cell = grid.cells_of_face(face)[0];
    const auto Km = tensor_matrix(K, cell);
    const auto& n = grid.face_normal(face);
    double flux = 0.0;
    for (int i = 0; i < grid.dim(); ++i)
        for (int j = 0; j < grid.dim(); ++j) flux -= n[i] * Km[i][j] * p.slope[j];
    return flux;
}

// Boundary data of the linear field, per face (zero on internal faces): the value of p
// on Dirichlet faces, the flux out of the domain on Neumann faces.
Vec boundary_data(const Grid& grid, const SecondOrderTensor& K, const BcMap& bc,
                  const LinearField& p)
{
    Vec g(grid.num_faces(), 0.0);
    for (const auto& [face, type] : bc)
    {
        if (type == BoundaryCondition::Dirichlet)
        {
            g[face] = p(grid.face_center(face));
        }
        else
        {
            const int cell = grid.cells_of_face(face)[0];
            g[face] = grid.sign_of_face_cell(face, cell) * exact_flux(grid, K, p, face);
        }
    }
    return g;
}

// ---------------------------------------------------------------------------------
// Properties
// ---------------------------------------------------------------------------------

using Discretize =
    std::function<ScalarDiscretization(const Grid&, const SecondOrderTensor&, const BcMap&)>;

// P1 and P2.
void check_linear_field(const Grid& grid, const SecondOrderTensor& K, const BcMap& bc,
                        const Discretize& discretize, double tol = 1e-12)
{
    const auto discr = discretize(grid, K, bc);
    const Vec p = cell_values(grid, kField);
    const Vec g = boundary_data(grid, K, bc, kField);

    // P1: flux.
    const Vec f_cell = multiply(*discr.flux, p);
    const Vec f_bound = multiply(*discr.bound_flux, g);
    Vec exact(grid.num_faces());
    for (int f = 0; f < grid.num_faces(); ++f) exact[f] = exact_flux(grid, K, kField, f);
    const double scale = max_abs(exact);
    ASSERT_GT(scale, 0.0);
    for (int f = 0; f < grid.num_faces(); ++f)
    {
        EXPECT_NEAR(f_cell[f] + f_bound[f], exact[f], tol * scale) << "flux, face " << f;
    }

    // P2: pressure on boundary faces. Rows of internal faces are empty.
    const Vec pc = multiply(*discr.bound_pressure_cell, p);
    const Vec pf = multiply(*discr.bound_pressure_face, g);
    const double p_scale = std::max(1.0, max_abs(p));
    for (int f = 0; f < grid.num_faces(); ++f)
    {
        if (bc.count(f))
        {
            EXPECT_NEAR(pc[f] + pf[f], kField(grid.face_center(f)), tol * p_scale)
                << "boundary pressure, face " << f;
        }
        else
        {
            EXPECT_EQ(discr.bound_pressure_cell->row_ptr()[f + 1],
                      discr.bound_pressure_cell->row_ptr()[f])
                << "internal face " << f;
            EXPECT_EQ(discr.bound_pressure_face->row_ptr()[f + 1],
                      discr.bound_pressure_face->row_ptr()[f])
                << "internal face " << f;
            EXPECT_EQ(discr.bound_pressure_vector_source->row_ptr()[f + 1],
                      discr.bound_pressure_vector_source->row_ptr()[f])
                << "internal face " << f;
        }
    }
}

// P3: the pressure p = b.x is in hydrostatic equilibrium with the vector source b.
void check_hydrostatic(const Grid& grid, const SecondOrderTensor& K, const BcMap& bc,
                       const Discretize& discretize, double tol = 1e-12)
{
    const auto discr = discretize(grid, K, bc);
    const LinearField hydrostatic{{0.9, -1.1, 0.6}, 0.0};
    const Vec p = cell_values(grid, hydrostatic);

    // Dirichlet data is the pressure. Neumann data is the total flux, which is zero.
    Vec g(grid.num_faces(), 0.0);
    for (const auto& [face, type] : bc)
    {
        if (type == BoundaryCondition::Dirichlet) g[face] = hydrostatic(grid.face_center(face));
    }
    // The vector source is the constant b in all cells, three components per cell.
    Vec b(kVectorSourceDim * grid.num_cells(), 0.0);
    for (int c = 0; c < grid.num_cells(); ++c)
        for (int d = 0; d < grid.dim(); ++d) b[kVectorSourceDim * c + d] = hydrostatic.slope[d];

    ASSERT_EQ(discr.vector_source->num_cols(), kVectorSourceDim * grid.num_cells());
    ASSERT_EQ(discr.bound_pressure_vector_source->num_cols(), kVectorSourceDim * grid.num_cells());

    const Vec f1 = multiply(*discr.flux, p);
    const Vec f2 = multiply(*discr.bound_flux, g);
    const Vec f3 = multiply(*discr.vector_source, b);
    const double flux_scale = max_abs(f3);
    ASSERT_GT(flux_scale, 0.0) << "the vector source must have an effect";
    for (int f = 0; f < grid.num_faces(); ++f)
    {
        EXPECT_NEAR(f1[f] + f2[f] + f3[f], 0.0, tol * flux_scale) << "total flux, face " << f;
    }

    const Vec p1 = multiply(*discr.bound_pressure_cell, p);
    const Vec p2 = multiply(*discr.bound_pressure_face, g);
    const Vec p3 = multiply(*discr.bound_pressure_vector_source, b);
    const double p_scale = std::max(1.0, max_abs(p));
    for (const auto& entry : bc)
    {
        const int f = entry.first;
        EXPECT_NEAR(p1[f] + p2[f] + p3[f], hydrostatic(grid.face_center(f)), tol * p_scale)
            << "boundary pressure, face " << f;
    }
}

const Discretize kTpfa = [](const Grid& g, const SecondOrderTensor& K, const BcMap& bc)
{ return tpfa(g, K, bc); };
const Discretize kMpfa = [](const Grid& g, const SecondOrderTensor& K, const BcMap& bc)
{ return mpfa(g, K, bc); };

const BcMix kMixes[] = {BcMix::Dirichlet, BcMix::Neumann, BcMix::Mixed};
const char* mix_name(BcMix m)
{
    return m == BcMix::Dirichlet ? "Dirichlet" : (m == BcMix::Neumann ? "Neumann" : "Mixed");
}

// The grids of the MPFA sweeps: name and grid.
struct NamedGrid
{
    std::string name;
    std::unique_ptr<Grid> grid;
};

std::vector<NamedGrid> mpfa_grids()
{
    std::vector<NamedGrid> grids;
    grids.push_back({"cart2d", cartesian_grid({4, 3}, {2.0, 1.5})});
    grids.push_back({"perturbed2d", perturbed_grid_2d({5, 4}, {2.0, 1.5}, 0.25, 3)});
    grids.push_back({"cart3d", cartesian_grid({3, 2, 3}, {1.0, 0.7, 1.3})});
    // Triangle and quadrilateral faces in one grid.
    grids.push_back({"prisms", test_grids::build_two_prisms()});
    return grids;
}

}  // namespace

// ---------------------------------------------------------------------------------
// MPFA
// ---------------------------------------------------------------------------------

TEST(FvProperties, MpfaReproducesLinearFields)
{
    for (const auto& [name, grid] : mpfa_grids())
        for (Kind kind : {Kind::Isotropic, Kind::Diagonal, Kind::Full})
            for (BcMix mix : kMixes)
            {
                SCOPED_TRACE(name + " kind " + std::to_string(static_cast<int>(kind)) + " " +
                             mix_name(mix));
                const auto K = make_tensor(*grid, kind);
                check_linear_field(*grid, K, make_bc(*grid, mix), kMpfa);
            }
}

TEST(FvProperties, MpfaHydrostaticEquilibrium)
{
    for (const auto& [name, grid] : mpfa_grids())
        for (Kind kind : {Kind::Isotropic, Kind::Diagonal, Kind::Full})
            for (BcMix mix : kMixes)
            {
                SCOPED_TRACE(name + " kind " + std::to_string(static_cast<int>(kind)) + " " +
                             mix_name(mix));
                // Cell-wise varying tensor with a contrast of 1e3: the property does not
                // depend on K.
                const auto K = make_tensor(*grid, kind, 1e3);
                check_hydrostatic(*grid, K, make_bc(*grid, mix), kMpfa);
            }
}

// ---------------------------------------------------------------------------------
// TPFA
// ---------------------------------------------------------------------------------

namespace
{
std::vector<NamedGrid> tpfa_grids()
{
    std::vector<NamedGrid> grids;
    grids.push_back({"cart2d", cartesian_grid({4, 3}, {2.0, 1.5})});
    grids.push_back({"cart3d", cartesian_grid({3, 2, 3}, {1.0, 0.7, 1.3})});
    return grids;
}
}  // namespace

TEST(FvProperties, TpfaReproducesLinearFieldsOnKOrthogonalGrids)
{
    for (const auto& [name, grid] : tpfa_grids())
        for (Kind kind : {Kind::Isotropic, Kind::Diagonal})
            for (BcMix mix : kMixes)
            {
                SCOPED_TRACE(name + " kind " + std::to_string(static_cast<int>(kind)) + " " +
                             mix_name(mix));
                const auto K = make_tensor(*grid, kind);
                check_linear_field(*grid, K, make_bc(*grid, mix), kTpfa);
            }
}

TEST(FvProperties, TpfaHydrostaticEquilibriumOnKOrthogonalGrids)
{
    for (const auto& [name, grid] : tpfa_grids())
        for (Kind kind : {Kind::Isotropic, Kind::Diagonal})
            for (BcMix mix : kMixes)
            {
                SCOPED_TRACE(name + " kind " + std::to_string(static_cast<int>(kind)) + " " +
                             mix_name(mix));
                const auto K = make_tensor(*grid, kind, 1e3);
                check_hydrostatic(*grid, K, make_bc(*grid, mix), kTpfa);
            }
}

// P4. A = div * flux, with div(c, f) the sign of face f in cell c, is the
// discretization of -div(K grad p).
TEST(FvProperties, TpfaMatrixIsSymmetricPositiveSemiDefinite)
{
    std::vector<NamedGrid> grids = tpfa_grids();
    grids.push_back({"perturbed2d", perturbed_grid_2d({5, 4}, {2.0, 1.5}, 0.25, 3)});
    for (const auto& [name, grid] : grids)
        for (Kind kind : {Kind::Isotropic, Kind::Diagonal, Kind::Full})
            for (BcMix mix : kMixes)
            {
                // A full tensor is K-orthogonal only on the Cartesian grids.
                if (kind == Kind::Full && name.find("cart") == std::string::npos) continue;
                SCOPED_TRACE(name + " kind " + std::to_string(static_cast<int>(kind)) + " " +
                             mix_name(mix));
                const auto K = make_tensor(*grid, kind, 100.0);
                const auto bc = make_bc(*grid, mix);
                const auto discr = tpfa(*grid, K, bc);
                const int n = grid->num_cells();

                // Assemble A = div * flux densely.
                const auto flux = to_dense(*discr.flux);
                std::vector<Vec> A(n, Vec(n, 0.0));
                for (int f = 0; f < grid->num_faces(); ++f)
                    for (int c : grid->cells_of_face(f))
                        for (int j = 0; j < n; ++j)
                            A[c][j] += grid->sign_of_face_cell(f, c) * flux[f][j];

                double a_max = 0.0;
                for (const auto& row : A) a_max = std::max(a_max, max_abs(row));
                ASSERT_GT(a_max, 0.0);

                // Symmetry.
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j)
                        EXPECT_NEAR(A[i][j], A[j][i], 1e-12 * a_max) << i << "," << j;

                // Positive transmissibilities: non-positive off-diagonal entries, so that
                // the quadratic form below is a sum of weighted squares plus boundary terms.
                // (The precondition for a perturbed grid: if it fails, the grid is not
                // suitable for TPFA, which is not a defect.)
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j)
                        if (i != j)
                        {
                            ASSERT_LE(A[i][j], 1e-12 * a_max) << "off-diagonal " << i << "," << j;
                        }

                // x^T A x >= 0 for random x.
                std::mt19937 gen(5);
                std::uniform_real_distribution<double> uniform(-1.0, 1.0);
                for (int trial = 0; trial < 20; ++trial)
                {
                    Vec x(n);
                    for (auto& v : x) v = uniform(gen);
                    double xAx = 0.0;
                    for (int i = 0; i < n; ++i)
                        for (int j = 0; j < n; ++j) xAx += x[i] * A[i][j] * x[j];
                    EXPECT_GE(xAx, -1e-12 * a_max);
                    if (mix != BcMix::Neumann)
                    {
                        EXPECT_GT(xAx, 0.0) << "positive definite with a Dirichlet boundary";
                    }
                }

                // Constants are in the null space exactly when there is no Dirichlet face.
                double row_sum_max = 0.0;
                for (const auto& row : A)
                {
                    double s = 0.0;
                    for (double v : row) s += v;
                    row_sum_max = std::max(row_sum_max, std::abs(s));
                }
                if (mix == BcMix::Neumann)
                {
                    EXPECT_LE(row_sum_max, 1e-12 * a_max);
                }
                else
                {
                    EXPECT_GT(row_sum_max, 1e-6 * a_max);
                }
            }
}
