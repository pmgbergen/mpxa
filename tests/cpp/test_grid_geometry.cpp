// Geometry of grids that are not aligned with the coordinate axes or are not made of
// parallelograms and parallelepipeds. The grids are built by hand from nodes, the nodes
// of each face and the faces of each cell, and the expected values are computed from
// formulas that do not use the code under test.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <vector>

#include "../../include/grid.h"

namespace
{
using Vec = std::vector<double>;
constexpr double TOL = 1e-14;

// Build a grid. `face_nodes[f]` lists the nodes of face f (in any order, as the grid does
// not keep an order), `cell_faces[c]` the faces of cell c. The first cell of a face gets
// sign +1 and the second -1, so that the normal of a face points out of its first cell.
std::unique_ptr<Grid> build_grid(int dim, std::vector<Vec> nodes,
                                 const std::vector<std::vector<int>>& face_nodes,
                                 const std::vector<std::vector<int>>& cell_faces)
{
    const int num_nodes = nodes.size();
    const int num_faces = face_nodes.size();
    const int num_cells = cell_faces.size();

    // face_nodes storage: rows are nodes, columns are faces.
    std::vector<std::vector<int>> faces_of_node(num_nodes);
    for (int f = 0; f < num_faces; ++f)
    {
        for (int n : face_nodes[f])
        {
            faces_of_node[n].push_back(f);
        }
    }
    std::vector<int> fn_ptr{0}, fn_idx;
    for (int n = 0; n < num_nodes; ++n)
    {
        fn_idx.insert(fn_idx.end(), faces_of_node[n].begin(), faces_of_node[n].end());
        fn_ptr.push_back(fn_idx.size());
    }
    auto fn = std::make_shared<CompressedDataStorage<int>>(
        num_nodes, num_faces, fn_ptr, fn_idx, std::vector<int>(fn_idx.size(), 1), true);

    // cell_faces storage: rows are faces, columns are cells.
    std::vector<std::vector<int>> cells_of_face(num_faces);
    for (int c = 0; c < num_cells; ++c)
    {
        for (int f : cell_faces[c])
        {
            cells_of_face[f].push_back(c);
        }
    }
    std::vector<int> cf_ptr{0}, cf_idx, cf_val;
    for (int f = 0; f < num_faces; ++f)
    {
        for (size_t k = 0; k < cells_of_face[f].size(); ++k)
        {
            cf_idx.push_back(cells_of_face[f][k]);
            cf_val.push_back(k == 0 ? 1 : -1);
        }
        cf_ptr.push_back(cf_idx.size());
    }
    auto cf = std::make_shared<CompressedDataStorage<int>>(num_faces, num_cells, cf_ptr, cf_idx,
                                                           cf_val, true);

    auto grid = std::make_unique<Grid>(dim, std::move(nodes), cf, fn);
    grid->compute_geometry();
    return grid;
}

void expect_vec_near(const Vec& actual, const Vec& expected, double tol = TOL)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i)
    {
        EXPECT_NEAR(actual[i], expected[i], tol) << "component " << i;
    }
}

void expect_face(const Grid& g, int face, double area, const Vec& normal, const Vec& center,
                 double tol = TOL)
{
    SCOPED_TRACE("face " + std::to_string(face));
    EXPECT_NEAR(g.face_area(face), area, tol);
    expect_vec_near(g.face_normal(face), normal, tol);
    expect_vec_near(g.face_center(face), center, tol);
}

Vec mat_vec(const std::array<std::array<double, 3>, 3>& m, const Vec& v)
{
    Vec out(3, 0.0);
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            out[i] += m[i][j] * v[j];
        }
    }
    return out;
}

Vec cross(const Vec& a, const Vec& b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

Vec scaled(const Vec& v, double s)
{
    Vec out(v);
    for (auto& x : out) x *= s;
    return out;
}

double norm(const Vec& v)
{
    double s = 0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

// Hexahedron with the nodes x(i, j, k), i, j, k in {0, 1}, numbered i + 2 j + 4 k. The
// faces are x0, x1, y0, y1, z0, z1.
std::unique_ptr<Grid> build_hexahedron(const std::array<Vec, 8>& x)
{
    const std::vector<std::vector<int>> faces = {{0, 2, 4, 6}, {1, 3, 5, 7}, {0, 1, 4, 5},
                                                 {2, 3, 6, 7}, {0, 1, 2, 3}, {4, 5, 6, 7}};
    return build_grid(3, std::vector<Vec>(x.begin(), x.end()), faces, {{0, 1, 2, 3, 4, 5}});
}

// Mean of the nodes of a face of a hexahedron grid, for faces that are parallelograms.
Vec mean_of(const std::array<Vec, 8>& x, const std::vector<int>& idx)
{
    Vec m(3, 0.0);
    for (int i : idx)
        for (int d = 0; d < 3; ++d) m[d] += x[i][d] / idx.size();
    return m;
}

// Unit cube with the nodes mapped by the matrix `m`.
std::array<Vec, 8> mapped_unit_cube(const std::array<std::array<double, 3>, 3>& m)
{
    std::array<Vec, 8> x;
    for (int n = 0; n < 8; ++n)
    {
        x[n] = mat_vec(m, {double(n % 2), double((n / 2) % 2), double(n / 4)});
    }
    return x;
}

// Check the faces of a mapped unit cube. The edge vectors are the columns of m; the
// outward normal of the face of a pair of edges (a, b) at the far side is a x b, with
// the sign flipped at the near side, and the area is |a x b|.
void expect_parallelepiped_faces(const Grid& g, const std::array<std::array<double, 3>, 3>& m)
{
    const auto x = mapped_unit_cube(m);
    Vec a[3];
    for (int j = 0; j < 3; ++j) a[j] = {m[0][j], m[1][j], m[2][j]};
    const std::vector<std::vector<int>> face_nodes = {{0, 2, 4, 6}, {1, 3, 5, 7}, {0, 1, 4, 5},
                                                      {2, 3, 6, 7}, {0, 1, 2, 3}, {4, 5, 6, 7}};
    // Face pairs: x faces span (y, z), y faces (z, x), z faces (x, y).
    for (int d = 0; d < 3; ++d)
    {
        const Vec n = cross(a[(d + 1) % 3], a[(d + 2) % 3]);
        for (int side = 0; side < 2; ++side)
        {
            const int f = 2 * d + side;
            expect_face(g, f, norm(n), scaled(n, side == 0 ? -1.0 : 1.0),
                        mean_of(x, face_nodes[f]));
        }
    }
}

const std::array<std::array<double, 3>, 3> SHEAR = {
    {{1.0, 0.3, 0.1}, {0.0, 1.2, 0.2}, {0.1, 0.0, 0.9}}};

// Rotation by `angle` about the axis (1, 2, 3) (Rodrigues' formula).
std::array<std::array<double, 3>, 3> rotation_about_general_axis(double angle)
{
    const double n = std::sqrt(14.0);
    const double ux = 1 / n, uy = 2 / n, uz = 3 / n;
    const double c = std::cos(angle), s = std::sin(angle), t = 1 - c;
    return {{{t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy},
             {t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux},
             {t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c}}};
}

double determinant(const std::array<std::array<double, 3>, 3>& m)
{
    return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
           m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
           m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}

// Tetrahedron with one vertex at the origin and the others on the axes.
std::unique_ptr<Grid> build_unit_tetrahedron()
{
    std::vector<Vec> nodes = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    return build_grid(3, nodes, {{0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}}, {{0, 1, 2, 3}});
}

// Hexahedron [0, 1]^3 with the z coordinate scaled by 1 + x / 2: the top face is tilted,
// the faces at y = 0 and y = 1 are trapezoids. All faces are planar.
std::array<Vec, 8> tilted_top_nodes()
{
    std::array<Vec, 8> x = mapped_unit_cube({{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}});
    for (auto& p : x) p[2] *= 1 + 0.5 * p[0];
    return x;
}

// Two triangular prisms on top of each other, between z = 0, 1 and 2. Node t + 3 l is node
// t of the triangle (0, 0), (1, 0), (0, 1) in layer l. Faces 0-2 are the triangles at
// z = 0, 1, 2; faces 3-5 are the sides of the lower prism, 6-8 those of the upper.
std::unique_ptr<Grid> build_two_prisms()
{
    std::vector<Vec> nodes;
    for (int l = 0; l < 3; ++l)
        for (const Vec& t : {Vec{0, 0}, Vec{1, 0}, Vec{0, 1}})
            nodes.push_back({t[0], t[1], double(l)});
    std::vector<std::vector<int>> faces = {{0, 1, 2}, {3, 4, 5}, {6, 7, 8}};
    for (int l = 0; l < 2; ++l)
    {
        faces.push_back({3 * l + 0, 3 * l + 1, 3 * l + 3, 3 * l + 4});  // y = 0
        faces.push_back({3 * l + 1, 3 * l + 2, 3 * l + 4, 3 * l + 5});  // x + y = 1
        faces.push_back({3 * l + 0, 3 * l + 2, 3 * l + 3, 3 * l + 5});  // x = 0
    }
    return build_grid(3, nodes, faces, {{0, 1, 3, 4, 5}, {1, 2, 6, 7, 8}});
}

// Quadrilateral (0, 0), (2, 0), (1, 1), (0, 1): not a parallelogram.
std::unique_ptr<Grid> build_trapezoid()
{
    std::vector<Vec> nodes = {{0, 0}, {2, 0}, {1, 1}, {0, 1}};
    return build_grid(2, nodes, {{0, 1}, {1, 2}, {2, 3}, {3, 0}}, {{0, 1, 2, 3}});
}
}  // namespace

TEST(GridGeometry3d, TetrahedronFacesHaveNormalsOfMagnitudeArea)
{
    const auto g = build_unit_tetrahedron();
    const double h = std::sqrt(3.0) / 2;
    expect_face(*g, 0, 0.5, {0, 0, -0.5}, {1.0 / 3, 1.0 / 3, 0});
    expect_face(*g, 1, 0.5, {0, -0.5, 0}, {1.0 / 3, 0, 1.0 / 3});
    expect_face(*g, 2, 0.5, {-0.5, 0, 0}, {0, 1.0 / 3, 1.0 / 3});
    expect_face(*g, 3, h, {0.5, 0.5, 0.5}, {1.0 / 3, 1.0 / 3, 1.0 / 3});
    EXPECT_NEAR(g->cell_volume(0), 1.0 / 6, TOL);
}

TEST(GridGeometry3d, RotatedUnitCubeHasUnitAreasAndRotatedAxesAsNormals)
{
    const auto rot = rotation_about_general_axis(0.7);
    const auto g = build_hexahedron(mapped_unit_cube(rot));
    expect_parallelepiped_faces(*g, rot);
    for (int f = 0; f < 6; ++f) EXPECT_NEAR(g->face_area(f), 1.0, TOL);
    EXPECT_NEAR(g->cell_volume(0), 1.0, TOL);
}

TEST(GridGeometry3d, ShearedParallelepipedFaces)
{
    const auto g = build_hexahedron(mapped_unit_cube(SHEAR));
    expect_parallelepiped_faces(*g, SHEAR);
    EXPECT_NEAR(g->cell_volume(0), determinant(SHEAR), TOL);
}

TEST(GridGeometry3d, TiltedTopHexahedronFaces)
{
    const auto g = build_hexahedron(tilted_top_nodes());
    expect_face(*g, 0, 1.0, {-1, 0, 0}, {0, 0.5, 0.5});
    expect_face(*g, 1, 1.5, {1.5, 0, 0}, {1, 0.5, 0.75});
    // Trapezoids: the centre is the area-weighted centroid, not the mean of the nodes.
    expect_face(*g, 2, 1.25, {0, -1.25, 0}, {8.0 / 15, 0, 19.0 / 30});
    expect_face(*g, 3, 1.25, {0, 1.25, 0}, {8.0 / 15, 1, 19.0 / 30});
    expect_face(*g, 4, 1.0, {0, 0, -1}, {0.5, 0.5, 0});
    expect_face(*g, 5, std::sqrt(1.25), {-0.5, 0, 1}, {0.5, 0.5, 1.25});
    EXPECT_NEAR(g->cell_volume(0), 1.25, TOL);
}

TEST(GridGeometry3d, PrismsHaveTriangularAndQuadrilateralFaces)
{
    const auto g = build_two_prisms();
    const double s = std::sqrt(2.0);
    expect_face(*g, 0, 0.5, {0, 0, -0.5}, {1.0 / 3, 1.0 / 3, 0});
    expect_face(*g, 1, 0.5, {0, 0, 0.5}, {1.0 / 3, 1.0 / 3, 1});  // out of the lower cell
    expect_face(*g, 2, 0.5, {0, 0, 0.5}, {1.0 / 3, 1.0 / 3, 2});
    for (int l = 0; l < 2; ++l)
    {
        const double z = l + 0.5;
        expect_face(*g, 3 + 3 * l, 1.0, {0, -1, 0}, {0.5, 0, z});
        expect_face(*g, 4 + 3 * l, s, {1, 1, 0}, {0.5, 0.5, z});
        expect_face(*g, 5 + 3 * l, 1.0, {-1, 0, 0}, {0, 0.5, z});
    }
    EXPECT_NEAR(g->cell_volume(0), 0.5, TOL);
    EXPECT_NEAR(g->cell_volume(1), 0.5, TOL);
}

TEST(GridGeometry2d, TrapezoidFacesAndArea)
{
    const auto g = build_trapezoid();
    const double s = std::sqrt(2.0);
    expect_face(*g, 0, 2.0, {0, -2}, {1, 0});
    expect_face(*g, 1, s, {1, 1}, {1.5, 0.5});
    expect_face(*g, 2, 1.0, {0, 1}, {0.5, 1});
    expect_face(*g, 3, 1.0, {-1, 0}, {0, 0.5});
    EXPECT_NEAR(g->cell_volume(0), 1.5, TOL);
}

TEST(GridGeometry2d, TrapezoidCentroidIsNotTheMeanOfTheFaceCenters)
{
    // The centroid of the quadrilateral (0, 0), (2, 0), (1, 1), (0, 1) is (7/9, 4/9): a
    // unit square with centroid (1/2, 1/2) and a triangle with centroid (4/3, 1/3), of areas
    // 1 and 1/2. The mean of the face centers is (3/4, 1/2).
    const auto g = build_trapezoid();
    expect_vec_near(g->cell_center(0), {7.0 / 9, 4.0 / 9});
}

TEST(GridGeometry3d, TetrahedronCentroidIsTheMeanOfTheVertices)
{
    const auto g = build_unit_tetrahedron();
    expect_vec_near(g->cell_center(0), {0.25, 0.25, 0.25});
}

TEST(GridGeometry3d, TiltedTopHexahedronCentroidAndVolume)
{
    // Integrals over [0, 1]^2 x [0, 1 + x / 2]: volume 5/4, first moments of x, y and z
    // are 2/3, 5/8 and 19/24, so the centroid is (8/15, 1/2, 19/30). The mean of the face
    // centers is (0.5, 0.5, 0.625).
    const auto g = build_hexahedron(tilted_top_nodes());
    expect_vec_near(g->cell_center(0), {8.0 / 15, 0.5, 19.0 / 30});
    EXPECT_NEAR(g->cell_volume(0), 1.25, TOL);
}

TEST(GridGeometry3d, PrismCentroidsAreTheMeanOfTheVertices)
{
    const auto g = build_two_prisms();
    expect_vec_near(g->cell_center(0), {1.0 / 3, 1.0 / 3, 0.5});
    expect_vec_near(g->cell_center(1), {1.0 / 3, 1.0 / 3, 1.5});
}

TEST(GridGeometry3d, ShearedAndRotatedCubesHaveTheCenterOfTheCube)
{
    const auto rot = rotation_about_general_axis(0.7);
    for (const auto& m : {rot, SHEAR})
    {
        const auto g = build_hexahedron(mapped_unit_cube(m));
        expect_vec_near(g->cell_center(0), mat_vec(m, {0.5, 0.5, 0.5}));
    }
}

TEST(GridGeometry1d, FacesAreUnitPointsAndCellsAreIntervals)
{
    const auto g = Grid::create_cartesian_grid(1, {4}, {2.0});
    g->compute_geometry();
    for (int f = 0; f < g->num_faces(); ++f)
    {
        EXPECT_DOUBLE_EQ(g->face_area(f), 1.0);
        EXPECT_DOUBLE_EQ(std::abs(g->face_normal(f)[0]), 1.0);
        EXPECT_DOUBLE_EQ(g->face_center(f)[0], 0.5 * f);
    }
    for (int c = 0; c < g->num_cells(); ++c)
    {
        EXPECT_DOUBLE_EQ(g->cell_volume(c), 0.5);
        EXPECT_DOUBLE_EQ(g->cell_center(c)[0], 0.5 * c + 0.25);
        // The normal points out of the cell for faces with positive sign.
        for (int f : g->faces_of_cell(c))
        {
            const double outward = g->face_center(f)[0] > g->cell_center(c)[0] ? 1.0 : -1.0;
            EXPECT_EQ(g->face_normal(f)[0] * g->sign_of_face_cell(f, c), outward);
        }
    }
}
