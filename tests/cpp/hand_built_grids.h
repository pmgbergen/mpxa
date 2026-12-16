// Grids built by hand from nodes, the nodes of each face and the faces of each cell,
// shared by the tests that need grids with mixed face types or non-axis-aligned geometry.
#pragma once

#include <cmath>
#include <memory>
#include <vector>

#include "../../include/compressed_storage.h"
#include "../../include/grid.h"

namespace test_grids
{
using Vec = std::vector<double>;

// Build a grid. `face_nodes[f]` lists the nodes of face f (in any order, as the grid does
// not keep an order), `cell_faces[c]` the faces of cell c. The first cell of a face gets
// sign +1 and the second -1, so that the normal of a face points out of its first cell.
inline std::unique_ptr<Grid> build_grid(int dim, std::vector<Vec> nodes,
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

// Two triangular prisms on top of each other, between z = 0, 1 and 2. Node t + 3 l is node
// t of the triangle (0, 0), (1, 0), (0, 1) in layer l. Faces 0-2 are the triangles at
// z = 0, 1, 2; faces 3-5 are the sides of the lower prism, 6-8 those of the upper.
inline std::unique_ptr<Grid> build_two_prisms()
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

// A grid with the topology of `cart` and the given nodes; the geometry is computed by mpxa.
inline std::unique_ptr<Grid> with_moved_nodes(const Grid& cart, std::vector<Vec> nodes)
{
    const auto& cf = cart.cell_faces();
    const auto& fn = cart.face_nodes();
    auto cell_faces = std::make_shared<CompressedDataStorage<int>>(
        cf.num_rows(), cf.num_cols(), cf.row_ptr(), cf.col_idx(), cf.data(), true);
    auto face_nodes = std::make_shared<CompressedDataStorage<int>>(
        fn.num_rows(), fn.num_cols(), fn.row_ptr(), fn.col_idx(), fn.data(), true);
    auto grid = std::make_unique<Grid>(cart.dim(), std::move(nodes), cell_faces, face_nodes);
    grid->compute_geometry();
    return grid;
}

// Tensor-product grid with the topology of a Cartesian grid on the unit square or cube,
// stretched by a different smooth monotone map in each direction. Its faces are
// axis-aligned and the cell centres lie on the lines between neighbours (face-orthogonal,
// Definition 2.3), with cells of different sizes.
inline std::unique_ptr<Grid> stretched_cartesian(const std::vector<int>& n)
{
    const int nd = n.size();
    auto cart = Grid::create_cartesian_grid(nd, n, std::vector<double>(nd, 1.0));
    auto nodes = cart->nodes();
    const double amplitude[3] = {0.15, 0.10, 0.12};
    for (auto& node : nodes)
        for (int d = 0; d < nd; ++d) node[d] += amplitude[d] * std::sin(M_PI * node[d]);
    return with_moved_nodes(*cart, std::move(nodes));
}

// The stretched Cartesian grid rotated by 30 degrees (in 2d) or by 30 degrees about the axis
// (1, 2, 3) (in 3d): face normals oblique to every coordinate axis, face-orthogonal as before.
inline std::unique_ptr<Grid> rotated_stretched_cartesian(const std::vector<int>& n)
{
    const int nd = n.size();
    auto cart = Grid::create_cartesian_grid(nd, n, std::vector<double>(nd, 1.0));
    auto nodes = cart->nodes();
    const double amplitude[3] = {0.15, 0.10, 0.12};
    for (auto& node : nodes)
        for (int d = 0; d < nd; ++d) node[d] += amplitude[d] * std::sin(M_PI * node[d]);
    // Rodrigues' formula: R = I + sin(a) K + (1 - cos(a)) K^2, K the cross product matrix.
    const double angle = M_PI / 6;
    double axis[3] = {0, 0, 1};
    if (nd == 3)
    {
        const double norm = std::sqrt(14.0);
        axis[0] = 1 / norm;
        axis[1] = 2 / norm;
        axis[2] = 3 / norm;
    }
    const double K[3][3] = {{0, -axis[2], axis[1]}, {axis[2], 0, -axis[0]}, {-axis[1], axis[0], 0}};
    double R[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
        {
            double k2 = 0;
            for (int l = 0; l < 3; ++l) k2 += K[i][l] * K[l][j];
            R[i][j] = (i == j ? 1.0 : 0.0) + std::sin(angle) * K[i][j] + (1 - std::cos(angle)) * k2;
        }
    for (auto& node : nodes)
    {
        const double x[3] = {node[0], node[1], nd == 3 ? node[2] : 0.0};
        for (int i = 0; i < nd; ++i) node[i] = R[i][0] * x[0] + R[i][1] * x[1] + R[i][2] * x[2];
    }
    return with_moved_nodes(*cart, std::move(nodes));
}

// Hexahedral grid on the unit cube with n cells per direction whose interior nodes are
// moved by a smooth field, so that the internal faces are non-planar quadrilaterals:
//   x_d += a h sin(2 pi (c_d1 x_1 + c_d2 x_2 + c_d3 x_3) + phi_d),  h = 1 / n, a = 0.2,
// with fixed constants c, phi that are not symmetric in the coordinates. Nodes with a
// coordinate equal to 0 or 1 stay, so the boundary is the unit cube. The field is a
// formula, not random numbers, so the grid is the same on every platform.
inline std::unique_ptr<Grid> perturbed_hexahedra(int n)
{
    auto cart = Grid::create_cartesian_grid(3, {n, n, n}, {1.0, 1.0, 1.0});
    const double h = 1.0 / n;
    const double amplitude = 0.2;
    const double c[3][3] = {{1.0, 2.0, 1.0}, {2.0, 1.0, 3.0}, {1.0, 3.0, 2.0}};
    const double phi[3] = {0.3, 1.1, 2.0};
    auto nodes = cart->nodes();
    const double tol = 1e-12;
    for (auto& node : nodes)
    {
        bool interior = true;
        for (int d = 0; d < 3; ++d) interior = interior && node[d] > tol && node[d] < 1.0 - tol;
        if (!interior) continue;
        const Vec x = node;
        for (int d = 0; d < 3; ++d)
        {
            const double arg = c[d][0] * x[0] + c[d][1] * x[1] + c[d][2] * x[2];
            node[d] += amplitude * h * std::sin(2.0 * M_PI * arg + phi[d]);
        }
    }
    return with_moved_nodes(*cart, std::move(nodes));
}

}  // namespace test_grids
