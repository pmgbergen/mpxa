#include "../include/grid.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>

Grid::Grid(const int dim, std::vector<std::vector<double>> nodes,
           std::shared_ptr<CompressedDataStorage<int>> cell_faces,
           std::shared_ptr<CompressedDataStorage<int>> face_nodes)
    : m_dim(dim),
      m_nodes(std::move(nodes)),
      m_cell_faces(std::move(cell_faces)),
      m_face_nodes(std::move(face_nodes))
{
    m_num_nodes = m_face_nodes->num_rows();
    m_num_faces = m_face_nodes->num_cols();
    m_num_cells = m_cell_faces->num_cols();
    m_cell_volumes.resize(m_num_cells);
    m_face_areas.resize(m_num_faces);
    m_face_normals.resize(m_num_faces, std::vector<double>(m_dim));
    m_face_centers.resize(m_num_faces, std::vector<double>(m_dim));
    m_cell_centers.resize(m_num_cells, std::vector<double>(m_dim));
}

const std::vector<int> Grid::boundary_faces() const
{
    std::vector<int> boundary_faces_list;

    for (int face = 0; face < m_num_faces; ++face)
    {
        if (m_cell_faces->cols_in_row(face).size() == 1)
        {
            boundary_faces_list.push_back(face);
        }
    }
    return boundary_faces_list;
}

int Grid::dim() const
{
    return m_dim;
}

// Getters for topological data
int Grid::num_nodes() const
{
    return m_num_nodes;
}
int Grid::num_cells() const
{
    return m_num_cells;
}
int Grid::num_faces() const
{
    return m_num_faces;
}

const CompressedDataStorage<int>& Grid::face_nodes() const
{
    return *m_face_nodes;
}

const CompressedDataStorage<int>& Grid::cell_faces() const
{
    return *m_cell_faces;
}

const std::span<const int> Grid::faces_of_node(const int node) const
{
    return m_face_nodes->cols_in_row(node);
}

const std::vector<int> Grid::nodes_of_face(const int face) const
{
    return m_face_nodes->rows_in_col(face);
}

const std::span<const int> Grid::cells_of_face(const int face) const
{
    return m_cell_faces->cols_in_row(face);
}

const std::vector<int> Grid::faces_of_cell(const int cell) const
{
    return m_cell_faces->rows_in_col(cell);
}

int Grid::sign_of_face_cell(const int face, const int cell) const
{
    return m_cell_faces->value(face, cell);
}

int Grid::num_nodes_of_face(const int face) const
{
    return m_face_nodes->rows_in_col(face).size();
}

// Getters for geometric data
const std::vector<std::vector<double>>& Grid::nodes() const
{
    return m_nodes;
}
const std::vector<std::vector<double>>& Grid::cell_centers() const
{
    return m_cell_centers;
}
const std::vector<double>& Grid::cell_volumes() const
{
    return m_cell_volumes;
}
const std::vector<double>& Grid::face_areas() const
{
    return m_face_areas;
}
const std::vector<std::vector<double>>& Grid::face_normals() const
{
    return m_face_normals;
}
const std::vector<std::vector<double>>& Grid::face_centers() const
{
    return m_face_centers;
}
// Getters for individual elements
const std::vector<double>& Grid::cell_center(int cell) const
{
    return m_cell_centers[cell];
}
const double& Grid::cell_volume(int cell) const
{
    return m_cell_volumes[cell];
}
const double& Grid::face_area(int face) const
{
    return m_face_areas[face];
}
const std::vector<double>& Grid::face_normal(int face) const
{
    return m_face_normals[face];
}
const std::vector<double>& Grid::face_center(int face) const
{
    return m_face_centers[face];
}
// Setters for the geometry data, in case these are computed externally.
void Grid::set_cell_volumes(const std::vector<double>& cell_volumes)
{
    m_cell_volumes = cell_volumes;
}
void Grid::set_face_areas(const std::vector<double>& face_areas)
{
    m_face_areas = face_areas;
}
void Grid::set_face_normals(const std::vector<std::vector<double>>& face_normals)
{
    m_face_normals = face_normals;
}
void Grid::set_face_centers(const std::vector<std::vector<double>>& face_centers)
{
    m_face_centers = face_centers;
}
void Grid::set_cell_centers(const std::vector<std::vector<double>>& cell_centers)
{
    m_cell_centers = cell_centers;
}

void Grid::compute_geometry()
{
    compute_face_geometry();
    compute_cell_geometry();
    fix_normal_orientations();
}

namespace
{
using Point = std::array<double, 3>;

Point difference(const Point& a, const Point& b)
{
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

Point cross_product(const Point& a, const Point& b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

double dot_product(const Point& a, const Point& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Sort the points of a planar convex polygon into cyclic order around their mean. The
// grid stores the nodes of a face by increasing node index, which is not the order along
// the boundary of the face. The angle of each point is measured around the mean `m`, in a
// plane spanned by the direction to the first point and the direction to the point that
// gives the best conditioned normal.
void sort_cyclically(std::vector<Point>& points, const Point& m)
{
    const Point first = difference(points[0], m);
    Point plane_normal{0, 0, 0};
    double best = 0.0;
    for (const auto& p : points)
    {
        const Point n = cross_product(first, difference(p, m));
        const double len = dot_product(n, n);
        if (len > best)
        {
            best = len;
            plane_normal = n;
        }
    }
    const Point e2 = cross_product(plane_normal, first);
    std::vector<std::pair<double, int>> angle(points.size());
    for (size_t i = 0; i < points.size(); ++i)
    {
        const Point v = difference(points[i], m);
        angle[i] = {std::atan2(dot_product(v, e2) / std::sqrt(best), dot_product(v, first)),
                    static_cast<int>(i)};
    }
    std::sort(angle.begin(), angle.end());
    std::vector<Point> sorted(points.size());
    for (size_t i = 0; i < points.size(); ++i)
    {
        sorted[i] = points[angle[i].second];
    }
    points = std::move(sorted);
}
}  // namespace

void Grid::compute_face_geometry()
{
    // Loop over all faces, get the nodes of the face, compute the face center, area and
    // normal from the node coordinates. The loop does not work very well with the storage
    // format for node-face relation (which is a mapping from nodes to faces), but it will
    // have to do for now.
    for (int i{0}; i < num_faces(); ++i)
    {
        const std::vector<int> loc_nodes = nodes_of_face(i);
        const int num_nodes = loc_nodes.size();

        if (m_dim == 1)
        {
            // A face is a point: unit area, and the normal is the direction of the line.
            m_face_centers[i][0] = m_nodes[loc_nodes[0]][0];
            m_face_areas[i] = 1.0;
            m_face_normals[i][0] = 1.0;
        }
        else if (m_dim == 2)
        {
            // A face is a segment: the center is the midpoint, the normal is the tangent
            // rotated a quarter turn.
            for (int j{0}; j < m_dim; ++j)
            {
                m_face_centers[i][j] = 0.5 * (m_nodes[loc_nodes[0]][j] + m_nodes[loc_nodes[1]][j]);
            }
            const double dx = m_nodes[loc_nodes[1]][0] - m_nodes[loc_nodes[0]][0];
            const double dy = m_nodes[loc_nodes[1]][1] - m_nodes[loc_nodes[0]][1];
            m_face_areas[i] = std::sqrt(dx * dx + dy * dy);
            m_face_normals[i][0] = dy;
            m_face_normals[i][1] = -dx;
        }
        else  // m_dim == 3
        {
            compute_polygon_face_geometry(i, loc_nodes);
        }
    }
}

// Geometry of a planar convex polygon in 3d. The polygon is split into one triangle per
// edge, with the mean of the nodes as the third vertex; this is how PorePy computes it
// (Grid._compute_geometry_3d). For the triangle of the edge (a, b) with the mean m:
//   normal   = (b - a) x (m - a) / 2   (length = area of the triangle),
//   centroid = (a + b + m) / 3.
// The face normal is the sum of the normals, which has length equal to the face area for a
// planar face, and the face center is the average of the centroids weighted by area.
// Planarity and convexity are assumed and not checked: for a non-planar polygon the result
// is not meaningful.
void Grid::compute_polygon_face_geometry(const int face, const std::vector<int>& loc_nodes)
{
    std::vector<Point> points(loc_nodes.size());
    Point mean{0, 0, 0};
    for (size_t k{0}; k < loc_nodes.size(); ++k)
    {
        for (int j{0}; j < 3; ++j)
        {
            points[k][j] = m_nodes[loc_nodes[k]][j];
            mean[j] += points[k][j] / loc_nodes.size();
        }
    }
    // The orientation of the sum of the sub-triangle normals needs the cyclic order. Any
    // order gives the same result for a triangle.
    if (points.size() > 3)
    {
        sort_cyclically(points, mean);
    }

    Point normal{0, 0, 0}, center{0, 0, 0};
    double area = 0.0;
    for (size_t k{0}; k < points.size(); ++k)
    {
        const Point& a = points[k];
        const Point& b = points[(k + 1) % points.size()];
        const Point sub_normal = cross_product(difference(b, a), difference(mean, a));
        const double sub_area = 0.5 * std::sqrt(dot_product(sub_normal, sub_normal));
        area += sub_area;
        for (int j{0}; j < 3; ++j)
        {
            normal[j] += 0.5 * sub_normal[j];
            center[j] += sub_area * (a[j] + b[j] + mean[j]) / 3.0;
        }
    }
    m_face_areas[face] = area;
    for (int j{0}; j < 3; ++j)
    {
        m_face_normals[face][j] = normal[j];
        m_face_centers[face][j] = center[j] / area;
    }
}

// Cell volume and centroid by a decomposition into pyramids, one per face, with the mean
// of the face centers `c` as apex; this is the decomposition PorePy uses
// (Grid._compute_geometry_2d and _3d). In d dimensions, for a face with center x_f and
// normal n_f (length = face area):
//   volume   V_f = |(x_f - c) . n_f| / d    (base area times height, divided by d),
//   centroid     = c + d / (d + 1) (x_f - c),
// and the cell volume and centroid are the sum of V_f and the V_f-weighted average of the
// centroids. For d = 1, 2, 3 the pyramid is an interval, a triangle and a tetrahedron-like
// pyramid. The apex must be inside the cell, which holds for convex cells with planar
// faces. Requires the face centers and normals, whose orientation does not matter here.
void Grid::compute_cell_geometry()
{
    const double d = m_dim;
    for (int i{0}; i < m_num_cells; ++i)
    {
        const std::vector<int> loc_faces = faces_of_cell(i);
        const int num_faces = loc_faces.size();

        std::array<double, 3> apex{0, 0, 0};
        for (const int f : loc_faces)
        {
            for (int j{0}; j < m_dim; ++j)
            {
                apex[j] += m_face_centers[f][j] / num_faces;
            }
        }

        double volume = 0.0;
        std::array<double, 3> moment{0, 0, 0};
        for (const int f : loc_faces)
        {
            double height_times_area = 0.0;
            for (int j{0}; j < m_dim; ++j)
            {
                height_times_area += (m_face_centers[f][j] - apex[j]) * m_face_normals[f][j];
            }
            const double pyramid_volume = std::abs(height_times_area) / d;
            volume += pyramid_volume;
            for (int j{0}; j < m_dim; ++j)
            {
                moment[j] +=
                    pyramid_volume * (apex[j] + d / (d + 1) * (m_face_centers[f][j] - apex[j]));
            }
        }

        m_cell_volumes[i] = volume;
        m_cell_centers[i].assign(m_dim, 0.0);
        for (int j{0}; j < m_dim; ++j)
        {
            m_cell_centers[i][j] = moment[j] / volume;
        }
    }
}

void Grid::fix_normal_orientations()
{
    // Ensure that each face normal points away from the cell for which sign_of_face_cell > 0.
    // Requires cell centers to already be computed.
    for (int i{0}; i < m_num_faces; ++i)
    {
        const auto loc_cells = cells_of_face(i);

        double dot_prod = 0.0;
        for (int j{0}; j < m_dim; ++j)
        {
            const double face_to_cell = m_face_centers[i][j] - m_cell_centers[loc_cells[0]][j];
            dot_prod += face_to_cell * m_face_normals[i][j];
        }

        if ((sign_of_face_cell(i, loc_cells[0]) < 0 && dot_prod > 0) ||
            (sign_of_face_cell(i, loc_cells[0]) > 0 && dot_prod < 0))
        {
            for (int j{0}; j < m_dim; ++j)
            {
                m_face_normals[i][j] *= -1;
            }
        }
    }
}

// Cartesian grid creation

static std::unique_ptr<Grid> construct_grid_1d(const int num_cells, const double length)
{
    // NOTE: This function is not tested, so should be used with caution.
    const int num_nodes = num_cells + 1;
    const int dim = 1;
    const double dx = length / num_cells;
    std::vector<std::vector<double>> nodes(num_nodes, std::vector<double>(dim));

    // Filling in nodes.
    for (int i = 0; i < num_nodes; ++i)
    {
        nodes[i][0] = dx * i;
    }

    // Constructing face - cells mapping. shape=(num_faces, num_cells)
    std::vector<int> face_cells_row_ptr(num_nodes + 1);
    std::vector<int> face_cells_col_idx;
    std::vector<int> face_cells_sign_vector;
    face_cells_col_idx.reserve((num_nodes - 1) * 2);
    face_cells_sign_vector.reserve((num_nodes - 1) * 2);
    for (int i = 0; i < num_nodes; ++i)
    {
        face_cells_row_ptr[i + 1] = face_cells_row_ptr[i];
        // Add left cell
        if (i != 0)
        {
            face_cells_col_idx.push_back(i - 1);
            face_cells_row_ptr[i + 1] += 1;
            face_cells_sign_vector.push_back(1);
        }
        // Add right cell
        if (i != (num_nodes - 1))
        {
            face_cells_col_idx.push_back(i);
            face_cells_row_ptr[i + 1] += 1;
            face_cells_sign_vector.push_back(-1);
        }
    }

    auto face_cells = std::make_shared<CompressedDataStorage<int>>(
        num_nodes, num_cells, std::move(face_cells_row_ptr), std::move(face_cells_col_idx),
        std::move(face_cells_sign_vector));

    // Constructing face - nodes mapping (identity). shape=(num_nodes, num_faces)
    std::vector<int> face_nodes_row_ptr(num_nodes + 1);
    std::vector<int> face_nodes_col_idx(num_nodes);
    std::vector<int> face_nodes_values(num_nodes, 1);
    std::iota(face_nodes_row_ptr.begin(), face_nodes_row_ptr.end(), 0);
    std::iota(face_nodes_col_idx.begin(), face_nodes_col_idx.end(), 0);
    auto face_nodes = std::make_shared<CompressedDataStorage<int>>(
        num_nodes, num_nodes, std::move(face_nodes_row_ptr), std::move(face_nodes_col_idx),
        std::move(face_nodes_values));

    return std::make_unique<Grid>(1, std::move(nodes), face_cells, face_nodes);
}

std::unique_ptr<Grid> Grid::create_cartesian_grid(const int dim, const std::vector<int> num_cells,
                                                  const std::vector<double> lengths)
{
    if (dim == 1)
    {
        return construct_grid_1d(num_cells[0], lengths[0]);
    }

    // Dim should be 2 or 3
    if (dim < 2 || dim > 3)
    {
        throw std::invalid_argument("Invalid dimension: dim must be 2 or 3.");
    }
    if (dim != num_cells.size())
    {
        throw std::invalid_argument("num_cells dimensions must correspond to 'dim'.");
    }
    // Create node coordinates along each dimension
    std::vector<double> x(num_cells[0] + 1);
    std::vector<double> y(num_cells[1] + 1);
    std::vector<double> z =
        dim == 3 ? std::vector<double>(num_cells[2] + 1) : std::vector<double>();

    double dx = lengths[0] / num_cells[0];
    double dy = lengths[1] / num_cells[1];
    double dz = dim == 3 ? lengths[2] / num_cells[2] : 0.0;

    for (int i = 0; i < num_cells[0] + 1; ++i)
    {
        x[i] = i * dx;
    }
    for (int i = 0; i < num_cells[1] + 1; ++i)
    {
        y[i] = i * dy;
    }

    if (dim == 3)
    {
        for (int i = 0; i < num_cells[2] + 1; ++i)
        {
            z[i] = i * dz;
        }
    }

    // Bookkeeping: First the total number of nodes..
    int num_nodes = (num_cells[0] + 1) * (num_cells[1] + 1);
    if (dim == 3)
    {
        num_nodes *= (num_cells[2] + 1);
    }
    // ..then the number of nodes along each dimension.
    std::vector<int> num_nodes_per_dim(3);
    num_nodes_per_dim[0] = num_cells[0] + 1;
    num_nodes_per_dim[1] = num_cells[1] + 1;
    // Set the number of nodes in the z-direction to 1 if dim is 2. The nodes will be 2d
    // if dim==2, but this allows for a unified implementation.
    num_nodes_per_dim[2] = dim == 3 ? num_cells[2] + 1 : 1;

    // The faces will be ordered as follows: First the faces along the x-direction, then
    // the faces along the y-direction. In 3d, the faces along the z-direction will be
    // last.

    // The number of faces along the x and y directions. This is true for 2d, for 3d,
    // the number is adjusted below.
    int num_faces_x = (num_cells[0] + 1) * num_cells[1];
    int num_faces_y = num_cells[0] * (num_cells[1] + 1);
    // In 3d, we also need to count the number of x- and y-faces in a single xy-layer.
    const int num_faces_x_per_xy_layer = num_faces_x;
    const int num_faces_y_per_xy_layer = num_faces_y;

    // Total number of faces in 2d; 3d adjustment is done below.
    int tot_num_faces;
    if (dim == 2)
    {
        tot_num_faces = num_faces_x + num_faces_y;
    }

    if (dim == 3)
    {
        num_faces_x *= num_cells[2];
        num_faces_y *= num_cells[2];
        const int num_faces_z = num_cells[0] * num_cells[1] * (num_cells[2] + 1);
        tot_num_faces = num_faces_x + num_faces_y + num_faces_z;
    }

    // Data structures for node coordinates and face nodes.
    // Define node coordinates as a num_nodes x dim array.
    std::vector<std::vector<double>> nodes(num_nodes, std::vector<double>(dim));
    // We will eventually create a compressed row data storage for the face nodes.
    // However, for convenience store the column indices (the face numbers) in a vector
    // first. Data for the compressed storage will be created later.
    std::vector<int> row_ptr_face_nodes(num_nodes + 1);
    std::vector<int> face_nodes_vector;

    // Let the node indices increase along the x-direction first, then the y-direction.
    // In 3d, the z-direction will be last.

    if (dim == 2)
    {
        for (int j = 0; j < num_nodes_per_dim[1]; ++j)
        {
            for (int i = 0; i < num_nodes_per_dim[0]; ++i)
            {
                const int node_index = i + j * num_nodes_per_dim[0];
                nodes[node_index][0] = x[i];
                nodes[node_index][1] = y[j];

                // Create face nodes
                row_ptr_face_nodes[node_index] = face_nodes_vector.size();
                // Local vector of face indices, to be appended to the global vector.
                std::vector<int> face_nodes_loc;

                if (i > 0)  // There is space for faces to the left.
                {
                    // Add the face to the left in the xy-plane.
                    face_nodes_loc.push_back(i - 1 + j * num_cells[0] + num_faces_x);
                }
                if (i < num_nodes_per_dim[0] - 1)
                {
                    // Add the face to the right in the xy-plane.

                    face_nodes_loc.push_back(i + j * num_cells[0] + num_faces_x);
                }
                if (j > 0)
                {
                    // Add the face below in the xy-plane.
                    face_nodes_loc.push_back(i + (j - 1) * num_nodes_per_dim[0]);
                }
                if (j < num_nodes_per_dim[1] - 1)
                {
                    // Add face above in the xy-plane
                    face_nodes_loc.push_back(i + j * num_nodes_per_dim[0]);
                }
                face_nodes_vector.insert(face_nodes_vector.end(), face_nodes_loc.begin(),
                                         face_nodes_loc.end());
            }
        }
    }
    else  // dim == 3
    {
        for (int k = 0; k < num_nodes_per_dim[2]; ++k)
        {
            for (int j = 0; j < num_nodes_per_dim[1]; ++j)
            {
                for (int i = 0; i < num_nodes_per_dim[0]; ++i)
                {
                    const int node_index = i + j * num_nodes_per_dim[0] +
                                           k * num_nodes_per_dim[0] * num_nodes_per_dim[1];
                    nodes[node_index][0] = x[i];
                    nodes[node_index][1] = y[j];
                    if (dim == 3)
                    {
                        nodes[node_index][2] = z[k];
                    }

                    // Create face nodes
                    row_ptr_face_nodes[node_index] = face_nodes_vector.size();
                    // Local vector of face indices, to be appended to the global vector.
                    std::vector<int> face_nodes_loc;

                    // Faces in the yz-plane.
                    if (j > 0 && k > 0)
                    {
                        face_nodes_loc.push_back(i + (j - 1) * num_nodes_per_dim[0] +
                                                 (k - 1) * num_nodes_per_dim[0] * num_cells[1]);
                    }
                    if (j > 0 && k < num_nodes_per_dim[2] - 1)
                    {
                        face_nodes_loc.push_back(i + (j - 1) * num_nodes_per_dim[0] +
                                                 k * num_nodes_per_dim[0] * num_cells[1]);
                    }
                    if (j < num_nodes_per_dim[1] - 1 && k > 0)
                    {
                        face_nodes_loc.push_back(i + j * num_nodes_per_dim[0] +
                                                 (k - 1) * num_nodes_per_dim[0] * num_cells[1]);
                    }
                    if (j < num_nodes_per_dim[1] - 1 && k < num_nodes_per_dim[2] - 1)
                    {
                        face_nodes_loc.push_back(i + j * num_nodes_per_dim[0] +
                                                 k * num_nodes_per_dim[0] * num_cells[1]);
                    }
                    // Faces in the xz-plane.
                    if (i > 0 && k > 0)
                    {
                        face_nodes_loc.push_back((i - 1) + j * num_cells[0] +
                                                 (k - 1) * num_cells[0] * num_nodes_per_dim[1] +
                                                 num_faces_x);
                    }
                    if (i > 0 && k < num_nodes_per_dim[2] - 1)
                    {
                        face_nodes_loc.push_back((i - 1) + j * num_cells[0] +
                                                 k * num_cells[0] * num_nodes_per_dim[1] +
                                                 num_faces_x);
                    }
                    if (i < num_nodes_per_dim[0] - 1 && k > 0)
                    {
                        face_nodes_loc.push_back(i + j * num_cells[0] +
                                                 (k - 1) * num_cells[0] * num_nodes_per_dim[1] +
                                                 num_faces_x);
                    }
                    if (i < num_nodes_per_dim[0] - 1 && k < num_nodes_per_dim[2] - 1)
                    {
                        face_nodes_loc.push_back(i + j * num_cells[0] +
                                                 k * num_cells[0] * num_nodes_per_dim[1] +
                                                 num_faces_x);
                    }
                    // Faces in the xy-plane.
                    if (i > 0 && j > 0)
                    {
                        face_nodes_loc.push_back((i - 1) + (j - 1) * num_cells[0] +
                                                 k * num_cells[0] * num_cells[1] + num_faces_x +
                                                 num_faces_y);
                    }
                    if (i > 0 && j < num_nodes_per_dim[1] - 1)
                    {
                        face_nodes_loc.push_back((i - 1) + j * num_cells[0] +
                                                 k * num_cells[0] * num_cells[1] + num_faces_x +
                                                 num_faces_y);
                    }
                    if (i < num_nodes_per_dim[0] - 1 && j > 0)
                    {
                        face_nodes_loc.push_back(i + (j - 1) * num_cells[0] +
                                                 k * num_cells[0] * num_cells[1] + num_faces_x +
                                                 num_faces_y);
                    }
                    if (i < num_nodes_per_dim[0] - 1 && j < num_nodes_per_dim[1] - 1)
                    {
                        face_nodes_loc.push_back(i + j * num_cells[0] +
                                                 k * num_cells[0] * num_cells[1] + num_faces_x +
                                                 num_faces_y);
                    }
                    // Append the local face nodes to the global vector.

                    face_nodes_vector.insert(face_nodes_vector.end(), face_nodes_loc.begin(),
                                             face_nodes_loc.end());
                }
            }
        }
    }
    // Set the last element of row_ptr_face_nodes to the size of face_nodes_vector
    row_ptr_face_nodes[num_nodes] = face_nodes_vector.size();

    // Turn the vector into an array
    std::vector<int> col_ptr_face_nodes(face_nodes_vector.begin(), face_nodes_vector.end());

    // The data is an array of ones
    std::vector<int> data_face_nodes(face_nodes_vector.size(), 1);

    auto face_nodes = std::make_shared<CompressedDataStorage<int>>(
        num_nodes, tot_num_faces, std::move(row_ptr_face_nodes), std::move(col_ptr_face_nodes),
        std::move(data_face_nodes), true);

    // Create cell faces
    int tot_num_cells = num_cells[0] * num_cells[1];
    tot_num_cells = dim == 3 ? tot_num_cells * num_cells[2] : tot_num_cells;

    std::vector<int> row_ptr(tot_num_faces + 1);
    std::vector<int> col_idx_vector;
    std::vector<int> face_cell_sign_vector;

    int face_index = 0;
    int data_counter = 0;

    const int num_faces_z = (dim == 3) ? num_cells[2] : 1;
    // Create faces along the x and y directions. This loop is common for 2d and 3d, but
    // will do a single iteration in 2d.
    for (int k = 0; k < num_faces_z; ++k)
    {
        // First create the faces along the x-direction. The outer loop is over the
        // y-direction.
        for (int j = 0; j < num_cells[1]; ++j)
        {
            // The first face has a single neighboring cell.
            row_ptr[face_index] = col_idx_vector.size();
            // The normal vector will point into the first cell.
            face_cell_sign_vector.push_back(-1);
            // The neighboring cell is the one to the right.
            col_idx_vector.push_back(j * num_cells[0] + k * num_cells[0] * num_cells[1]);

            ++face_index;

            // Next loop over the cells in the x-direction. Start at 1 because the first
            // face has been created.
            for (int i = 1; i < num_cells[0]; ++i)
            {
                row_ptr[face_index] = col_idx_vector.size();
                // The normal vector will point out of the first cell.
                face_cell_sign_vector.push_back(1);
                // The neighboring cell is the one to the left.
                col_idx_vector.push_back((i - 1) + j * num_cells[0] +
                                         k * num_cells[0] * num_cells[1]);

                // The normal vector will point into the second cell.
                face_cell_sign_vector.push_back(-1);
                // The neighboring cell is the one to the right.
                col_idx_vector.push_back(i + j * num_cells[0] + k * num_cells[0] * num_cells[1]);

                ++face_index;
            }
            // The last face has a single neighboring cell.
            row_ptr[face_index] = col_idx_vector.size();
            // The normal vector will point out of the last cell.
            face_cell_sign_vector.push_back(1);
            // The neighboring cell is the one to the left.
            col_idx_vector.push_back((num_cells[0] - 1) + j * num_cells[0] +
                                     k * num_cells[0] * num_cells[1]);
            ++face_index;
        }
    }
    for (int k = 0; k < num_faces_z; ++k)
    {
        // Next create the faces along the y-direction. The outer loop is over the
        // x-direction.
        for (int i = 0; i < num_cells[0]; ++i)
        {
            // The first face has a single neighboring cell.
            row_ptr[face_index] = col_idx_vector.size();
            // The normal vector will point into the first cell.
            face_cell_sign_vector.push_back(-1);
            // The neighboring cell is the one above.
            col_idx_vector.push_back(i + k * num_cells[0] * num_cells[1]);
            ++face_index;
        }

        // Next loop over the cells in the y-direction. Start at 1 because the first
        // face has been created.
        for (int j = 1; j < num_cells[1]; ++j)
        {
            for (int i = 0; i < num_cells[0]; ++i)
            {
                row_ptr[face_index] = col_idx_vector.size();
                // The normal vector will point out of the first cell.
                face_cell_sign_vector.push_back(1);
                // The neighboring cell is the one below.
                col_idx_vector.push_back(i + (j - 1) * num_cells[0] +
                                         k * num_cells[0] * num_cells[1]);
                // The normal vector will point into the second cell.
                face_cell_sign_vector.push_back(-1);
                // The neighboring cell is the one above.
                col_idx_vector.push_back(i + j * num_cells[0] + k * num_cells[0] * num_cells[1]);
                ++face_index;
            }
        }
        for (int i = 0; i < num_cells[0]; ++i)
        {
            // The first face has a single neighboring cell.
            row_ptr[face_index] = col_idx_vector.size();
            // The normal vector will point out of this cell.
            face_cell_sign_vector.push_back(1);
            // The neighboring cell is the one above.
            col_idx_vector.push_back(i + (num_cells[1] - 1) * num_cells[0] +
                                     k * num_cells[0] * num_cells[1]);
            ++face_index;
        }
    }
    if (dim == 3)
    {
        // First create faces at the bottom of the domain.
        for (int j = 0; j < num_cells[1]; ++j)
        {
            for (int i = 0; i < num_cells[0]; ++i)
            {
                // First create face at the bottom of the domain.
                row_ptr[face_index] = col_idx_vector.size();
                // The normal vector will point into the first cell.
                face_cell_sign_vector.push_back(-1);
                // The neighboring cell is the one above.
                col_idx_vector.push_back(j * num_cells[0] + i);
                ++face_index;
            }
        }
        // Loop over the cells in the z-direction. Start at 1 because the first
        // face has been created.
        for (int k = 1; k < num_cells[2]; ++k)
        {
            for (int j = 0; j < num_cells[1]; ++j)
            {
                for (int i = 0; i < num_cells[0]; ++i)
                {
                    row_ptr[face_index] = col_idx_vector.size();
                    // The normal vector will point out of the first cell.
                    face_cell_sign_vector.push_back(1);
                    // The neighboring cell is the one below.
                    col_idx_vector.push_back(i + j * num_cells[0] +
                                             (k - 1) * num_cells[0] * num_cells[1]);
                    // The normal vector will point into the second cell.
                    face_cell_sign_vector.push_back(-1);
                    // The neighboring cell is the one above.
                    col_idx_vector.push_back(i + j * num_cells[0] +
                                             k * num_cells[0] * num_cells[1]);
                    ++face_index;
                }
            }
        }
        // Last create faces at the top of the domain.
        for (int j = 0; j < num_cells[1]; ++j)
        {
            for (int i = 0; i < num_cells[0]; ++i)
            {
                // First create face at the bottom of the domain.
                row_ptr[face_index] = col_idx_vector.size();
                // The normal vector will point out of the cell.
                face_cell_sign_vector.push_back(1);
                // The neighboring cell is the one above.
                col_idx_vector.push_back(i + j * num_cells[0] +
                                         num_cells[0] * num_cells[1] * (num_cells[2] - 1));
                ++face_index;
            }
        }
    }
    // Set the last element of row_ptr to the size of col_idx_vector
    row_ptr[tot_num_faces] = col_idx_vector.size();

    auto face_cells = std::make_shared<CompressedDataStorage<int>>(
        tot_num_faces, tot_num_cells, std::move(row_ptr), std::move(col_idx_vector),
        std::move(face_cell_sign_vector), true);

    Grid* g = new Grid(dim, std::move(nodes), face_cells, face_nodes);

    return std::unique_ptr<Grid>(g);
}
