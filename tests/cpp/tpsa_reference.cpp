#include "tpsa_reference.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace tpsa_reference
{
namespace
{
struct Coo
{
    int rows, cols;
    std::vector<int> row, col;
    std::vector<double> val;
};

std::string expect_keyword(std::ifstream& in, const std::string& keyword)
{
    std::string word;
    in >> word;
    if (word != keyword)
        throw std::runtime_error("reference file: expected '" + keyword + "', found '" + word +
                                 "'");
    return word;
}

Coo read_sparse(std::ifstream& in, const std::string& name)
{
    expect_keyword(in, name);
    int nnz;
    Coo m;
    in >> m.rows >> m.cols >> nnz;
    m.row.resize(nnz);
    m.col.resize(nnz);
    m.val.resize(nnz);
    for (int k = 0; k < nnz; ++k) in >> m.row[k] >> m.col[k] >> m.val[k];
    return m;
}

// Reads the sizes and data of an array whose keyword has been read.
std::vector<std::vector<double>> read_array_body(std::ifstream& in)
{
    int rows, cols;
    in >> rows >> cols;
    std::vector<std::vector<double>> a(rows, std::vector<double>(cols));
    for (auto& r : a)
        for (auto& x : r) in >> x;
    return a;
}

std::vector<std::vector<double>> read_array(std::ifstream& in, const std::string& name)
{
    expect_keyword(in, name);
    return read_array_body(in);
}

std::vector<double> flatten(const std::vector<std::vector<double>>& a)
{
    std::vector<double> v;
    for (const auto& r : a) v.insert(v.end(), r.begin(), r.end());
    return v;
}

// CSR storage of a COO matrix, rows by `row` (or by `col` if `transpose`), sorted columns.
std::shared_ptr<CompressedDataStorage<int>> to_int_csr(const Coo& m, bool transpose)
{
    const int nr = transpose ? m.cols : m.rows;
    const int nnz = m.row.size();
    std::vector<int> order(nnz);
    std::iota(order.begin(), order.end(), 0);
    auto r = [&](int k) { return transpose ? m.col[k] : m.row[k]; };
    auto c = [&](int k) { return transpose ? m.row[k] : m.col[k]; };
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return r(a) != r(b) ? r(a) < r(b) : c(a) < c(b); });
    std::vector<int> ptr(nr + 1, 0), idx, val;
    for (int k : order)
    {
        ++ptr[r(k) + 1];
        idx.push_back(c(k));
        val.push_back(static_cast<int>(m.val[k]));
    }
    std::partial_sum(ptr.begin(), ptr.end(), ptr.begin());
    return std::make_shared<CompressedDataStorage<int>>(nr, transpose ? m.rows : m.cols, ptr, idx,
                                                        val, true);
}

Dense coo_to_dense(const Coo& m)
{
    Dense d{m.rows, m.cols, std::vector<double>(static_cast<size_t>(m.rows) * m.cols, 0.0)};
    for (size_t k = 0; k < m.row.size(); ++k) d(m.row[k], m.col[k]) += m.val[k];
    return d;
}
}  // namespace

Dense to_dense(const CompressedDataStorage<double>& m)
{
    Dense d{m.num_rows(), m.num_cols(),
            std::vector<double>(static_cast<size_t>(m.num_rows()) * m.num_cols(), 0.0)};
    for (int i = 0; i < m.num_rows(); ++i)
        for (int k = m.row_ptr()[i]; k < m.row_ptr()[i + 1]; ++k)
            d(i, m.col_idx()[k]) += m.data()[k];
    return d;
}

std::vector<std::string> case_names()
{
    std::vector<std::string> names{"cart_2d", "tensor_2d", "tri_2d", "cart_3d", "tet_3d"};
    for (const char* grid :
         {"perturbed_2d", "mixed_2d", "tri_2d_unstructured", "prism_3d", "perturbed_hex_3d",
          "tet_3d_large", "single_cell_2d", "single_cell_3d"})
        for (const char* mu : {"_const", "_contrast"}) names.push_back(std::string(grid) + mu);
    return names;
}

std::vector<std::string> bc_case_names()
{
    return {"cart_2d_neu",       "cart_2d_roller",    "cart_2d_robin",    "tensor_2d_roller",
            "tri_2d_neu",        "tri_2d_roller",     "mixed_2d_neu",     "mixed_2d_robin",
            "cart_3d_neu",       "cart_3d_roller",    "cart_3d_robin",    "prism_3d_roller",
            "tet_3d_neu",        "rotated_2d_roller", "rotated_2d_robin", "rotated_3d_neu",
            "rotated_3d_roller", "rotated_3d_robin"};
}

Case read_case(const std::string& name)
{
    const std::string path = std::string(MPXA_TEST_DATA_DIR) + "/tpsa/" + name + ".txt";
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open reference file " + path);

    Case c;
    expect_keyword(in, "porepy");
    in >> c.porepy_version;
    expect_keyword(in, "dim");
    int dim;
    in >> dim;
    auto nodes = read_array(in, "nodes");
    Coo cell_faces = read_sparse(in, "cell_faces");
    Coo face_nodes = read_sparse(in, "face_nodes");
    // Storage as in the Grid: cell_faces has faces as rows, face_nodes nodes as rows.
    auto cf = to_int_csr(cell_faces, false);
    auto fn = to_int_csr(face_nodes, false);
    c.grid = std::make_unique<Grid>(dim, nodes, cf, fn);

    c.mu = flatten(read_array(in, "mu"));
    c.grid->set_face_areas(flatten(read_array(in, "face_areas")));
    c.grid->set_face_normals(read_array(in, "face_normals"));
    c.grid->set_face_centers(read_array(in, "face_centers"));
    c.grid->set_cell_centers(read_array(in, "cell_centers"));
    c.grid->set_cell_volumes(flatten(read_array(in, "cell_volumes")));

    for (const char* key :
         {"stress", "stress_rotation", "stress_total_pressure", "rotation_displacement",
          "rotation_rotation", "solid_mass_displacement", "solid_mass_total_pressure"})
        c.matrices[key] = coo_to_dense(read_sparse(in, key));

    std::string word;
    if (in >> word)
    {
        if (word != "bc") throw std::runtime_error("reference file: unexpected '" + word + "'");
        c.has_bc = true;
        for (double t : flatten(read_array_body(in))) c.bc_type.push_back(static_cast<int>(t));
        c.robin_weight = flatten(read_array(in, "robin_weight"));
        for (const char* key :
             {"bound_stress", "bound_rotation_displacement", "bound_mass_displacement"})
            c.matrices[key] = coo_to_dense(read_sparse(in, key));
    }
    return c;
}

double max_row_relative_difference(const Dense& a, const Dense& b, double noise_floor)
{
    if (a.rows != b.rows || a.cols != b.cols) return INFINITY;
    double largest = 0;
    for (double x : b.data) largest = std::max(largest, std::abs(x));
    const double floor = noise_floor * largest;
    double worst = 0;
    for (int i = 0; i < a.rows; ++i)
    {
        double diff = 0, scale = 1e-300;
        for (int j = 0; j < a.cols; ++j)
        {
            const double d = std::abs(a(i, j) - b(i, j));
            if (d > floor) diff = std::max(diff, d);
            scale = std::max(scale, std::abs(b(i, j)));
        }
        worst = std::max(worst, diff / scale);
    }
    return worst;
}
}  // namespace tpsa_reference
