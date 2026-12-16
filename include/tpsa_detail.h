#ifndef TPSA_DETAIL_H
#define TPSA_DETAIL_H

// Internal helpers of the two-point stress approximation (TPSA), exposed in a named
// namespace so that unit tests can reach them without going through tpsa().
//
// Notation (Nordbotten and Keilegavlen, CAMWA 197 (2025) 259-294): a face k with area
// |k|, face normal N_k (length |k|), neighbour cells i (and j), shear modulus mu_i and
// cell-face distance delta_k^i. nd is the grid dimension, nr the number of rotation
// components (1 in 2d, 3 in 3d).

#include <array>
#include <span>
#include <vector>

#include "discr.h"
#include "grid.h"

namespace tpsa_detail
{

// Number of rotation components for a grid of dimension nd: 1 in 2d, 3 in 3d.
inline int num_rotation_components(int nd)
{
    return nd == 3 ? 3 : 1;
}

// Distance of the centre of `face` from the centre of `cell` along the face normal,
// delta_k^i = |N_k . (x_k - x_i)| / |k| (eq. (2.1); the absolute value is equal to the
// signed expression on grids that satisfy Definition 2.1). The normal is divided by the
// face area |k|, not by its own length: the two are equal for planar faces, which eq. (2.1)
// assumes. A non-planar face lies outside the assumptions of the paper; the area is then
// the convention that agrees with PorePy. Throws std::runtime_error naming the face if the distance
// is zero or not finite.
double cell_face_distance(const Grid& grid, int face, int cell);

// Coefficients of one face. Index s runs over the cells of the face in the order given to
// face_coefficients(); a Dirichlet face has one cell.
struct FaceCoefficients
{
    double transmissibility;         // t_k = 2 |k| mu_bar / delta (eq. (3.5))
    std::array<double, 2> xi;        // weight of the displacement, Xi_{k,i} (eq. (2.5))
    std::array<double, 2> xi_tilde;  // weight of rotation and pressure (eq. (2.6))
    double delta_mu;                 // delta^mu_k, scales the solid pressure coupling
};

// Coefficients of a face from the area, shear moduli and cell-face distances of its one
// or two cells, with w_i = mu_i / delta^i:
//   internal face: t = 2 |k| / (delta^i/mu_i + delta^j/mu_j), Xi_i = w_i / (w_i + w_j),
//                  Xi~_i = w_j / (w_i + w_j), delta^mu = 1 / (2 (w_i + w_j));
//   Dirichlet face (one cell, eq. (A2.26)): t = 2 |k| mu_i / delta^i, Xi = 0, Xi~ = 1,
//                  delta^mu = 0.
// Xi~ is evaluated from its own formula, not as 1 - Xi, which would lose the small weight
// at large contrast in mu. All expressions stay finite for any positive mu.
FaceCoefficients face_coefficients(double area, std::span<const double> mu,
                                   std::span<const double> delta);

// Coefficients of one component of a boundary face with the condition `type`, from the face
// area |k|, the shear modulus mu and the cell-face distance delta of its cell, with
// w = 2 mu / delta and, for Robin, the weight alpha >= 0 of sigma_a + alpha u_a = g_a:
//   type       m         Xi         Xi~        t                          d              b
//   Dirichlet  w         0          1          2 |k| mu / delta           1              t
//   Neumann    w         1          0          0                          1 / (|k| w)    1
//   Robin      w + alpha w / m       alpha / m  2 |k| alpha mu /           1 / (|k| m) +  Xi + t
//                                               (alpha delta + mu)         alpha / m
// The face value of the displacement component is u_k = Xi u_i + Xi~ (stress contribution
// of r and p) + d g; t is the coefficient of the stress -t s_i u_i; b multiplies the datum g
// in the stress on the face. Robin with alpha = 0 gives exactly the Neumann values. Xi~ is
// evaluated as alpha / m, not 1 - Xi. The Dirichlet t has the form of the internal face
// (eq. (A2.26)); all expressions stay finite for any positive mu and finite alpha.
struct BoundaryCoefficients
{
    double transmissibility;  // t
    double xi;                // Xi, weight of the displacement of the cell
    double xi_tilde;          // Xi~, weight of rotation and pressure of the cell
    double weight;            // m, the sum of 2 mu / delta and the Robin weight
    double data_weight;       // d, weight of the datum in the face displacement
    double stress_datum;      // b, coefficient of the datum in the face stress
};
BoundaryCoefficients boundary_coefficients(double area, double mu, double delta,
                                           BoundaryCondition type, double alpha);

// Rotation operators of a face with normal N, as dense row-major arrays with at most
// 3 x 3 entries (indices [a * columns + b]):
//   3d: R v = N x v (eq. (3.6)): both blocks are R, 3 x 3;
//   2d: stress_rotation is R_hat = (N_y, -N_x)^T, 2 x 1, and rotation_displacement is
//       R_bar = (-N_y, N_x), 1 x 2 (eq. (A4.5)-(A4.7)).
struct RotationBlocks
{
    std::array<double, 9> stress_rotation;        // nd x nr, couples rotation to the stress
    std::array<double, 9> rotation_displacement;  // nr x nd, couples displacement to rotation
};
RotationBlocks rotation_blocks(int nd, std::span<const double> normal);

// The scalar 1 / delta^mu = 2 mu / delta + sum_a alpha_a (N_a / |k|)^2 of a boundary face
// (the second term for Robin faces only), the counterpart of 2 (w_i + w_j) of an internal
// face, which scales the rotation-rotation and solid mass-pressure entries.
// `robin_weight` is empty unless the face is Robin.
double boundary_mean_modulus(double area, double mu, double delta, std::span<const double> normal,
                             std::span<const double> robin_weight);

// Entries of the rotation blocks of a boundary face with sign s, in cell i, for the
// conditions `types` and coefficients `coef` of its nd components. `stress_rotation`
// (nd x nr) and `rotation_rotation` (nr x nr) are row-major [a * columns + b]:
//   stress_rotation   -[T_a != Neumann] Rs_{a,b} Xi~_b          (3d; row filter)
//                     -[T_a != Neumann] Rs_a Xi~_a              (2d)
//   rotation_rotation -s [T_a != Dirichlet] (Rs Rd)_{a,b} / (A |k|)               (3d)
//                     -s sum_a [T_a != Dirichlet] Rd_a Rs_a / (A |k|)             (2d)
// with A = boundary_mean_modulus(). These are the entries of PorePy's Tpsa, whose filters
// act on rows (3d stress_rotation, rotation_rotation) and on the common component of Rs and
// Rd (2d); they are computed in one place so that a different treatment of faces with
// different conditions in the tangential components changes this function only.
struct BoundaryRotationEntries
{
    std::array<double, 9> stress_rotation;
    std::array<double, 9> rotation_rotation;
};
BoundaryRotationEntries boundary_rotation_entries(int nd, const RotationBlocks& blocks,
                                                  std::span<const BoundaryCondition> types,
                                                  std::span<const BoundaryCoefficients> coef,
                                                  double sign, double area, double mean_modulus);

// Compressed sparse row structure of one face matrix, built from the topology only.
struct CsrPattern
{
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
};

// Which boundary conditions a boundary face carries, as far as the storage of a matrix is
// concerned. Robin counts as neither Dirichlet nor Neumann. Internal faces have no entry.
struct FaceTypes
{
    bool not_all_dirichlet;  // some component is not Dirichlet
    bool not_all_neumann;    // some component is not Neumann
};

// FaceTypes of every face from the conditions per face and component (`bc_type[nd f + a]`).
std::vector<FaceTypes> face_types(const Grid& grid, std::span<const BoundaryCondition> bc_type);

// Index of the face component that decides the solid mass stabilisation of a boundary face:
// the one with the largest |N_a| (the first on ties).
int closest_component(int nd, std::span<const double> normal);

// When a matrix stores entries for a boundary face, as a function of its conditions.
enum class BoundaryRule
{
    Never,
    Always,
    UnlessAllNeumann,    // the entries vanish if every component is Neumann
    UnlessAllDirichlet,  // the entries vanish if every component is Dirichlet
};

// How a face matrix couples the rows of a face to the cells of that face. Row
// rows_per_face * f + a of face f holds, for each cell c of the face in increasing
// order, entries_per_cell consecutive columns, with column
//   cols_per_cell * c + b            for b in [0, entries_per_cell), or
//   cols_per_cell * c + a            if `diagonal` (one entry per cell, same component).
// Faces with two cells have entries if `internal`. A boundary face has entries as
// `boundary` demands for its FaceTypes; then the whole block of the face is stored, also
// the entries that are zero for the conditions of the face. With entries_per_cell = 0 the
// matrix is empty. If `face_columns`, the columns are those of the face itself instead of
// its cells: a boundary matrix, with cols_per_cell columns per face and one block (rank 0)
// per boundary face; `internal` is then false.
struct BlockLayout
{
    int rows_per_face;
    int cols_per_cell;
    int entries_per_cell;
    bool diagonal;
    bool internal;
    BoundaryRule boundary;
    bool face_columns = false;
};

// Builds the CSR structure of a face matrix with the given layout. `types` has one entry
// per face (those of internal faces are ignored). The structure depends on topology, layout
// and boundary condition types only, not on geometry or material. Throws std::overflow_error if
// a dimension or the number of entries does not fit in an int, and std::invalid_argument
// if a face has more than two cells.
CsrPattern build_pattern(const Grid& grid, const BlockLayout& layout,
                         std::span<const FaceTypes> types);

// Position in the value array of the entry of row `rows_per_face * f + a` for the cell with
// rank `rank` (0 or 1) among the sorted cells of the face, component b.
inline int entry_position(const CsrPattern& pattern, const BlockLayout& layout, int face, int a,
                          int rank, int b)
{
    return pattern.row_ptr[layout.rows_per_face * face + a] + rank * layout.entries_per_cell + b;
}

}  // namespace tpsa_detail

#endif  // TPSA_DETAIL_H
