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
// delta_k^i = |N_k . (x_k - x_i)| / |N_k| (eq. (2.1); the absolute value is equal to the
// signed expression on grids that satisfy Definition 2.1).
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

}  // namespace tpsa_detail

#endif  // TPSA_DETAIL_H
