#ifndef FV_DISCR_H
#define FV_DISCR_H

#include <memory>         // std::unique_ptr
#include <span>           // std::span
#include <unordered_map>  // std::unordered_map

#include "../include/compressed_storage.h"
#include "../include/grid.h"
#include "../include/tensor.h"

enum class BoundaryCondition
{
    Dirichlet,
    Neumann,
    Robin,
};

struct ScalarDiscretization
{
    std::shared_ptr<CompressedDataStorage<double>> flux;
    std::shared_ptr<CompressedDataStorage<double>> bound_flux;
    std::shared_ptr<CompressedDataStorage<double>> vector_source;
    std::shared_ptr<CompressedDataStorage<double>> bound_pressure_vector_source;
    std::shared_ptr<CompressedDataStorage<double>> bound_pressure_cell;
    std::shared_ptr<CompressedDataStorage<double>> bound_pressure_face;
};

ScalarDiscretization tpfa(const Grid& grid, const SecondOrderTensor& tensor,
                          const std::unordered_map<int, BoundaryCondition>& bc_map);

ScalarDiscretization mpfa(const Grid& grid, const SecondOrderTensor& tensor,
                          const std::unordered_map<int, BoundaryCondition>& bc_map);

// Face matrices of the two-point stress approximation (TPSA) for linear elasticity. Let nd be
// the grid dimension and nr the number of rotation components (1 in 2d, 3 in 3d). Vector
// unknowns are interleaved per cell (entry k of cell c is at nd * c + k, rotation at
// nr * c + k), and vector face quantities per face (nd * f + k), along the face normal of the
// grid (length equal to the face area). All matrices are CSR.
struct TpsaDiscretization
{
    std::shared_ptr<CompressedDataStorage<double>> stress;                       // nd*F x nd*C
    std::shared_ptr<CompressedDataStorage<double>> stress_rotation;              // nd*F x nr*C
    std::shared_ptr<CompressedDataStorage<double>> stress_total_pressure;        // nd*F x C
    std::shared_ptr<CompressedDataStorage<double>> rotation_displacement;        // nr*F x nd*C
    std::shared_ptr<CompressedDataStorage<double>> rotation_rotation;            // nr*F x nr*C
    std::shared_ptr<CompressedDataStorage<double>> solid_mass_displacement;      // F x nd*C
    std::shared_ptr<CompressedDataStorage<double>> solid_mass_total_pressure;    // F x C
    std::shared_ptr<CompressedDataStorage<double>> bound_stress;                 // nd*F x nd*F
    std::shared_ptr<CompressedDataStorage<double>> bound_rotation_displacement;  // nr*F x nd*F
    std::shared_ptr<CompressedDataStorage<double>> bound_mass_displacement;      // F x nd*F
};

// Two-point stress approximation of Nordbotten and Keilegavlen, CAMWA 197 (2025) 259-294,
// for linear elasticity in the variables of eq. (1.10): displacement u, rotation r and solid
// pressure p. `shear_modulus` holds one positive value per cell; it may jump between cells.
// The grid must have its geometry set (face areas, normals and centres, cell centres) and
// every face must have one or two cells.
//
// Boundary conditions for the displacement, one per boundary face and component a in the
// global coordinate directions, at nd * f + a in `bc_type` (entries of internal faces are
// ignored); different components of a face may have different types:
//   Dirichlet  u_a = g_a,
//   Neumann    (sigma n)_a = g_a with n the outward normal, integrated over the face (a force),
//   Robin      (sigma n)_a + alpha_a u_a = g_a, with alpha_a >= 0 in `robin_weight[nd f + a]`
//              (empty if no condition is Robin) and g_a integrated over the face.
// A face has Robin in all components or in none. The data g, at nd * f + a, enter through the
// bound_* matrices. Robin is PorePy's single-datum form with a diagonal weight; Robin with
// alpha = 0 is the Neumann condition.
//
// The boundary treatment reproduces PorePy's `Tpsa` (version 1.14), including its limits:
//  - the rotation entries of a face with different types in its tangential components, and of
//    a face with mixed conditions that is not aligned with a coordinate axis, are not those of
//    a consistent per-component derivation, so a linear displacement is not reproduced exactly
//    there. It is reproduced exactly on faces aligned with a coordinate axis, with any types per
//    component in 2d and with the same type in both tangential components in 3d, and on
//    faces of any orientation with the same type in all components;
//  - the Robin conditions are PorePy's own, for which a constant displacement is not stress
//    free;
//  - pure Neumann problems are discretized without complaint (the singular system is the
//    caller's concern).
//
// Entries of a boundary face with one cell i and sign s of the face in it, for the type T_a of
// component a, with the coefficients of boundary_coefficients() in tpsa_detail.h (t, Xi, Xi~,
// the datum weights d and b), R_s and R_d the rotation blocks of the face and N its normal:
//   stress                     -t_a s                                  (row a)
//   stress_total_pressure      [T_a != Neumann] N_a Xi~_a
//   stress_rotation            -[T_a != Neumann] R_s(a,b) Xi~_b          (3d, row a, column b)
//                              -[T_a != Neumann] R_s(a) Xi~_a            (2d, row a)
//   rotation_displacement      -R_d Xi
//   rotation_rotation          -s [T_a != Dirichlet] (R_s R_d)(a,b) / (A |k|)   (3d, row a)
//                              -s sum_a [T_a != Dirichlet] R_d(a) R_s(a) / (A |k|)  (2d)
//   solid_mass_displacement    N^T Xi
//   solid_mass_total_pressure  -|k| s / A, or 0 if the component closest to N is Dirichlet
//   bound_stress               s b_a                                   (column a of the face)
//   bound_rotation_displacement  -R_d d
//   bound_mass_displacement    N^T d
// with A = 2 mu / delta + sum_a alpha_a (N_a / |k|)^2 (alpha = 0 unless Robin). Details of the
// rotation entries are in boundary_rotation_entries(). Dirichlet in all components gives the
// entries of eq. (A2.25)-(A2.28); Neumann gives Xi = 1, Xi~ = 0, t = 0.
//
// The face stress, rotation flux and solid mass flux of eq. (3.7), (3.8), (1.15) are
//   sigma = stress u + stress_rotation r + stress_total_pressure p + bound_stress g,
//   tau   = rotation_displacement u + rotation_rotation r + bound_rotation_displacement g,
//   ups   = solid_mass_displacement u + solid_mass_total_pressure p + bound_mass_displacement g,
// where g holds the boundary data of the faces (zero on internal faces), and the cell system
// (3.9) is obtained by adding the divergence of these fluxes and the cell terms -|w| mu^-1 r
// and -|w| lambda^-1 p, which depend on cell volumes and the Lame parameter lambda and are
// left to the caller. Every matrix couples a face only to the cells of that face (the
// bound_* matrices only to the data of the face itself). The sparsity pattern depends on the
// topology and on which types occur on a boundary face (all matrices store whole blocks per
// face; a matrix has no block on a face where it is zero for the types of the face), not on
// the values. Throws std::invalid_argument for a wrong size, a non-positive or non-finite
// shear modulus, a negative or non-finite Robin weight, a Robin condition without weights,
// or a boundary face with Robin in some but not all components, and std::runtime_error for a
// face at zero distance from a cell centre.
TpsaDiscretization tpsa(const Grid& grid, std::span<const double> shear_modulus,
                        std::span<const BoundaryCondition> bc_type,
                        std::span<const double> robin_weight);

// Homogeneous Dirichlet conditions on all boundary faces and components.
TpsaDiscretization tpsa(const Grid& grid, std::span<const double> shear_modulus);

#endif  // FV_DISCR_H