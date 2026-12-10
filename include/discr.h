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

// Face matrices of the two-point stress approximation (TPSA) for linear elasticity with
// homogeneous Dirichlet conditions on all boundary faces. Let nd be the grid dimension and
// nr the number of rotation components (1 in 2d, 3 in 3d). Vector unknowns are interleaved
// per cell (entry k of cell c is at nd * c + k, rotation at nr * c + k), and vector face
// quantities per face (nd * f + k), along the face normal of the grid (length equal to the
// face area). All matrices are CSR.
struct TpsaDiscretization
{
    std::shared_ptr<CompressedDataStorage<double>> stress;                     // nd*F x nd*C
    std::shared_ptr<CompressedDataStorage<double>> stress_rotation;            // nd*F x nr*C
    std::shared_ptr<CompressedDataStorage<double>> stress_total_pressure;      // nd*F x C
    std::shared_ptr<CompressedDataStorage<double>> rotation_displacement;      // nr*F x nd*C
    std::shared_ptr<CompressedDataStorage<double>> rotation_rotation;          // nr*F x nr*C
    std::shared_ptr<CompressedDataStorage<double>> solid_mass_displacement;    // F x nd*C
    std::shared_ptr<CompressedDataStorage<double>> solid_mass_total_pressure;  // F x C
};

// Two-point stress approximation of Nordbotten and Keilegavlen, CAMWA 197 (2025) 259-294,
// for linear elasticity in the variables of eq. (1.10): displacement u, rotation r and solid
// pressure p. `shear_modulus` holds one positive value per cell; it may jump between cells.
// The grid must have its geometry set (face areas, normals and centres, cell centres) and
// every face must have one or two cells; boundary faces carry homogeneous Dirichlet
// conditions for u (eq. (A2.26)), and there is no boundary matrix.
//
// The face stress, rotation flux and solid mass flux of eq. (3.7), (3.8), (1.15) are
//   sigma = stress u + stress_rotation r + stress_total_pressure p,
//   tau   = rotation_displacement u + rotation_rotation r,
//   ups   = solid_mass_displacement u + solid_mass_total_pressure p,
// and the cell system (3.9) is obtained by adding the divergence of these fluxes and the
// cell terms -|w| mu^-1 r and -|w| lambda^-1 p, which depend on cell volumes and the Lame
// parameter lambda and are left to the caller. Every matrix couples a face only to the
// cells of that face. Throws std::invalid_argument for a wrong size or a non-positive or
// non-finite shear modulus and std::runtime_error for a face at zero distance from a cell
// centre.
TpsaDiscretization tpsa(const Grid& grid, std::span<const double> shear_modulus);

#endif  // FV_DISCR_H