"""Grids, boundary conditions and tensors shared by the PorePy comparison tests of
TPFA and MPFA.

The grids cover the cases where MPFA differs from TPFA: cells that are not
parallelograms or parallelepipeds, simplices, and grids that are not aligned with the
coordinate axes. All faces are planar.
"""

import numpy as np
import porepy as pp


# ----------------------------------------------------------------------------------
# Grids
# ----------------------------------------------------------------------------------


def create_rotation_matrix(angle_x: float, angle_z: float) -> np.ndarray:
    cx, sx = np.cos(angle_x), np.sin(angle_x)
    cz, sz = np.cos(angle_z), np.sin(angle_z)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rot_z @ rot_x


def perturb_interior_nodes(g: pp.Grid, lengths, amplitude: float, seed: int) -> None:
    """Move the nodes in the interior of the box [0, lengths], in the directions
    where they are interior, by at most amplitude times the mesh size."""
    rng = np.random.default_rng(seed)
    for d, length in enumerate(lengths):
        x = g.nodes[d]
        h = length / (len(np.unique(np.round(x, 12))) - 1)
        interior = (x > 1e-12) & (x < length - 1e-12)
        shift = amplitude * h * rng.uniform(-1, 1, g.num_nodes)
        g.nodes[d, interior] += shift[interior]


def perturbed_2d() -> pp.Grid:
    g = pp.CartGrid([5, 4], [2.0, 1.5])
    perturb_interior_nodes(g, [2.0, 1.5], 0.25, seed=1)
    return g


def tilted_2d() -> pp.Grid:
    """Perturbed quadrilaterals in a plane that is not aligned with the axes."""
    g = perturbed_2d()
    g.nodes = create_rotation_matrix(0.4, 0.7) @ g.nodes
    return g


def tilted_top_3d() -> pp.Grid:
    """Hexahedra with planar faces that are not parallelepipeds: the top is tilted and
    the box is sheared."""
    g = pp.CartGrid([3, 2, 3], [1.0, 0.7, 1.3])
    g.nodes[2] *= 1 + 0.5 * g.nodes[0]
    shear = np.array([[1.0, 0.2, 0.1], [0.0, 1.0, 0.15], [0.1, 0.0, 1.0]])
    g.nodes = shear @ g.nodes
    return g


def tilted_1d() -> pp.Grid:
    g = pp.CartGrid([5], [2.0])
    g.nodes = create_rotation_matrix(0.3, 0.9) @ g.nodes
    return g


def simplex_2d() -> pp.Grid:
    return pp.StructuredTriangleGrid([4, 3], [2.0, 1.5])


def simplex_3d() -> pp.Grid:
    return pp.StructuredTetrahedralGrid([2, 2, 2])


def cart_2d() -> pp.Grid:
    return pp.CartGrid([4, 3], [2.0, 1.5])


def cart_3d() -> pp.Grid:
    return pp.CartGrid([3, 2, 3], [1.0, 0.7, 1.3])


def cart_1d() -> pp.Grid:
    return pp.CartGrid([5], [2.0])


MPFA_GRIDS = {
    "cart_2d": cart_2d,
    "perturbed_2d": perturbed_2d,
    "tilted_2d": tilted_2d,
    "simplex_2d": simplex_2d,
    "cart_3d": cart_3d,
    "tilted_top_3d": tilted_top_3d,
    "simplex_3d": simplex_3d,
    "cart_1d": cart_1d,
    "tilted_1d": tilted_1d,
}

# K-orthogonal grids: Cartesian, in the coordinate axes.
TPFA_GRIDS = {"cart_1d": cart_1d, "cart_2d": cart_2d, "cart_3d": cart_3d}


def make_grid(factory) -> pp.Grid:
    g = factory()
    g.compute_geometry()
    return g


# ----------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------

BC_MIXES = ["dirichlet", "neumann", "mixed"]


def make_bc(g: pp.Grid, mix: str) -> pp.BoundaryCondition:
    """Boundary condition: all Dirichlet, all Neumann, or every second face Dirichlet."""
    bc = pp.BoundaryCondition(g)
    faces = g.get_all_boundary_faces()
    if mix == "dirichlet":
        dirichlet = faces
    elif mix == "neumann":
        dirichlet = faces[:0]
    else:
        dirichlet = faces[::2]
    bc.is_dir[dirichlet] = True
    bc.is_neu[dirichlet] = False
    return bc


def make_tensor(g: pp.Grid, kind: str, contrast: float = 1.0) -> pp.SecondOrderTensor:
    """Symmetric positive definite tensor with distinct diagonal entries. If contrast
    is larger than 1, the tensor of each cell is scaled by a random factor in
    [1, contrast]."""
    rng = np.random.default_rng(11)
    scale = contrast ** rng.uniform(0, 1, g.num_cells) if contrast > 1 else 1.0
    e = np.ones(g.num_cells) * scale
    if kind == "diagonal":
        return pp.SecondOrderTensor(2 * e, 3 * e, 5 * e)
    assert kind == "full"
    return pp.SecondOrderTensor(2 * e, 3 * e, 5 * e, 0.7 * e, 0.5 * e, -0.9 * e)
