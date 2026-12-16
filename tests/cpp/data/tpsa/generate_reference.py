"""Generate reference data for the TPSA tests from PorePy's `Tpsa`.

For each test grid the script writes `<name>.txt` in the output directory (default: the
directory of this script): the grid (topology and PorePy's geometry), the shear modulus and
the seven face matrices of `pp.Tpsa` with homogeneous Dirichlet conditions on all boundary
faces. The C++ tests read these files (tests/cpp/tpsa_reference.cpp).

The cases `<grid>_<set>` with a boundary condition set (`neu`, `roller`, `robin`) also hold
the conditions (`bc`: 0 Dirichlet, 1 Neumann, 2 Robin, -1 internal face, per face and component at
nd*f + a,
`robin_weight` at the same positions) and the three boundary matrices of `pp.Tpsa`. The
sides of the box (x-, x+, y-, ...) are those of the unrotated grid; `rotated_*` grids are the
Cartesian grid rotated by 30 degrees, so that the face normals are oblique.

File format: whitespace-separated tokens. A header line `porepy <version>`, then blocks
`<keyword> <sizes...>` followed by their data, in the order written by `write_case`.
Floating point values are written with 17 significant digits.

Usage: python generate_reference.py [output_directory]
"""

import sys
from pathlib import Path

import numpy as np
import porepy as pp
import scipy.sparse as sps
from porepy.grids import grid_extrusion

KEYWORD = "mechanics"
MATRICES = [
    "stress",
    "stress_rotation",
    "stress_total_pressure",
    "rotation_displacement",
    "rotation_rotation",
    "solid_mass_displacement",
    "solid_mass_total_pressure",
]
BOUND_MATRICES = [
    "bound_stress",
    "bound_rotation_displacement",
    "bound_mass_displacement",
]
DIRICHLET, NEUMANN, ROBIN, INTERNAL = 0, 1, 2, -1


def perturb_interior_nodes(g: pp.Grid, amplitude: float, seed: int) -> pp.Grid:
    """Move the nodes that are not on the boundary of the box by up to `amplitude` times
    the mesh size (estimated from the number of nodes) in each coordinate."""
    rng = np.random.default_rng(seed)
    lengths = g.nodes.max(axis=1)
    h = lengths[: g.dim] / (g.num_nodes ** (1 / g.dim) - 1)
    for d in range(g.dim):
        interior = (g.nodes[d] > 1e-12) & (g.nodes[d] < lengths[d] - 1e-12)
        shift = amplitude * h[d] * rng.uniform(-1, 1, g.num_nodes)
        g.nodes[d, interior] += shift[interior]
    return g


def polygon_grid(nodes: np.ndarray, cells: list[list[int]]) -> pp.Grid:
    """A 2d grid from nodes (2 x num_nodes) and convex cells, each a counter-clockwise
    list of node indices. The cells may have different numbers of nodes."""
    nodes = np.vstack([nodes, np.zeros(nodes.shape[1])])
    faces: dict[tuple[int, int], int] = {}
    for cell in cells:
        for a, b in zip(cell, cell[1:] + cell[:1]):
            faces.setdefault((min(a, b), max(a, b)), len(faces))
    fn_rows, fn_cols = [], []
    for (a, b), f in faces.items():
        fn_rows += [a, b]
        fn_cols += [f, f]
    face_nodes = sps.csc_array(
        (np.ones(len(fn_rows), dtype=bool), (fn_rows, fn_cols)),
        shape=(nodes.shape[1], len(faces)),
    )
    # With the nodes of a face in increasing order, the face normal is the tangent
    # (end - start) rotated clockwise. The sign of a face in a cell is +1 if the normal
    # points out of the cell.
    cf_rows, cf_cols, cf_data = [], [], []
    for c, cell in enumerate(cells):
        centre = nodes[:2, cell].mean(axis=1)
        for a, b in zip(cell, cell[1:] + cell[:1]):
            lo, hi = min(a, b), max(a, b)
            tangent = nodes[:2, hi] - nodes[:2, lo]
            normal = np.array([tangent[1], -tangent[0]])
            midpoint = 0.5 * (nodes[:2, lo] + nodes[:2, hi])
            cf_rows.append(faces[(lo, hi)])
            cf_cols.append(c)
            cf_data.append(1 if normal @ (midpoint - centre) > 0 else -1)
    cell_faces = sps.csc_array(
        (cf_data, (cf_rows, cf_cols)), shape=(len(faces), len(cells))
    )
    return pp.Grid(2, nodes, face_nodes, cell_faces, "polygon_grid")


def mixed_2d() -> pp.Grid:
    """Three quadrilaterals, one triangle and a pentagon, all convex."""
    nodes = np.array(
        [
            [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.5, 1.5, 2.3, 2.5],
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.2, 2.0, 2.2, 1.9, 0.5],
        ]
    )
    cells = [
        [0, 1, 4, 3],  # quadrilateral
        [1, 2, 5, 4],  # quadrilateral
        [3, 4, 6],  # triangle
        [4, 5, 8, 7, 6],  # pentagon
        [2, 9, 8, 5],  # quadrilateral
    ]
    g = polygon_grid(nodes, cells)
    return g


def single_quadrilateral() -> pp.Grid:
    nodes = np.array([[0.0, 1.5, 1.2, 0.2], [0.0, 0.1, 1.0, 0.8]])
    return polygon_grid(nodes, [[0, 1, 2, 3]])


def prism_3d() -> pp.Grid:
    """Two layers of triangular prisms."""
    base = pp.StructuredTriangleGrid([2, 2], [1.0, 1.0])
    base.compute_geometry()
    g, _, _ = grid_extrusion.extrude_grid(base, np.array([0.0, 0.5, 1.2]))
    return g


def single_cell_3d() -> pp.Grid:
    return pp.CartGrid([1, 1, 1], [1.0, 2.0, 3.0])


def make_grids() -> dict[str, pp.Grid]:
    """The grids of the first reference cases (log-uniform random shear modulus)."""
    return {
        "cart_2d": pp.CartGrid([3, 2], [3.0, 2.0]),
        "tensor_2d": pp.TensorGrid(
            np.array([0.0, 0.5, 1.5, 2.0, 3.5]), np.array([0.0, 1.0, 1.25, 3.0])
        ),
        "tri_2d": pp.StructuredTriangleGrid([2, 2], [1.0, 1.0]),
        "cart_3d": pp.CartGrid([2, 2, 2], [1.0, 2.0, 1.5]),
        "tet_3d": pp.StructuredTetrahedralGrid([1, 1, 1], [1.0, 1.0, 1.0]),
    }


def make_hardening_grids() -> dict[str, pp.Grid]:
    """Grids of all types; each is written with a constant and with a contrasting shear
    modulus (cases `<name>_const` and `<name>_contrast`)."""
    return {
        "perturbed_2d": perturb_interior_nodes(
            pp.CartGrid([4, 4], [1.0, 1.0]), 0.25, 1
        ),
        "mixed_2d": mixed_2d(),
        "tri_2d_unstructured": perturb_interior_nodes(
            pp.StructuredTriangleGrid([4, 4], [1.0, 1.0]), 0.25, 2
        ),
        "prism_3d": prism_3d(),
        "perturbed_hex_3d": perturb_interior_nodes(
            pp.CartGrid([3, 3, 3], [1.0, 1.0, 1.0]), 0.2, 3
        ),
        "tet_3d_large": pp.StructuredTetrahedralGrid([2, 2, 2], [1.0, 1.0, 1.0]),
        "single_cell_2d": single_quadrilateral(),
        "single_cell_3d": single_cell_3d(),
    }


def shear_modulus(num_cells: int, seed: int) -> np.ndarray:
    """Shear modulus, log-uniform in [1e-3, 1e3]."""
    rng = np.random.default_rng(seed)
    return 10 ** rng.uniform(-3, 3, num_cells)


def contrast_shear_modulus(num_cells: int, seed: int) -> np.ndarray:
    """Shear modulus that is 1 or 1e6 in each cell, with both values present if possible."""
    rng = np.random.default_rng(seed)
    mu = rng.choice([1.0, 1e6], num_cells)
    if num_cells > 1:
        mu[0], mu[-1] = 1.0, 1e6
    return mu


def side_labels(g: pp.Grid) -> dict[int, str]:
    """Label of each boundary face by the dominant direction of its outward normal: the
    sides `x-`, `x+`, `y-`, `y+` (and `z-`, `z+` in 3d) of a box."""
    labels = {}
    cell_faces = sps.csr_array(g.cell_faces)
    for f in g.get_all_boundary_faces():
        # The sign of a face in its cell is +1 if the normal points out of the cell.
        sign = cell_faces.data[cell_faces.indptr[f]]
        outward = g.face_normals[: g.dim, f] * sign
        d = int(np.argmax(np.abs(outward)))
        labels[f] = ("xyz"[d]) + ("+" if outward[d] > 0 else "-")
    return labels


def boundary_conditions(g: pp.Grid, bc_set: str, seed: int):
    """Types (nd x num_faces, values DIRICHLET, NEUMANN, ROBIN, INTERNAL) and Robin weights (nd x
    num_faces) of a condition set, from the sides of the grid (see the module docstring).

    - neu: Dirichlet on x-, Neumann elsewhere.
    - roller: Dirichlet on x-. On y-faces Dirichlet in y, Neumann in x (and in 3d
      Dirichlet in z, so that the tangential components of the face have different types);
      on x+ Neumann in x, Dirichlet in the other components; on z-faces Dirichlet in z,
      Neumann in x and y.
    - robin: Dirichlet on x-, Robin elsewhere with weights that differ between components
      and faces (log-uniform in [0.1, 10]), and the weights 0 on one face.
    """
    nd = g.dim
    types = np.full((nd, g.num_faces), INTERNAL, dtype=int)
    types[:, g.get_all_boundary_faces()] = DIRICHLET
    weights = np.zeros((nd, g.num_faces))
    rng = np.random.default_rng(seed)
    labels = side_labels(g)
    zero_weight_face = None
    for f, side in labels.items():
        if side == "x-":
            continue
        if bc_set == "neu":
            types[:, f] = NEUMANN
        elif bc_set == "roller":
            if side[0] == "y":
                types[:, f] = [NEUMANN, DIRICHLET, DIRICHLET][:nd]
            elif side == "x+":
                types[:, f] = [NEUMANN, DIRICHLET, DIRICHLET][:nd]
            else:
                types[:, f] = NEUMANN
                types[2, f] = DIRICHLET
        elif bc_set == "robin":
            types[:, f] = ROBIN
            if zero_weight_face is None:
                zero_weight_face = f
            else:
                weights[:, f] = 10 ** rng.uniform(-1, 1, nd)
        else:
            raise ValueError(bc_set)
    return types, weights


def discretize(
    g: pp.Grid,
    mu: np.ndarray,
    bc_types: np.ndarray | None = None,
    robin_weight: np.ndarray | None = None,
) -> dict[str, sps.coo_array]:
    """Run `pp.Tpsa` with Dirichlet conditions on all boundary faces, or with the given
    types and Robin weights (nd x num_faces)."""
    bc = pp.BoundaryConditionVectorial(g, g.get_all_boundary_faces(), "dir")
    if bc_types is not None:
        bc.is_dir[:] = bc_types == DIRICHLET
        bc.is_neu[:] = bc_types == NEUMANN
        bc.is_rob[:] = bc_types == ROBIN
        for a in range(g.dim):
            bc.robin_weight[a, a] = robin_weight[a]
    data = {
        pp.PARAMETERS: {
            KEYWORD: {
                "fourth_order_tensor": pp.FourthOrderTensor(mu, mu),
                "bc": bc,
            }
        },
        pp.DISCRETIZATION_MATRICES: {KEYWORD: {}},
    }
    discr = pp.Tpsa(KEYWORD)
    # A Robin weight 0 gives an infinite Robin transmissibility coefficient in PorePy, 1 /
    # alpha, which enters as 2 |k| / (... + inf) = 0.
    with np.errstate(divide="ignore"):
        discr.discretize(g, data)
    mats = data[pp.DISCRETIZATION_MATRICES][KEYWORD]
    names = MATRICES + (BOUND_MATRICES if bc_types is not None else [])
    return {name: sps.coo_array(mats[name]) for name in names}


def _array(f, name: str, a: np.ndarray) -> None:
    a = np.atleast_2d(a.T).T if a.ndim == 1 else a
    f.write(f"{name} {a.shape[0]} {a.shape[1]}\n")
    for row in a:
        f.write(" ".join(f"{x:.17g}" for x in row) + "\n")


def _sparse(f, name: str, m: sps.coo_array) -> None:
    f.write(f"{name} {m.shape[0]} {m.shape[1]} {m.nnz}\n")
    for r, c, v in zip(m.row, m.col, m.data):
        f.write(f"{r} {c} {v:.17g}\n")


def write_case(
    path: Path,
    g: pp.Grid,
    mu: np.ndarray,
    mats: dict,
    bc: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    """Write one case. Two-dimensional grids are written with x and y coordinates. With
    `bc` = (types, Robin weights), the conditions and the boundary matrices follow."""
    nd = g.dim
    with open(path, "w") as f:
        f.write(f"porepy {pp.__version__}\n")
        f.write(f"dim {nd}\n")
        _array(f, "nodes", g.nodes[:nd].T)
        _sparse(f, "cell_faces", sps.coo_array(g.cell_faces))
        _sparse(f, "face_nodes", sps.coo_array(g.face_nodes))
        _array(f, "mu", mu)
        _array(f, "face_areas", g.face_areas)
        _array(f, "face_normals", g.face_normals[:nd].T)
        _array(f, "face_centers", g.face_centers[:nd].T)
        _array(f, "cell_centers", g.cell_centers[:nd].T)
        _array(f, "cell_volumes", g.cell_volumes)
        for name in MATRICES:
            _sparse(f, name, mats[name])
        if bc is not None:
            _array(f, "bc", bc[0].ravel("F").astype(float))
            _array(f, "robin_weight", bc[1].ravel("F"))
            for name in BOUND_MATRICES:
                _sparse(f, name, mats[name])


def make_cases() -> dict[str, tuple[pp.Grid, np.ndarray]]:
    """All cases: name -> (grid with geometry, shear modulus)."""
    cases = {}
    for i, (name, g) in enumerate(make_grids().items()):
        g.compute_geometry()
        cases[name] = (g, shear_modulus(g.num_cells, seed=i))
    for i, (name, g) in enumerate(make_hardening_grids().items()):
        g.compute_geometry()
        cases[f"{name}_const"] = (g, np.full(g.num_cells, 3.0))
        cases[f"{name}_contrast"] = (
            g,
            contrast_shear_modulus(g.num_cells, seed=100 + i),
        )
    return cases


def rotate(g: pp.Grid, axis: np.ndarray, angle: float) -> pp.Grid:
    """Rotate the nodes of g about the axis (Rodrigues' formula) and recompute the
    geometry. Face and cell numbering are unchanged."""
    axis = axis / np.linalg.norm(axis)
    K = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    g.nodes = R @ g.nodes
    g.compute_geometry()
    return g


def make_bc_grids() -> dict[str, pp.Grid]:
    """Grids of the cases with boundary conditions; the rotated grids are rotated after
    the sides have been labelled (see make_bc_cases)."""
    return {
        "cart_2d": pp.CartGrid([3, 2], [3.0, 2.0]),
        "tensor_2d": pp.TensorGrid(
            np.array([0.0, 0.5, 1.5, 2.0, 3.5]), np.array([0.0, 1.0, 1.25, 3.0])
        ),
        "tri_2d": pp.StructuredTriangleGrid([2, 2], [1.0, 1.0]),
        "mixed_2d": mixed_2d(),
        "cart_3d": pp.CartGrid([2, 2, 2], [1.0, 2.0, 1.5]),
        "prism_3d": prism_3d(),
        "tet_3d": pp.StructuredTetrahedralGrid([1, 1, 1], [1.0, 1.0, 1.0]),
        "rotated_2d": pp.CartGrid([3, 2], [3.0, 2.0]),
        "rotated_3d": pp.CartGrid([2, 2, 2], [1.0, 2.0, 1.5]),
    }


# Condition sets of each grid of make_bc_grids.
BC_SETS = {
    "cart_2d": ["neu", "roller", "robin"],
    "tensor_2d": ["roller"],
    "tri_2d": ["neu", "roller"],
    "mixed_2d": ["neu", "robin"],
    "cart_3d": ["neu", "roller", "robin"],
    "prism_3d": ["roller"],
    "tet_3d": ["neu"],
    "rotated_2d": ["roller", "robin"],
    "rotated_3d": ["neu", "roller", "robin"],
}


def make_bc_cases() -> dict:
    """Cases with boundary conditions: name -> (grid, shear modulus, types, Robin weights).
    The sides of the rotated grids are those of the unrotated box. Every `roller` case in
    3d has faces whose tangential components have different types."""
    cases = {}
    for i, (grid_name, g) in enumerate(make_bc_grids().items()):
        g.compute_geometry()
        for j, bc_set in enumerate(BC_SETS[grid_name]):
            types, weights = boundary_conditions(g, bc_set, seed=10 * i + j)
            if bc_set == "robin":
                # PorePy computes the Robin weight of the rotation as 1 - Xi, which loses
                # accuracy when alpha << 2 mu / delta; keep the contrast moderate.
                mu = 10 ** np.random.default_rng(400 + i).uniform(-1, 1, g.num_cells)
            elif j % 2:
                mu = contrast_shear_modulus(g.num_cells, seed=200 + i)
            else:
                mu = shear_modulus(g.num_cells, seed=300 + i)
            cases[f"{grid_name}_{bc_set}"] = (g, mu, types, weights)
        if grid_name.startswith("rotated"):
            # The geometry is recomputed after the conditions are set on the box.
            angle = np.pi / 6
            axis = np.array([0.0, 0.0, 1.0] if g.dim == 2 else [1.0, 2.0, 3.0])
            for bc_set in BC_SETS[grid_name]:
                case = cases[f"{grid_name}_{bc_set}"]
                cases[f"{grid_name}_{bc_set}"] = (
                    rotate_copy(case[0], axis, angle),
                ) + case[1:]
    for name, (g, _, types, _) in cases.items():
        if name.endswith("roller") and g.dim == 3:
            assert has_mixed_tangential_face(g, types), name
    return cases


def rotate_copy(g: pp.Grid, axis: np.ndarray, angle: float) -> pp.Grid:
    h = g.copy()
    return rotate(h, axis, angle)


def has_mixed_tangential_face(g: pp.Grid, types: np.ndarray) -> bool:
    """True if some boundary face has Dirichlet and Neumann among the two components
    other than the one closest to its normal."""
    for f in g.get_all_boundary_faces():
        closest = int(np.argmax(np.abs(g.face_normals[: g.dim, f])))
        tangential = {types[a, f] for a in range(g.dim) if a != closest}
        if {DIRICHLET, NEUMANN} <= tangential:
            return True
    return False


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, (g, mu) in make_cases().items():
        write_case(out / f"{name}.txt", g, mu, discretize(g, mu))
    for name, (g, mu, types, weights) in make_bc_cases().items():
        write_case(
            out / f"{name}.txt",
            g,
            mu,
            discretize(g, mu, types, weights),
            (types, weights),
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
