"""Generate reference data for the TPSA tests from PorePy's `Tpsa`.

For each test grid the script writes `<name>.txt` in the output directory (default: the
directory of this script): the grid (topology and PorePy's geometry), the shear modulus and
the seven face matrices of `pp.Tpsa` with homogeneous Dirichlet conditions on all boundary
faces. The C++ tests read these files (tests/cpp/tpsa_reference.cpp).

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


def discretize(g: pp.Grid, mu: np.ndarray) -> dict[str, sps.coo_array]:
    """Run `pp.Tpsa` with Dirichlet conditions on all boundary faces."""
    bc = pp.BoundaryConditionVectorial(g, g.get_all_boundary_faces(), "dir")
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
    discr.discretize(g, data)
    mats = data[pp.DISCRETIZATION_MATRICES][KEYWORD]
    return {name: sps.coo_array(mats[name]) for name in MATRICES}


def _array(f, name: str, a: np.ndarray) -> None:
    a = np.atleast_2d(a.T).T if a.ndim == 1 else a
    f.write(f"{name} {a.shape[0]} {a.shape[1]}\n")
    for row in a:
        f.write(" ".join(f"{x:.17g}" for x in row) + "\n")


def _sparse(f, name: str, m: sps.coo_array) -> None:
    f.write(f"{name} {m.shape[0]} {m.shape[1]} {m.nnz}\n")
    for r, c, v in zip(m.row, m.col, m.data):
        f.write(f"{r} {c} {v:.17g}\n")


def write_case(path: Path, g: pp.Grid, mu: np.ndarray, mats: dict) -> None:
    """Write one case. Two-dimensional grids are written with x and y coordinates."""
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


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, (g, mu) in make_cases().items():
        write_case(out / f"{name}.txt", g, mu, discretize(g, mu))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
