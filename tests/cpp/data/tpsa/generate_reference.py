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


def make_grids() -> dict[str, pp.Grid]:
    """The grids of the reference cases."""
    return {
        "cart_2d": pp.CartGrid([3, 2], [3.0, 2.0]),
        "tensor_2d": pp.TensorGrid(
            np.array([0.0, 0.5, 1.5, 2.0, 3.5]), np.array([0.0, 1.0, 1.25, 3.0])
        ),
        "tri_2d": pp.StructuredTriangleGrid([2, 2], [1.0, 1.0]),
        "cart_3d": pp.CartGrid([2, 2, 2], [1.0, 2.0, 1.5]),
        "tet_3d": pp.StructuredTetrahedralGrid([1, 1, 1], [1.0, 1.0, 1.0]),
    }


def shear_modulus(num_cells: int, seed: int) -> np.ndarray:
    """Shear modulus, log-uniform in [1e-3, 1e3]."""
    rng = np.random.default_rng(seed)
    return 10 ** rng.uniform(-3, 3, num_cells)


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


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for i, (name, g) in enumerate(make_grids().items()):
        g.compute_geometry()
        mu = shear_modulus(g.num_cells, seed=i)
        write_case(out / f"{name}.txt", g, mu, discretize(g, mu))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
