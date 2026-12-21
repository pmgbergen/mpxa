"""Convergence of TPFA and MPFA for -div(K grad p) = f with an analytic solution.

The solution is p(x) = prod_k sin(pi x_k + phi_k) on the unit square or cube, with
fixed phases phi_k so that p and its flux are non-zero on every side. Two boundary
conditions are tested: "dirichlet" (Dirichlet data p on all sides) and "mixed"
(Dirichlet on the sides x_k = 0, Neumann on the sides x_k = 1, so that the condition
type differs between the sides meeting at a corner; the Neumann data is the exact
outward flux at the face centre). The system is assembled from the mpxa matrices
only: with the divergence D = cell_faces^T and the flux F p + B g, the pressure solves
D F p = V f - D B g, where V f is the cell integral of the source evaluated at the
cell centre.

Two errors are measured: the pressure in the discrete L2 norm (weighted by the cell
volume), and the flux in the discrete L2 norm of the normal flux density, compared
with the exact one at the face centre. Each face is weighted by its area times the
mesh size h, a volume, so that the sum over faces approximates an integral.

Rates are those of the two finest grids. MPFA is expected to be second order in the
pressure and first order in the flux on perturbed grids (Aavatsmark, multipoint
methods, Sec. 4); there is no general proof, so the thresholds are minimum values with
a margin. TPFA is tested on Cartesian grids with a diagonal tensor, where it is
consistent.

The tests are marked slow: the finest grids are too large for an unoptimised build.
"""

import numpy as np
import porepy as pp
import pytest
import scipy.sparse.linalg as spla
from fv_test_utils import perturb_interior_nodes

import mpxa

KEY = "flow"

# Phases of the exact solution, one per coordinate.
PHASES = np.array([0.3, 0.7, 1.1])

BOUNDARY_CONDITIONS = ["dirichlet", "mixed"]

pytestmark = pytest.mark.slow


def _exact(x: np.ndarray):
    """p and grad p at the points x (dim x n), and the Hessian (dim x dim x n)."""
    dim = x.shape[0]
    arg = np.pi * x + PHASES[:dim, None]
    s, c = np.sin(arg), np.cos(arg)

    def others(*skip):
        out = np.ones(x.shape[1])
        for k in range(dim):
            if k not in skip:
                out = out * s[k]
        return out

    p = others()
    grad = np.array([np.pi * c[i] * others(i) for i in range(dim)])
    hess = np.empty((dim, dim, x.shape[1]))
    for i in range(dim):
        for j in range(dim):
            if i == j:
                hess[i, j] = -(np.pi**2) * p
            else:
                hess[i, j] = np.pi**2 * c[i] * c[j] * others(i, j)
    return p, grad, hess


def _tensor_matrix(dim: int) -> np.ndarray:
    """The constant symmetric positive definite tensor, restricted to dim."""
    return np.array([[2.0, 0.7, 0.5], [0.7, 3.0, -0.4], [0.5, -0.4, 5.0]])[:dim, :dim]


def _make_tensor(g: pp.Grid, full: bool) -> pp.SecondOrderTensor:
    K = _tensor_matrix(g.dim)
    e = np.ones(g.num_cells)
    if g.dim == 2:
        if full:
            return pp.SecondOrderTensor(K[0, 0] * e, K[1, 1] * e, kxy=K[0, 1] * e)
        return pp.SecondOrderTensor(K[0, 0] * e, K[1, 1] * e)
    if full:
        return pp.SecondOrderTensor(
            K[0, 0] * e,
            K[1, 1] * e,
            K[2, 2] * e,
            kxy=K[0, 1] * e,
            kxz=K[0, 2] * e,
            kyz=K[1, 2] * e,
        )
    return pp.SecondOrderTensor(K[0, 0] * e, K[1, 1] * e, K[2, 2] * e)


def _boundary_condition(g: pp.Grid, kind: str) -> pp.BoundaryCondition:
    """Dirichlet on all boundary faces, or Dirichlet where x_k = 0 for some k and
    Neumann on the other boundary faces ("mixed")."""
    bc = pp.BoundaryCondition(g)
    boundary_faces = g.get_all_boundary_faces()
    bc.is_dir[boundary_faces] = True
    bc.is_neu[boundary_faces] = False
    if kind == "mixed":
        origin = np.any(g.face_centers[: g.dim, boundary_faces] < 1e-12, axis=0)
        neumann = boundary_faces[~origin]
        bc.is_dir[neumann] = False
        bc.is_neu[neumann] = True
    return bc


def _solve_and_measure(g: pp.Grid, discr_type: str, full: bool, kind: str):
    """Discretize, solve, and return (h, pressure error, flux error)."""
    K = _tensor_matrix(g.dim)
    if not full:
        K = np.diag(np.diag(K))
    bc = _boundary_condition(g, kind)
    discr = mpxa.Tpfa(KEY) if discr_type == "tpfa" else mpxa.Mpfa(KEY)
    data = {
        pp.PARAMETERS: {
            KEY: {
                "second_order_tensor": _make_tensor(g, full),
                "bc": bc,
                "ambient_dimension": 3,
            }
        },
        pp.DISCRETIZATION_MATRICES: {KEY: {}},
    }
    discr.discretize(g, data)
    m = data[pp.DISCRETIZATION_MATRICES][KEY]

    x_cell = g.cell_centers[: g.dim]
    x_face = g.face_centers[: g.dim]
    p_cell, _, hess = _exact(x_cell)
    source = -np.einsum("ij,ijc->c", K, hess)

    p_face, grad_face, _ = _exact(x_face)
    normal = g.face_normals[: g.dim]
    exact_flux = -np.einsum("fi,ij,jf->f", normal.T, K, grad_face)

    # Dirichlet data is p; Neumann data is the flux out of the domain. A boundary face
    # has one cell, so the sum of its cell_faces row is the sign of its normal.
    outward = np.asarray(g.cell_faces.sum(axis=1)).ravel()
    boundary = np.zeros(g.num_faces)
    boundary[bc.is_dir] = p_face[bc.is_dir]
    boundary[bc.is_neu] = (outward * exact_flux)[bc.is_neu]

    div = g.cell_faces.T.tocsr()
    system = (div @ m["flux"]).tocsc()
    rhs = g.cell_volumes * source - div @ (m["bound_flux"] @ boundary)
    p = spla.spsolve(system, rhs)

    err_p = np.sqrt(np.sum(g.cell_volumes * (p - p_cell) ** 2))

    flux = m["flux"] @ p + m["bound_flux"] @ boundary
    h = g.cell_volumes.max() ** (1 / g.dim)
    # The flux density error is (flux - exact_flux) / face_areas.
    err_q = np.sqrt(np.sum(h * (flux - exact_flux) ** 2 / g.face_areas))

    return h, err_p, err_q


def _cartesian(n: int, dim: int):
    return pp.CartGrid([n] * dim, [1.0] * dim)


def _perturbed(n: int, dim: int):
    g = pp.CartGrid([n] * dim, [1.0] * dim)
    perturb_interior_nodes(g, [1.0] * dim, 0.2, seed=100 + n)
    return g


def _smooth(n: int, dim: int):
    """Cartesian grid under a smooth map that keeps the unit square or cube."""
    g = pp.CartGrid([n] * dim, [1.0] * dim)
    x = g.nodes[:dim].copy()
    for i in range(dim):
        j = (i + 1) % dim
        g.nodes[i] = x[i] + 0.08 * np.sin(2 * np.pi * x[j]) * np.sin(np.pi * x[i])
    return g


def _triangles(n: int, dim: int):
    assert dim == 2
    return pp.StructuredTriangleGrid([n, n], [1.0, 1.0])


def _rates(factory, dim, sizes, discr_type, full, kind):
    errors = []
    for n in sizes:
        g = factory(n, dim)
        g.compute_geometry()
        errors.append(_solve_and_measure(g, discr_type, full, kind))
    h, err_p, err_q = (np.array(v) for v in zip(*errors))

    def rate(e):
        return np.log(e[-2] / e[-1]) / np.log(h[-2] / h[-1])

    return rate(err_p), rate(err_q)


SIZES = {2: [8, 16, 32, 64], 3: [4, 8, 16]}

# (grid, dimension, minimum pressure rate, minimum flux rate)
MPFA_CASES = [
    pytest.param(_cartesian, 2, 1.8, 0.9, id="cartesian_2d"),
    pytest.param(_smooth, 2, 1.8, 0.9, id="smooth_2d"),
    pytest.param(_perturbed, 2, 1.5, 0.9, id="perturbed_2d"),
    pytest.param(_triangles, 2, 1.8, 0.9, id="triangles_2d"),
    pytest.param(_cartesian, 3, 1.8, 0.9, id="cartesian_3d"),
    pytest.param(_smooth, 3, 1.8, 0.9, id="smooth_3d"),
    pytest.param(_perturbed, 3, 1.5, 0.9, id="perturbed_3d"),
]


@pytest.mark.parametrize("kind", BOUNDARY_CONDITIONS)
@pytest.mark.parametrize("factory, dim, min_rate_pressure, min_rate_flux", MPFA_CASES)
def test_mpfa_convergence_rates(factory, dim, min_rate_pressure, min_rate_flux, kind):
    rate_p, rate_q = _rates(factory, dim, SIZES[dim], "mpfa", full=True, kind=kind)
    print(
        f"MPFA {factory.__name__} {dim}d {kind}: "
        f"pressure {rate_p:.2f}, flux {rate_q:.2f}"
    )
    assert rate_p >= min_rate_pressure
    assert rate_q >= min_rate_flux


@pytest.mark.parametrize("kind", BOUNDARY_CONDITIONS)
@pytest.mark.parametrize("dim", [2, 3])
def test_tpfa_convergence_rates(dim, kind):
    rate_p, rate_q = _rates(_cartesian, dim, SIZES[dim], "tpfa", full=False, kind=kind)
    print(
        f"TPFA cartesian {dim}d {kind}: pressure rate {rate_p:.2f}, flux {rate_q:.2f}"
    )
    assert rate_p >= 1.8
    assert rate_q >= 0.9
