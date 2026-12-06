"""Property tests for mpxa.Tpfa and mpxa.Mpfa called through the PorePy interface.

The properties need no reference implementation (see tests/cpp/test_fv_properties.cpp
for the same properties in C++):

- Consistency: for a linear pressure p(x) = a.x + c, with boundary data taken from p,
  the discrete flux is the exact flux -n_f^T K a on every face, and the reconstructed
  boundary pressure is p(x_f).
- Hydrostatic equilibrium: for p = b.x and the vector source b, the total flux is
  zero, and the reconstructed boundary pressure is p(x_f).

MPFA has these properties on any grid and tensor. TPFA only on K-orthogonal grids
(Cartesian grid, diagonal tensor). The exact flux of a linear field is continuous
across a face only if K is the same in both cells, so consistency is tested with a
tensor that is the same in all cells, while hydrostatic equilibrium, which holds for any
K, is tested with random cell-wise tensors with a contrast of 1e3.

The tensors have distinct diagonal entries (and, if full, non-zero off-diagonals),
which is the class that the tensor conversion of the bridge handles.

Grids of dimension below 3 are embedded in 3d. For these, PorePy projects the tensor on
the tangent space of the grid, so the exact flux is -n_f^T K P a with P the projection
onto that space.

The test assumes that PorePy is installed.
"""

import numpy as np
import porepy as pp
import pytest

import mpxa

KEY = "flow"

# Relative tolerance for the identities below. The part of the error that comes from the
# floating point arithmetic is about 1e-14 for these grids and contrasts.
TOL = 1e-12


# ----------------------------------------------------------------------------------
# Grids
# ----------------------------------------------------------------------------------


def _rotation(angle_x: float, angle_z: float) -> np.ndarray:
    cx, sx = np.cos(angle_x), np.sin(angle_x)
    cz, sz = np.cos(angle_z), np.sin(angle_z)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rot_z @ rot_x


def _perturb_interior_nodes(g: pp.Grid, lengths, amplitude: float, seed: int) -> None:
    """Move the nodes in the interior of the box [0, lengths], in the directions
    where they are interior, by at most amplitude times the mesh size."""
    rng = np.random.default_rng(seed)
    for d, length in enumerate(lengths):
        x = g.nodes[d]
        h = length / (len(np.unique(np.round(x, 12))) - 1)
        interior = (x > 1e-12) & (x < length - 1e-12)
        shift = amplitude * h * rng.uniform(-1, 1, g.num_nodes)
        g.nodes[d, interior] += shift[interior]


def _perturbed_2d() -> pp.Grid:
    g = pp.CartGrid([5, 4], [2.0, 1.5])
    _perturb_interior_nodes(g, [2.0, 1.5], 0.25, seed=1)
    return g


def _tilted_2d() -> pp.Grid:
    """Perturbed quadrilaterals in a plane that is not aligned with the axes."""
    g = _perturbed_2d()
    g.nodes = _rotation(0.4, 0.7) @ g.nodes
    return g


def _tilted_top_3d() -> pp.Grid:
    """Hexahedra with planar faces that are not parallelepipeds: the top is tilted and
    the box is sheared."""
    g = pp.CartGrid([3, 2, 3], [1.0, 0.7, 1.3])
    g.nodes[2] *= 1 + 0.5 * g.nodes[0]
    shear = np.array([[1.0, 0.2, 0.1], [0.0, 1.0, 0.15], [0.1, 0.0, 1.0]])
    g.nodes = shear @ g.nodes
    return g


def _tilted_1d() -> pp.Grid:
    g = pp.CartGrid([5], [2.0])
    g.nodes = _rotation(0.3, 0.9) @ g.nodes
    return g


def _simplex_2d() -> pp.Grid:
    return pp.StructuredTriangleGrid([4, 3], [2.0, 1.5])


def _simplex_3d() -> pp.Grid:
    return pp.StructuredTetrahedralGrid([2, 2, 2])


def _cart_2d() -> pp.Grid:
    return pp.CartGrid([4, 3], [2.0, 1.5])


def _cart_3d() -> pp.Grid:
    return pp.CartGrid([3, 2, 3], [1.0, 0.7, 1.3])


def _cart_1d() -> pp.Grid:
    return pp.CartGrid([5], [2.0])


MPFA_GRIDS = {
    "cart_2d": _cart_2d,
    "perturbed_2d": _perturbed_2d,
    "tilted_2d": _tilted_2d,
    "simplex_2d": _simplex_2d,
    "cart_3d": _cart_3d,
    "tilted_top_3d": _tilted_top_3d,
    "simplex_3d": _simplex_3d,
    "cart_1d": _cart_1d,
    "tilted_1d": _tilted_1d,
}

# K-orthogonal grids: Cartesian, in the coordinate axes.
TPFA_GRIDS = {"cart_1d": _cart_1d, "cart_2d": _cart_2d, "cart_3d": _cart_3d}


def _make_grid(factory) -> pp.Grid:
    g = factory()
    g.compute_geometry()
    return g


# ----------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------

BC_MIXES = ["dirichlet", "neumann", "mixed"]


def _bc(g: pp.Grid, mix: str) -> pp.BoundaryCondition:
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


def _tensor(g: pp.Grid, kind: str, contrast: float = 1.0) -> pp.SecondOrderTensor:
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


def _discretize(g, discr_type, tensor, bc, ambient_dimension=3) -> dict:
    """Discretize with mpxa and return the dictionary of matrices."""
    discr = mpxa.Tpfa(KEY) if discr_type == "tpfa" else mpxa.Mpfa(KEY)
    data = {
        pp.PARAMETERS: {
            KEY: {
                "second_order_tensor": tensor,
                "bc": bc,
                "ambient_dimension": ambient_dimension,
            }
        },
        pp.DISCRETIZATION_MATRICES: {KEY: {}},
    }
    discr.discretize(g, data)
    return data[pp.DISCRETIZATION_MATRICES][KEY]


def _tangent_projection(g: pp.Grid) -> np.ndarray:
    """Projection onto the span of the grid, 3 x 3."""
    if g.dim == 3:
        return np.eye(3)
    centered = g.nodes - g.nodes.mean(axis=1)[:, None]
    basis = np.linalg.svd(centered)[0][:, : g.dim]
    return basis @ basis.T


def _tensor_matrices(tensor: pp.SecondOrderTensor) -> np.ndarray:
    """The tensors as an array of shape (num_cells, 3, 3)."""
    return np.moveaxis(tensor.values, -1, 0)


def _exact_flux(g, tensor, slope) -> np.ndarray:
    """-n_f^T K P a for all faces, with K taken from the first cell of the face. The
    stored normal of PorePy has the length of the face area."""
    P = _tangent_projection(g)
    cell_of_face = g.cell_faces.tocsr().indices[g.cell_faces.tocsr().indptr[:-1]]
    K = _tensor_matrices(tensor)[cell_of_face]
    return -np.einsum("fi,fij,j->f", g.face_normals.T, K, P @ slope)


def _boundary_data(g, tensor, bc, slope, offset) -> np.ndarray:
    """Boundary data of the linear field: its value on Dirichlet faces and the flux out
    of the domain on Neumann faces, zero on internal faces."""
    flux = _exact_flux(g, tensor, slope)
    cell_faces = g.cell_faces.tocsr()
    sign = np.asarray(cell_faces.sum(axis=1)).ravel()  # boundary face: one cell
    data = np.zeros(g.num_faces)
    data[bc.is_dir] = slope @ g.face_centers[:, bc.is_dir] + offset
    data[bc.is_neu] = sign[bc.is_neu] * flux[bc.is_neu]
    return data


def _check_close(actual, expected, scale, what):
    err = np.max(np.abs(actual - expected))
    assert err <= TOL * scale, f"{what}: error {err:.2e} for scale {scale:.2e}"


SLOPE = np.array([1.3, -0.7, 0.4])
OFFSET = 0.5


def _check_consistency(g, discr_type, tensor, bc):
    m = _discretize(g, discr_type, tensor, bc)
    p = SLOPE @ g.cell_centers + OFFSET
    boundary = _boundary_data(g, tensor, bc, SLOPE, OFFSET)

    exact = _exact_flux(g, tensor, SLOPE)
    flux = m["flux"] @ p + m["bound_flux"] @ boundary
    _check_close(flux, exact, np.max(np.abs(exact)), "flux")

    # The pressure on the boundary faces. Internal faces have no reconstruction.
    on_boundary = bc.is_dir | bc.is_neu
    p_face = m["bound_pressure_cell"] @ p + m["bound_pressure_face"] @ boundary
    expected = SLOPE @ g.face_centers + OFFSET
    _check_close(
        p_face[on_boundary],
        expected[on_boundary],
        max(1.0, np.max(np.abs(p))),
        "boundary pressure",
    )
    for name in ["bound_pressure_cell", "bound_pressure_face"]:
        internal_rows = m[name].tocsr()[~on_boundary]
        assert internal_rows.nnz == 0, f"{name} has entries on internal faces"


def _check_hydrostatic(g, discr_type, tensor, bc, ambient_dimension=3):
    m = _discretize(g, discr_type, tensor, bc, ambient_dimension)
    b = np.array([0.9, -1.1, 0.6])[:ambient_dimension]
    p = b @ g.cell_centers[:ambient_dimension]
    # Dirichlet data is the pressure; Neumann data is the total flux, which is zero.
    boundary = np.zeros(g.num_faces)
    boundary[bc.is_dir] = b @ g.face_centers[:ambient_dimension, bc.is_dir]
    # The vector source in each cell, ambient_dimension entries per cell.
    b_cells = np.tile(b, g.num_cells)

    assert m["vector_source"].shape == (g.num_faces, ambient_dimension * g.num_cells)
    vector_source_flux = m["vector_source"] @ b_cells
    scale = np.max(np.abs(vector_source_flux))
    assert scale > 0, "the vector source must have an effect"
    total = m["flux"] @ p + m["bound_flux"] @ boundary + vector_source_flux
    _check_close(total, 0.0, scale, "total flux")

    on_boundary = bc.is_dir | bc.is_neu
    p_face = (
        m["bound_pressure_cell"] @ p
        + m["bound_pressure_face"] @ boundary
        + m["bound_pressure_vector_source"] @ b_cells
    )
    expected = b @ g.face_centers[:ambient_dimension]
    _check_close(
        p_face[on_boundary],
        expected[on_boundary],
        max(1.0, np.max(np.abs(p))),
        "boundary pressure",
    )


# ----------------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------------


@pytest.mark.parametrize("grid_name", MPFA_GRIDS)
@pytest.mark.parametrize("kind", ["diagonal", "full"])
@pytest.mark.parametrize("mix", BC_MIXES)
def test_mpfa_reproduces_linear_fields(grid_name, kind, mix):
    g = _make_grid(MPFA_GRIDS[grid_name])
    _check_consistency(g, "mpfa", _tensor(g, kind), _bc(g, mix))


@pytest.mark.parametrize("grid_name", MPFA_GRIDS)
@pytest.mark.parametrize("kind", ["diagonal", "full"])
@pytest.mark.parametrize("mix", BC_MIXES)
def test_mpfa_hydrostatic_equilibrium(grid_name, kind, mix):
    g = _make_grid(MPFA_GRIDS[grid_name])
    _check_hydrostatic(g, "mpfa", _tensor(g, kind, contrast=1e3), _bc(g, mix))


@pytest.mark.parametrize("grid_name", TPFA_GRIDS)
@pytest.mark.parametrize("mix", BC_MIXES)
def test_tpfa_reproduces_linear_fields_on_k_orthogonal_grids(grid_name, mix):
    g = _make_grid(TPFA_GRIDS[grid_name])
    _check_consistency(g, "tpfa", _tensor(g, "diagonal"), _bc(g, mix))


@pytest.mark.parametrize("grid_name", TPFA_GRIDS)
@pytest.mark.parametrize("mix", BC_MIXES)
def test_tpfa_hydrostatic_equilibrium_on_k_orthogonal_grids(grid_name, mix):
    g = _make_grid(TPFA_GRIDS[grid_name])
    _check_hydrostatic(g, "tpfa", _tensor(g, "diagonal", contrast=1e3), _bc(g, mix))


@pytest.mark.parametrize("discr_type", ["tpfa", "mpfa"])
def test_hydrostatic_equilibrium_with_ambient_dimension_two(discr_type):
    """For a 2d grid in the xy-plane the vector source has two components per cell."""
    g = _make_grid(_cart_2d)
    tensor = _tensor(g, "diagonal", contrast=1e3)
    _check_hydrostatic(g, discr_type, tensor, _bc(g, "mixed"), ambient_dimension=2)
