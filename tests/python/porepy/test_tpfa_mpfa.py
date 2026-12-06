"""Tests for the finite volume discretizations in PorePy against the mpxa bindings.

The test assumes that PorePy is installed.

"""

from typing import Callable

import porepy as pp
import numpy as np
import pytest
import mpxa

import scipy.sparse as sps

from fv_test_utils import (
    BC_MIXES,
    MPFA_GRIDS,
    make_bc,
    make_grid,
    make_tensor,
    prism_3d,
)


g_1d_along_y_axis = pp.CartGrid([2])
g_1d_along_y_axis.nodes[0] = 0
g_1d_along_y_axis.nodes[1] = np.arange(3)

g_1d_along_xyz_diagonal = pp.CartGrid([2])
g_1d_along_xyz_diagonal.nodes[1] = np.arange(3)
g_1d_along_xyz_diagonal.nodes[2] = 2 * np.arange(3)


g_2d_in_yz_plane = pp.CartGrid([2, 2])
g_2d_in_yz_plane.nodes[2] = g_2d_in_yz_plane.nodes[0].copy()
g_2d_in_yz_plane.nodes[0] = 0


@pytest.fixture(
    scope="module",
    params=[
        pp.CartGrid(np.array([3, 3])),  # 2D cartesian grid.
        pp.CartGrid(np.array([3, 3, 3])),  # 3D cartesian grid.
        pp.StructuredTriangleGrid(np.array([3, 3])),  # 2D simplex grid.
        pp.StructuredTetrahedralGrid(np.array([3, 3, 3])),  # 3D simplex grid.
        pp.TensorGrid(x=np.linspace(0, 3, num=10, endpoint=True)),  # 1D line grid.
        pp.PointGrid(pt=np.array([0.5, 0.5, 0.5])),  # 0D point grid.
        g_2d_in_yz_plane,
        g_1d_along_y_axis,
        g_1d_along_xyz_diagonal,
    ],
)
def grid_pp(request) -> pp.Grid:
    grid = request.param
    grid.compute_geometry()
    return grid


def isotropic_tensor(g: pp.Grid):
    num_cells = g.num_cells
    e = np.ones(num_cells)
    return pp.SecondOrderTensor(e)


def anisotropic_tensor(g: pp.Grid):
    num_cells = g.num_cells
    e = np.ones(num_cells)
    return pp.SecondOrderTensor(e, 2 * e, 3 * e)


def full_tensor(g: pp.Grid):
    num_cells = g.num_cells
    e = np.ones(num_cells)
    return pp.SecondOrderTensor(e, 2 * e, 3 * e, 0.1 * e, 0.2 * e, 0.3 * e)


_BOUNDARY_ONLY = [
    "bound_pressure_face",
    "bound_pressure_cell",
    "bound_pressure_vector_source",
]

ATTRIBUTES = [
    "flux",
    "bound_flux",
    "bound_pressure_face",
    "bound_pressure_cell",
    "vector_source",
    "bound_pressure_vector_source",
]


def _compare_matrices(m_0: sps.csr_matrix, m_1: sps.csr_matrix):
    """Compare two matrices for equality."""

    assert m_0.shape == m_1.shape, f"Shape mismatch: {m_0.shape} vs {m_1.shape}"
    diff = m_0 - m_1
    np.testing.assert_allclose(diff.data, 0, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize(
    "tensor_func",
    [
        isotropic_tensor,
        anisotropic_tensor,
        full_tensor,
    ],
)
@pytest.mark.parametrize("discr_type", ["tpfa", "mpfa"])
# Note that the C++ code always treats the ambient dimension as 3 (even for a 2D / 1D
# grid). We test that the code works consistently, regardless of the ambient dimension.
@pytest.mark.parametrize("ambient_dimension", [2, 3])
def test_tpfa_mpfa_discretization(
    grid_pp: pp.Grid,
    tensor_func: Callable[[pp.Grid], pp.SecondOrderTensor],
    discr_type: str,
    ambient_dimension: int,
):
    if ambient_dimension == 2 and grid_pp.dim == 3:
        # ambient_dimension == 2 and grid dimension == 3 does not make sense.
        pytest.skip("Unrealistic combination of parameters")
    elif ambient_dimension == 2 and np.any(grid_pp.nodes[2] > 1e-3):
        pytest.skip("The grid is embedded in 3d, so the ambient dimension cannot be 2.")

    K_pp = tensor_func(grid_pp)
    bc_pp = pp.BoundaryCondition(grid_pp)
    # Setting non-trivial boundary conditions for grids with dim > 0.

    # Observation: something is wrong in treatment of Dirichlet bc for tpfa. It happens
    # with anisotropic and general tensor (isotropic is ok).
    if grid_pp.dim > 0:
        # Each second boundary face is Dirichlet, others - Neumann.
        boundary_faces = grid_pp.get_all_boundary_faces()
        bc_pp.is_dir[boundary_faces[::2]] = True
        bc_pp.is_neu[boundary_faces[::2]] = False

    key = "flow"

    if discr_type == "tpfa":
        discr_pp = pp.Tpfa(key)
    elif discr_type == "mpfa":
        discr_pp = pp.Mpfa(key)

    # Set the parameters for the discretization.
    data_pp = {
        pp.PARAMETERS: {
            key: {
                "second_order_tensor": K_pp,
                "bc": bc_pp,
                "ambient_dimension": ambient_dimension,
            }
        },
        pp.DISCRETIZATION_MATRICES: {key: {}},
    }
    discr_pp.discretize(grid_pp, data_pp)

    if discr_type == "tpfa":
        discr_cpp = mpxa.Tpfa(key)
    elif discr_type == "mpfa":
        discr_cpp = mpxa.Mpfa(key)
    data_cpp = {
        pp.PARAMETERS: {
            key: {
                "second_order_tensor": K_pp,
                "bc": bc_pp,
                "ambient_dimension": ambient_dimension,
            }
        },
        pp.DISCRETIZATION_MATRICES: {key: {}},
    }

    discr_cpp.discretize(grid_pp, data_cpp)

    for attribute in [
        "flux",
        "bound_flux",
        "bound_pressure_face",
        "bound_pressure_cell",
        "vector_source",
        "bound_pressure_vector_source",
    ]:
        m_pp = data_pp[pp.DISCRETIZATION_MATRICES][key][attribute]
        m_cpp = data_cpp[pp.DISCRETIZATION_MATRICES][key][attribute]

        # The mpxa implementation does not provide reconstruction of the flux on internal
        # faces, so we set the internal face values to zero also in the PorePy
        # implementation.
        internal_face = np.logical_not(grid_pp.tags["domain_boundary_faces"])
        # The mpxa matrices must be empty there, so that zeroing the PorePy rows below
        # cannot hide non-zero entries of mpxa.
        if attribute in _BOUNDARY_ONLY:
            assert abs(m_cpp.tocsr()[internal_face]).nnz == 0
        if (
            attribute == "bound_pressure_cell"
            or attribute == "bound_pressure_face"
            or attribute == "bound_pressure_vector_source"
        ):
            m_pp[internal_face, :] = 0.0

        _compare_matrices(m_pp, m_cpp)


def _discretize(discr, g, tensor, bc, ambient_dimension=3) -> dict:
    """Discretize with `discr`, a PorePy or an mpxa object, and return the matrices."""
    data = {
        pp.PARAMETERS: {
            discr.keyword: {
                "second_order_tensor": tensor,
                "bc": bc,
                "ambient_dimension": ambient_dimension,
            }
        },
        pp.DISCRETIZATION_MATRICES: {discr.keyword: {}},
    }
    discr.discretize(g, data)
    return data[pp.DISCRETIZATION_MATRICES][discr.keyword]


def _new_discr(library: str, discr_type: str):
    module = pp if library == "porepy" else mpxa
    return (module.Tpfa if discr_type == "tpfa" else module.Mpfa)("flow")


def _assert_close_to_porepy(m_cpp: dict, m_pp: dict, g: pp.Grid, rtol: float = 1e-13):
    """All matrices agree to rtol times the largest entry of the PorePy matrix.

    Entries that are zero in exact arithmetic are of order 1e-16 in one implementation
    and exactly zero in the other; relative to the largest entry this is negligible.
    """
    internal = np.logical_not(g.tags["domain_boundary_faces"])
    for attribute in ATTRIBUTES:
        ref = m_pp[attribute].tocsr()
        if attribute in _BOUNDARY_ONLY:
            # mpxa does not reconstruct the pressure on internal faces.
            ref = sps.diags((~internal).astype(float)) @ ref
        diff = abs(m_cpp[attribute] - ref)
        scale = abs(ref).max() if ref.nnz else 1.0
        if attribute in _BOUNDARY_ONLY:
            # With Dirichlet conditions only, the cell and vector source weights are
            # zero in exact arithmetic and both implementations have round-off entries,
            # so the reference scale is meaningless. Genuine entries are 1e-2 or larger.
            scale = max(scale, 1e-2)
        assert m_cpp[attribute].shape == ref.shape
        assert diff.max() <= rtol * scale, (
            f"{attribute}: {diff.max():.2e} vs {scale:.2e}"
        )


@pytest.mark.parametrize("discr_type", ["tpfa", "mpfa"])
@pytest.mark.parametrize("mix", BC_MIXES)
@pytest.mark.parametrize(
    "kind, contrast",
    [("diagonal", 1.0), ("full", 1.0), ("full", 1e3)],
    ids=["diagonal", "full", "full-contrast"],
)
@pytest.mark.parametrize("grid_name", MPFA_GRIDS)
def test_agreement_with_porepy_for_boundary_mixes_and_tensors(
    grid_name, kind, contrast, mix, discr_type
):
    """Boundary conditions of one type only, constant and cell-wise varying tensors with
    contrast, on grids that are perturbed, tilted or not aligned with the axes."""
    g = make_grid(MPFA_GRIDS[grid_name])
    tensor = make_tensor(g, kind, contrast)
    bc = make_bc(g, mix)
    m_pp = _discretize(_new_discr("porepy", discr_type), g, tensor, bc)
    m_cpp = _discretize(_new_discr("mpxa", discr_type), g, tensor, bc)
    _assert_close_to_porepy(m_cpp, m_pp, g, rtol=1e-13)


def _tensor_from_components(g: pp.Grid, scale: float, **components):
    """Constant tensor with the given components (kxx, kyy, kzz, kxy, kxz, kyz), all
    multiplied by scale. Components that are not given are zero (kzz is 1 in 2d)."""
    ones = np.ones(g.num_cells) * scale
    return pp.SecondOrderTensor(**{k: v * ones for k, v in components.items()})


# Tensors whose structure the conversion to mpxa must preserve: components that are
# equal in some pairs only, a single off-diagonal component, and tiny magnitudes.
_TENSORS_3D = {
    "xx=yy!=zz": dict(kxx=1.0, kyy=1.0, kzz=5.0),
    "xx=zz!=yy": dict(kxx=1.0, kyy=5.0, kzz=1.0),
    "yy=zz!=xx": dict(kxx=5.0, kyy=1.0, kzz=1.0),
    "only-xy": dict(kxx=2.0, kyy=3.0, kzz=5.0, kxy=0.7),
    "only-xz": dict(kxx=2.0, kyy=3.0, kzz=5.0, kxz=0.5),
    "only-yz": dict(kxx=2.0, kyy=3.0, kzz=5.0, kyz=-0.9),
    "tiny-offdiagonal": dict(kxx=1.0, kyy=1.0, kzz=1.0, kxy=1e-9),
}
_TENSORS_2D = {
    "xx=yy": dict(kxx=1.0, kyy=1.0),
    "diagonal": dict(kxx=2.0, kyy=3.0),
    "full": dict(kxx=2.0, kyy=3.0, kxy=0.7),
    "tiny-offdiagonal": dict(kxx=1.0, kyy=1.0, kxy=1e-9),
}


@pytest.mark.parametrize("discr_type", ["tpfa", "mpfa"])
@pytest.mark.parametrize("scale", [1.0, 1e-12])
@pytest.mark.parametrize(
    "grid_name, components",
    [("cart_3d", c) for c in _TENSORS_3D.values()]
    + [("simplex_3d", c) for c in _TENSORS_3D.values()]
    + [("perturbed_2d", c) for c in _TENSORS_2D.values()],
    ids=[f"cart_3d-{n}" for n in _TENSORS_3D]
    + [f"simplex_3d-{n}" for n in _TENSORS_3D]
    + [f"perturbed_2d-{n}" for n in _TENSORS_2D],
)
def test_tensor_structure_is_preserved_by_conversion(
    grid_name, components, scale, discr_type
):
    """The conversion chooses isotropic, diagonal or full storage from the tensor. It
    must never drop a component, however small the values are in absolute terms."""
    g = make_grid(MPFA_GRIDS[grid_name])
    tensor = _tensor_from_components(g, scale, **components)
    bc = make_bc(g, "mixed")
    m_pp = _discretize(_new_discr("porepy", discr_type), g, tensor, bc)
    m_cpp = _discretize(_new_discr("mpxa", discr_type), g, tensor, bc)
    _assert_close_to_porepy(m_cpp, m_pp, g, rtol=1e-13)


@pytest.mark.parametrize("kind", ["diagonal", "full"])
def test_dirichlet_boundary_pressure_on_prisms_agrees_with_porepy(kind):
    """Grids with triangle and quadrilateral faces: the Dirichlet boundary pressure
    reconstruction agrees with PorePy. (The flux matrices differ on these grids.)"""
    g = make_grid(prism_3d)
    tensor = make_tensor(g, kind)
    bc = make_bc(g, "dirichlet")
    m_pp = _discretize(_new_discr("porepy", "mpfa"), g, tensor, bc)
    m_cpp = _discretize(_new_discr("mpxa", "mpfa"), g, tensor, bc)
    boundary = g.tags["domain_boundary_faces"]
    for attribute in ["bound_pressure_face", "bound_pressure_cell"]:
        ref = m_pp[attribute].tocsr()
        ref = sps.diags(boundary.astype(float)) @ ref
        diff = abs(m_cpp[attribute] - ref).max()
        assert diff <= 1e-13 * max(abs(ref).max(), 1e-2), f"{attribute}: {diff:.2e}"


@pytest.mark.parametrize("discr_type", ["tpfa", "mpfa"])
@pytest.mark.parametrize("grid_name", ["cart_2d", "perturbed_2d", "simplex_3d"])
def test_rediscretization_with_new_data(grid_name, discr_type):
    """Discretizing again with a new tensor and new boundary conditions, with the same
    discretization object and data dictionary, gives what a fresh discretization gives."""
    g = make_grid(MPFA_GRIDS[grid_name])
    discr = _new_discr("mpxa", discr_type)
    data = {
        pp.PARAMETERS: {
            "flow": {
                "second_order_tensor": make_tensor(g, "full", 1e2),
                "bc": make_bc(g, "mixed"),
                "ambient_dimension": 3,
            }
        },
        pp.DISCRETIZATION_MATRICES: {"flow": {}},
    }
    discr.discretize(g, data)
    first = {k: v.copy() for k, v in data[pp.DISCRETIZATION_MATRICES]["flow"].items()}

    tensor = make_tensor(g, "diagonal", 10.0)
    bc = make_bc(g, "dirichlet")
    data[pp.PARAMETERS]["flow"]["second_order_tensor"] = tensor
    data[pp.PARAMETERS]["flow"]["bc"] = bc
    discr.discretize(g, data)
    again = data[pp.DISCRETIZATION_MATRICES]["flow"]

    fresh = _discretize(_new_discr("mpxa", discr_type), g, tensor, bc)
    reference = _discretize(_new_discr("porepy", discr_type), g, tensor, bc)
    for attribute in ATTRIBUTES:
        assert abs(again[attribute] - fresh[attribute]).max() == 0.0, attribute
    # The new data really changed the result.
    assert abs(again["flux"] - first["flux"]).max() > 1e-3
    assert abs(again["bound_flux"] - first["bound_flux"]).max() > 1e-3
    _assert_close_to_porepy(again, reference, g, rtol=1e-12)


@pytest.mark.parametrize("discr_type", ["tpfa", "mpfa"])
def test_robin_boundary_condition_raises_in_python(discr_type):
    """Robin conditions are not implemented; this must surface as an exception."""
    g = make_grid(MPFA_GRIDS["cart_2d"])
    faces = g.get_boundary_faces()
    labels = ["dir"] * len(faces)
    labels[1] = "rob"
    bc = pp.BoundaryCondition(g, faces, labels)
    with pytest.raises(RuntimeError, match="Robin"):
        _discretize(_new_discr("mpxa", discr_type), g, make_tensor(g, "full"), bc)
