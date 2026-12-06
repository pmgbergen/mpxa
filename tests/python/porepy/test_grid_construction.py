import numpy as np
import porepy as pp
import pytest

import mpxa
from fv_test_utils import (
    cart_1d,
    make_grid,
    perturbed_2d,
    simplex_2d,
    prism_3d,
    rotated_cart_3d,
    sheared_cart_3d,
    simplex_3d,
    tilted_top_3d,
)


@pytest.fixture(scope="module")
def grids_2d():
    """Fixture to construct the grids and their porepy counterparts."""
    g_pp = pp.CartGrid(np.array([3, 3]))
    g_pp.compute_geometry()
    g = mpxa.convert_grid_to_mpxa(g_pp)

    return (g, g_pp)


@pytest.fixture(scope="module")
def grids_3d():
    g_3d_pp = pp.CartGrid(np.array([3, 3, 3]))
    g_3d_pp.compute_geometry()
    g_3d = mpxa.convert_grid_to_mpxa(g_3d_pp)
    return (g_3d, g_3d_pp)


@pytest.mark.parametrize("grid_func", ["grids_2d", "grids_3d"])
def test_cell_volumes(grid_func, request):
    """Test the cell volumes of the grid."""
    g, g_pp = request.getfixturevalue(grid_func)
    for i in range(g_pp.num_cells):
        assert np.allclose(g.cell_volume(i), g_pp.cell_volumes[i])


@pytest.mark.parametrize("grid_func", ["grids_2d", "grids_3d"])
def test_face_areas(grid_func, request):
    """Test the face areas of the grid."""
    g, g_pp = request.getfixturevalue(grid_func)
    for i in range(g_pp.num_faces):
        assert np.allclose(g.face_area(i), g_pp.face_areas[i])


@pytest.mark.parametrize("grid_func", ["grids_2d", "grids_3d"])
def test_face_normals(grid_func, request):
    """Test the face normals of the grid."""
    g, g_pp = request.getfixturevalue(grid_func)
    for i in range(g_pp.num_faces):
        assert np.allclose(g.face_normal(i), g_pp.face_normals[:, i])


@pytest.mark.parametrize("grid_func", ["grids_2d", "grids_3d"])
def test_nodes(grid_func, request):
    """Test the nodes of the grid."""
    g, g_pp = request.getfixturevalue(grid_func)
    assert np.allclose(g.nodes(), g_pp.nodes.T)


@pytest.mark.parametrize("grid_func", ["grids_2d", "grids_3d"])
def test_cell_centers(grid_func, request):
    """Test the cell centers of the grid."""
    g, g_pp = request.getfixturevalue(grid_func)
    for i in range(g_pp.num_cells):
        assert np.allclose(g.cell_center(i), g_pp.cell_centers[:, i])


# Topology
def _faces_of_node(g_pp, node):
    """Get the faces of a node."""
    return np.where(np.squeeze(g_pp.face_nodes[node].toarray()))[0]


def _nodes_of_face(g_pp, face):
    """Get the nodes of a face."""
    return np.where(np.squeeze(g_pp.face_nodes[:, face].toarray()))[0]


def _faces_of_cell(g_pp, cell):
    """Get the faces of a cell."""
    return np.where(np.squeeze(g_pp.cell_faces[:, cell].toarray()))[0]


def _cells_of_face(g_pp, face):
    """Get the cells of a face."""
    return np.where(np.squeeze(g_pp.cell_faces[face].toarray()))[0]


@pytest.mark.parametrize("grid_func", ["grids_2d", "grids_3d"])
def test_faces_of_node(grid_func, request):
    """Test the faces of a node."""
    g, g_pp = request.getfixturevalue(grid_func)
    for ni in range(g_pp.num_nodes):
        assert np.allclose(g.faces_of_node(ni), _faces_of_node(g_pp, ni), atol=1e-6), (
            f"Node {ni} faces do not match."
        )
    for fi in range(g_pp.num_faces):
        assert np.allclose(g.nodes_of_face(fi), _nodes_of_face(g_pp, fi), atol=1e-6), (
            f"Face {fi} nodes do not match."
        )


@pytest.mark.parametrize("grid_func", ["grids_2d", "grids_3d"])
def test_faces_of_cell(grid_func, request):
    """Test the faces of a cell."""
    g, g_pp = request.getfixturevalue(grid_func)
    for ci in range(g_pp.num_cells):
        assert np.allclose(g.faces_of_cell(ci), _faces_of_cell(g_pp, ci), atol=1e-6), (
            f"Cell {ci} faces do not match."
        )
    for fi in range(g_pp.num_faces):
        assert np.allclose(g.cells_of_face(fi), _cells_of_face(g_pp, fi), atol=1e-6), (
            f"Face {fi} cells do not match."
        )


# ----------------------------------------------------------------------------------
# Geometry computed by mpxa against PorePy, on grids that are not aligned with the axes
# ----------------------------------------------------------------------------------

GEOMETRY_GRIDS = {
    "simplex_3d": simplex_3d,
    "rotated_cart_3d": rotated_cart_3d,
    "sheared_cart_3d": sheared_cart_3d,
    "tilted_top_3d": tilted_top_3d,
    "prism_3d": prism_3d,
}


def _converted_with_computed_geometry(factory):
    """Convert a PorePy grid, and let mpxa recompute the geometry."""
    g_pp = make_grid(factory)
    g = mpxa.convert_grid_to_mpxa(g_pp)
    g.compute_geometry()
    return g, g_pp


@pytest.mark.parametrize("grid_name", GEOMETRY_GRIDS)
def test_computed_face_geometry_agrees_with_porepy(grid_name):
    g, g_pp = _converted_with_computed_geometry(GEOMETRY_GRIDS[grid_name])
    np.testing.assert_allclose(g.face_areas(), g_pp.face_areas, rtol=1e-13)
    np.testing.assert_allclose(
        np.array(g.face_normals()).T, g_pp.face_normals, rtol=1e-13, atol=1e-14
    )
    np.testing.assert_allclose(
        np.array(g.face_centers()).T, g_pp.face_centers, rtol=1e-13, atol=1e-14
    )
    # The normal of a planar face has the length of the area.
    lengths = np.linalg.norm(np.array(g.face_normals()), axis=1)
    np.testing.assert_allclose(lengths, g.face_areas(), rtol=1e-13)


# Grids in the coordinate plane (or line) for the cell geometry, in addition to 3d.
CELL_GEOMETRY_GRIDS = {
    **GEOMETRY_GRIDS,
    "perturbed_2d": perturbed_2d,
    "simplex_2d": simplex_2d,
    "cart_1d": cart_1d,
}


@pytest.mark.parametrize("grid_name", CELL_GEOMETRY_GRIDS)
def test_computed_cell_geometry_agrees_with_porepy(grid_name):
    """Volumes and centroids: the centroid of a cell that is not a parallelogram or
    parallelepiped is not the mean of its face centers."""
    g, g_pp = _converted_with_computed_geometry(CELL_GEOMETRY_GRIDS[grid_name])
    np.testing.assert_allclose(g.cell_volumes(), g_pp.cell_volumes, rtol=1e-13)
    centers = np.array(g.cell_centers()).T
    np.testing.assert_allclose(
        centers, g_pp.cell_centers[: centers.shape[0]], rtol=1e-13, atol=1e-14
    )
