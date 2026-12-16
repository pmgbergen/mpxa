"""Edge cases of ``mpxa.Tpsa``: 2d grids that are not parallel to the xy plane.
Each accepted case is compared with ``pp.Tpsa``."""

import numpy as np
import porepy as pp
import pytest

import mpxa

from test_tpsa import MATRIX_KEYS, _assert_close, _conditions, _discretize


def _compare(sd, mu, bc, label=""):
    expected = _discretize(pp.Tpsa, sd, mu, bc)
    actual = _discretize(mpxa.Tpsa, sd, mu, bc)
    for key in MATRIX_KEYS:
        _assert_close(actual[key], expected[key], f"{label} {key}")
    return actual


def _rotation(axis: int, angle: float) -> np.ndarray:
    """Rotation by ``angle`` about the x axis (0) or the y axis (1)."""
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.eye(3)
    i, j = [(1, 2), (0, 2)][axis]
    rotation[[i, i, j, j], [i, j, i, j]] = [c, -s, s, c]
    return rotation


def _grid_rotated_by(*rotations: np.ndarray) -> pp.Grid:
    sd = pp.CartGrid([3, 2], [1.5, 1.0])
    for rotation in rotations:
        sd.nodes = rotation @ sd.nodes
    sd.compute_geometry()
    return sd


@pytest.mark.parametrize("angle", [0.4, 1e-6], ids=["large", "small"])
@pytest.mark.parametrize("axis", [0, 1], ids=["about_x", "about_y"])
def test_2d_grid_tilted_out_of_the_xy_plane_is_rejected(axis, angle):
    sd = _grid_rotated_by(_rotation(axis, angle))
    mu = np.linspace(1.0, 2.0, sd.num_cells)
    with pytest.raises(ValueError, match="parallel to the xy plane"):
        _discretize(mpxa.Tpsa, sd, mu, _conditions(sd, "mixed"))


def test_2d_grid_in_a_plane_z_constant_is_accepted():
    sd = pp.CartGrid([3, 2], [1.5, 1.0])
    sd.nodes[2] += 7.0
    sd.compute_geometry()
    mu = np.linspace(1.0, 2.0, sd.num_cells)
    _compare(sd, mu, _conditions(sd, "mixed"))


def test_2d_grid_rotated_out_of_the_plane_and_back_is_accepted():
    # The z components of the normals are at round-off, not exactly zero.
    sd = _grid_rotated_by(_rotation(0, 0.4), _rotation(0, -0.4))
    mu = np.linspace(1.0, 2.0, sd.num_cells)
    _compare(sd, mu, _conditions(sd, "mixed"))
