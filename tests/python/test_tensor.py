import pytest
import numpy as np
import porepy as pp

from mpxa import _mpxa
from mpxa.porepy_bridge import convert_grid_to_mpxa, convert_matrix_mpxa_to_scipy


@pytest.mark.parametrize("num_components", [1, 3, 6])
@pytest.mark.parametrize("num_cells", [1, 3])
@pytest.mark.parametrize("dim", [2, 3])
def test_tensor_bindings(num_components, num_cells, dim):
    """For now, we just test that the tensor bindings can be used without error."""
    data = 1 + np.arange(num_cells)

    if num_components == 1:
        tensor = _mpxa.SecondOrderTensor(dim, num_cells, data)
    elif num_components == 3:
        tensor = _mpxa.SecondOrderTensor(dim, num_cells, data, data, data)
    else:
        if dim == 3:
            tensor = _mpxa.SecondOrderTensor(
                dim, num_cells, data, data, data, data, data, data
            )


def _layout(a: np.ndarray, layout: str) -> np.ndarray:
    if layout == "strided":
        out = np.zeros(2 * a.size)
        out[::2] = a
        return out[::2]
    if layout == "float32":
        return a.astype(np.float32)
    if layout == "int64":
        return a.astype(np.int64)
    return a


@pytest.mark.parametrize("layout", ["strided", "float32", "int64"])
@pytest.mark.parametrize("kind", ["isotropic", "diagonal", "full"])
def test_tensor_independent_of_input_layout(kind, layout):
    """A tensor built from arrays of any layout or dtype that numpy produces gives the
    same discretization as one built from contiguous double arrays. The tensor has no
    accessors, so it is observed through the MPFA flux matrix on a 3d Cartesian grid.
    Values are small integers, exact in every dtype."""
    g = pp.CartGrid([2, 2, 2])
    g.compute_geometry()
    grid = convert_grid_to_mpxa(g)
    bc = {f: _mpxa.BoundaryCondition.Dirichlet for f in g.get_all_boundary_faces()}
    n = g.num_cells
    # kxx, kyy, kzz, kxy, kxz, kyz; the tensor is positive definite for the full kind.
    base = [
        np.arange(n, dtype=float) + 8,
        np.arange(n, dtype=float) + 9,
        np.arange(n, dtype=float) + 10,
        np.ones(n),
        2 * np.ones(n),
        np.ones(n),
    ]
    num_components = {"isotropic": 1, "diagonal": 3, "full": 6}[kind]
    ref = _mpxa.SecondOrderTensor(3, n, *base[:num_components])
    tensor = _mpxa.SecondOrderTensor(
        3, n, *[_layout(c, layout) for c in base[:num_components]]
    )
    flux_ref = convert_matrix_mpxa_to_scipy(_mpxa.mpfa(grid, ref, bc).flux)
    flux = convert_matrix_mpxa_to_scipy(_mpxa.mpfa(grid, tensor, bc).flux)
    assert abs(flux - flux_ref).max() == 0
    assert abs(flux_ref).max() > 0
