"""Integration of mpxa's TPSA into PorePy's three-field momentum balance model: the same
simulation with ``pp.ad.TpsaAd`` and ``mpxa.TpsaAd`` gives the same solution, in 2d and
3d, with and without a fracture that opens or closes (contact mechanics), and on a
simplex grid whose cell centers are moved to circumcenters."""

import numpy as np
import porepy as pp
import pytest
from porepy.applications.boundary_conditions.model_boundary_conditions import (
    BoundaryConditionsMechanicsDirNorthSouth,
)
from porepy.applications.md_grids.model_geometries import (
    CubeDomainOrthogonalFractures,
    SquareDomainOrthogonalFractures,
)
from porepy.models.momentum_balance import MomentumBalance, TpsaMomentumBalanceMixin

import mpxa
from model_test_utils import assert_models_equal


class _Boundary(BoundaryConditionsMechanicsDirNorthSouth):
    """Dirichlet on the north and south sides with the displacement ``u_north`` of the
    parameters on the north side; the other sides are traction free. A normal component
    of ``u_north`` opens (positive) or closes (negative) a fracture normal to y."""


def _model_pair(geometry):
    class Expected(geometry, TpsaMomentumBalanceMixin, _Boundary, MomentumBalance):
        pass

    class Tested(Expected):
        def stress_discretization(self, subdomains):
            return mpxa.TpsaAd(self.stress_keyword, subdomains, self.nd)

    return Expected, Tested


def _params(**extra) -> dict:
    params = {
        "times_to_export": [],
        "material_constants": {"solid": pp.SolidConstants(shear_modulus=2.0)},
        "meshing_arguments": {"cell_size": 0.5},
        "grid_type": "cartesian",
    }
    params.update(extra)
    return params


def _solve(model_class, params) -> pp.Model:
    model = model_class(params)
    pp.run_time_dependent_model(model)
    return model


def _u_north(nd: int, normal: float) -> list[float]:
    return [0.005, normal] if nd == 2 else [0.005, normal, 0.002]


# A fracture normal to y (index 1) is loaded through the north boundary: a positive
# normal displacement opens it (interface displacement, "opening"), a negative one
# closes it (contact traction, "closing").
CASES = {
    "2d": (
        SquareDomainOrthogonalFractures,
        _params(fracture_indices=[], u_north=_u_north(2, 0.01)),
    ),
    "2d_opening": (
        SquareDomainOrthogonalFractures,
        _params(fracture_indices=[1], u_north=_u_north(2, 0.2)),
    ),
    "2d_closing": (
        SquareDomainOrthogonalFractures,
        _params(fracture_indices=[1], u_north=_u_north(2, -0.1)),
    ),
    "3d": (
        CubeDomainOrthogonalFractures,
        _params(fracture_indices=[], u_north=_u_north(3, 0.01)),
    ),
    "3d_opening": (
        CubeDomainOrthogonalFractures,
        _params(fracture_indices=[1], u_north=_u_north(3, 0.2)),
    ),
    "3d_closing": (
        CubeDomainOrthogonalFractures,
        _params(fracture_indices=[1], u_north=_u_north(3, -0.1)),
    ),
    "2d_simplex_circumcenters": (
        SquareDomainOrthogonalFractures,
        _params(
            fracture_indices=[],
            grid_type="simplex",
            u_north=_u_north(2, 0.01),
            meshing_arguments={"cell_size": 0.5, "circumcenter_threshold": 0.3},
        ),
    ),
}


def _vertex_mean_centers(sd: pp.Grid) -> np.ndarray:
    cell_nodes = sd.cell_nodes().tocsc()
    indptr, indices = cell_nodes.indptr, cell_nodes.indices
    return np.array(
        [
            sd.nodes[:, indices[indptr[c] : indptr[c + 1]]].mean(axis=1)
            for c in range(sd.num_cells)
        ]
    ).T


@pytest.mark.parametrize("case", list(CASES))
def test_model_solution_matches_pp_tpsa(case):
    geometry, params = CASES[case]
    expected_class, tested_class = _model_pair(geometry)
    expected = _solve(expected_class, params)
    tested = _solve(tested_class, params)

    subdomains = tested.mdg.subdomains()
    discretization = tested.stress_discretization(subdomains)
    assert isinstance(discretization, pp.ad.TpsaAd)
    assert isinstance(discretization._discretization, mpxa.Tpsa)

    # Meshes, and with circumcenters the moved cell centers, are the same.
    for sd_expected, sd_tested in zip(expected.mdg.subdomains(), subdomains):
        np.testing.assert_array_equal(sd_expected.cell_centers, sd_tested.cell_centers)

    if case.endswith("circumcenters"):
        sd = subdomains[0]
        assert np.max(np.abs(sd.cell_centers - _vertex_mean_centers(sd))) > 1e-3

    # The fractured cases load the fracture: interface displacement or contact traction
    # well above round-off.
    fractures = tested.mdg.subdomains(dim=tested.nd - 1)
    if case.endswith("opening"):
        jump = tested.equation_system.evaluate(tested.displacement_jump(fractures))
        assert np.max(np.abs(jump)) > 1e-2
    if case.endswith("closing"):
        traction = tested.equation_system.evaluate(tested.contact_traction(fractures))
        assert np.max(np.abs(traction)) > 1e-2

    assert "u" in {v.name for v in expected.equation_system.variables}
    assert_models_equal(expected, tested)
