"""Integration of mpxa's TPSA into PorePy's three-field momentum balance model: the same
simulation with ``pp.ad.TpsaAd`` and ``mpxa.TpsaAd`` gives the same solution."""

import numpy as np
import porepy as pp
import pytest
from porepy.applications.md_grids.model_geometries import (
    SquareDomainOrthogonalFractures,
)
from porepy.models.momentum_balance import MomentumBalance, TpsaMomentumBalanceMixin

import mpxa


class _Boundary(pp.models.momentum_balance.BoundaryConditionsMomentumBalance):
    """Dirichlet on the north and south sides, Neumann elsewhere, with non-zero
    displacement on the north side."""

    def bc_type_mechanics(self, sd: pp.Grid) -> pp.BoundaryConditionVectorial:
        sides = self.domain_boundary_sides(sd)
        return pp.BoundaryConditionVectorial(sd, sides.north + sides.south, "dir")

    def bc_values_displacement(self, boundary_grid: pp.BoundaryGrid) -> np.ndarray:
        sides = self.domain_boundary_sides(boundary_grid)
        values = np.zeros((self.nd, boundary_grid.num_cells))
        values[1, sides.north] = 0.01
        values[0, sides.north] = 0.005
        return values.ravel("F")


class _Expected(
    SquareDomainOrthogonalFractures,
    TpsaMomentumBalanceMixin,
    _Boundary,
    MomentumBalance,
):
    pass


class _Tested(_Expected):
    def stress_discretization(self, subdomains):
        return mpxa.TpsaAd(self.stress_keyword, subdomains, self.nd)


def _params() -> dict:
    return {
        "times_to_export": [],
        "material_constants": {"solid": pp.SolidConstants(shear_modulus=2.0)},
        "meshing_arguments": {"cell_size": 0.5},
        "grid_type": "cartesian",
    }


def _solve(model_class) -> pp.Model:
    model = model_class(_params())
    pp.run_time_dependent_model(model)
    return model


def test_two_dimensional_cartesian_model_without_fracture():
    expected = _solve(_Expected)
    tested = _solve(_Tested)

    assert isinstance(
        tested.stress_discretization(tested.mdg.subdomains()), pp.ad.TpsaAd
    )
    assert isinstance(
        tested.stress_discretization(tested.mdg.subdomains())._discretization,
        mpxa.Tpsa,
    )
    x_expected = expected.equation_system.get_variable_values(time_step_index=0)
    x_tested = tested.equation_system.get_variable_values(time_step_index=0)
    assert x_expected.size == x_tested.size
    scale = np.max(np.abs(x_expected))
    assert scale > 0
    np.testing.assert_allclose(x_tested, x_expected, rtol=0, atol=1e-10 * scale)
