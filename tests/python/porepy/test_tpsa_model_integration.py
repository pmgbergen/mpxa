"""Integration of mpxa's TPSA into PorePy's three-field momentum balance model: the same
simulation with ``pp.ad.TpsaAd`` and ``mpxa.TpsaAd`` gives the same solution, in 2d and
3d, with and without a fracture (contact mechanics), and on a simplex grid whose cell
centers are moved to circumcenters."""

import numpy as np
import porepy as pp
import pytest
from porepy.applications.md_grids.model_geometries import (
    CubeDomainOrthogonalFractures,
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
        if self.nd == 3:
            values[2, sides.north] = 0.002
        return values.ravel("F")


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


CASES = {
    "2d": (SquareDomainOrthogonalFractures, _params(fracture_indices=[])),
    "2d_fracture": (SquareDomainOrthogonalFractures, _params(fracture_indices=[0])),
    "3d": (
        CubeDomainOrthogonalFractures,
        _params(fracture_indices=[], meshing_arguments={"cell_size": 0.5}),
    ),
    "3d_fracture": (
        CubeDomainOrthogonalFractures,
        _params(fracture_indices=[0], meshing_arguments={"cell_size": 0.5}),
    ),
    "2d_simplex_circumcenters": (
        SquareDomainOrthogonalFractures,
        _params(
            fracture_indices=[],
            grid_type="simplex",
            meshing_arguments={"cell_size": 0.5},
            meshing_kwargs={"circumcenter_threshold": 0.3},
        ),
    ),
}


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

    # Per variable, each against the largest value of that variable.
    names = {v.name for v in expected.equation_system.variables}
    assert "u" in names
    for name in sorted(names):
        x_expected = expected.equation_system.get_variable_values(
            variables=[name], time_step_index=0
        )
        x_tested = tested.equation_system.get_variable_values(
            variables=[name], time_step_index=0
        )
        assert x_expected.size == x_tested.size, name
        scale = np.max(np.abs(x_expected))
        if scale == 0:
            assert np.max(np.abs(x_tested)) == 0, name
            continue
        np.testing.assert_allclose(
            x_tested, x_expected, rtol=0, atol=1e-10 * scale, err_msg=name
        )
