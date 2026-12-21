"""Integration of mpxa's TPSA and TPFA/MPFA into PorePy's poromechanics model: the same
simulation with PorePy's discretizations and with mpxa's (``mpxa.TpsaAd`` for the
momentum balance, ``mpxa.TpfaAd`` or ``mpxa.MpfaAd`` for the mass balance) gives the
same solution, in 2d and 3d, with and without a fracture that opens or closes.

The model is PorePy's ``Poromechanics`` with ``TpsaPoromechanicsMixin``, in which the
fluid pressure enters the TPSA equations algebraically (tpsa.pdf eqs. (1.2c), (1.3a)
with (1.7), (1.8)), so mpxa needs no discretization of the coupling."""

import numpy as np
import porepy as pp
import pytest
from model_test_utils import assert_models_equal
from porepy.applications.boundary_conditions.model_boundary_conditions import (
    BoundaryConditionsMassDirNorthSouth,
    TimeDependentMechanicalBCsDirNorthSouth,
)
from porepy.applications.md_grids.model_geometries import (
    CubeDomainOrthogonalFractures,
    SquareDomainOrthogonalFractures,
)
from porepy.models.poromechanics import Poromechanics, TpsaPoromechanicsMixin

import mpxa


class _Boundary(
    TimeDependentMechanicalBCsDirNorthSouth, BoundaryConditionsMassDirNorthSouth
):
    """Displacement and pressure Dirichlet on the north and south sides. The pressure is
    ``p_north`` (parameter) on the north side and ``p_south`` on the south side; the
    displacement is that of ``TimeDependentMechanicalBCsDirNorthSouth`` (``u_north``).
    The other sides are traction free and sealed."""

    def bc_values_pressure(self, bg: pp.BoundaryGrid) -> np.ndarray:
        sides = self.domain_boundary_sides(bg)
        values = np.zeros(bg.num_cells)
        values[sides.north] = self.params.get("p_north", 0.0)
        values[sides.south] = self.params.get("p_south", 0.0)
        return values


def _model_pair(geometry, flow: str, model_class=Poromechanics):
    """The model with PorePy's discretizations and with mpxa's."""
    pp_flow, mpxa_flow = {
        "tpfa": (pp.ad.TpfaAd, mpxa.TpfaAd),
        "mpfa": (pp.ad.MpfaAd, mpxa.MpfaAd),
    }[flow]

    class Expected(geometry, TpsaPoromechanicsMixin, _Boundary, model_class):
        def darcy_flux_discretization(self, subdomains):
            return pp_flow(self.darcy_keyword, subdomains, self.nd)

    class Tested(
        mpxa.MpxaFluxDiscretizationMixin,
        geometry,
        TpsaPoromechanicsMixin,
        _Boundary,
        model_class,
    ):
        def stress_discretization(self, subdomains):
            return mpxa.TpsaAd(self.stress_keyword, subdomains, self.nd)

        def darcy_flux_discretization(self, subdomains):
            return mpxa_flow(self.darcy_keyword, subdomains, self.nd)

    return Expected, Tested


def _params(**extra) -> dict:
    params = {
        "times_to_export": [],
        "material_constants": {
            "solid": pp.SolidConstants(
                shear_modulus=2.0,
                lame_lambda=3.0,
                biot_coefficient=0.8,
                permeability=0.5,
                porosity=0.2,
            ),
            "fluid": pp.FluidComponent(compressibility=0.1),
        },
        "meshing_arguments": {"cell_size": 0.5},
        "p_north": 1.0,
        "p_south": 0.4,
        "time_manager": pp.TimeManager(schedule=[0, 2], dt_init=1, constant_dt=True),
    }
    params.update(extra)
    return params


def _u_north(nd: int, normal: float) -> list[float]:
    return [0.005, normal] if nd == 2 else [0.005, normal, 0.002]


# A fracture normal to y (index 1) is loaded through the north boundary: a positive
# normal displacement opens it (interface displacement), a negative one closes it
# (contact traction).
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
}
SLOW = {"3d", "3d_opening"}


def _solve(model_class, params) -> pp.Model:
    # The model modifies its parameters (the time manager), so each run gets a copy.
    params = dict(params)
    params["time_manager"] = pp.TimeManager(
        schedule=[0, 2], dt_init=1, constant_dt=True
    )
    model = model_class(params)
    pp.run_time_dependent_model(model)
    return model


def _check_loaded(model: pp.Model, case: str) -> None:
    """The coupling is loaded: non-zero pressure, and a fracture that is open or in
    contact, well above round-off."""
    sds = model.mdg.subdomains()
    pressure = model.equation_system.evaluate(model.pressure(sds))
    assert np.max(np.abs(pressure)) > 1e-2
    fractures = model.mdg.subdomains(dim=model.nd - 1)
    if case.endswith("opening"):
        jump = model.equation_system.evaluate(model.displacement_jump(fractures))
        assert np.max(np.abs(jump)) > 1e-2
    if case.endswith("closing"):
        traction = model.equation_system.evaluate(model.contact_traction(fractures))
        assert np.max(np.abs(traction)) > 1e-2


@pytest.mark.parametrize("flow", ["tpfa", "mpfa"])
@pytest.mark.parametrize(
    "case",
    [pytest.param(c, marks=pytest.mark.slow) if c in SLOW else c for c in CASES],
)
def test_poromechanics_matches_porepy(case, flow):
    geometry, params = CASES[case]
    expected_class, tested_class = _model_pair(geometry, flow)
    expected = _solve(expected_class, params)
    tested = _solve(tested_class, params)

    sds = tested.mdg.subdomains()
    assert isinstance(tested.stress_discretization(sds), mpxa.TpsaAd)
    assert isinstance(
        tested.darcy_flux_discretization(sds)._discretization,
        getattr(mpxa, flow.capitalize()),
    )
    for sd_expected, sd_tested in zip(expected.mdg.subdomains(), sds):
        np.testing.assert_array_equal(sd_expected.cell_centers, sd_tested.cell_centers)

    _check_loaded(tested, case)
    names = {v.name for v in tested.equation_system.variables}
    assert {"u", "pressure", "rotation_stress", "total_pressure"} <= names
    assert_models_equal(expected, tested, scale_variables=("u", "pressure"))


def test_models_without_the_mixin_are_rejected():
    """PorePy accepts only ``pp.Tpfa`` and ``pp.Mpfa`` themselves as non-linear
    diffusive flux discretizations, so a model with mpxa's TPFA raises without the
    mixin; that is why the mixin exists."""
    geometry, params = CASES["2d"]

    class WithoutMixin(geometry, TpsaPoromechanicsMixin, _Boundary, Poromechanics):
        def darcy_flux_discretization(self, subdomains):
            return mpxa.TpfaAd(self.darcy_keyword, subdomains, self.nd)

    with pytest.raises(TypeError, match="Expecting discretizations of type"):
        _solve(WithoutMixin, params)


class _Registry(mpxa.MpxaFluxDiscretizationMixin, pp.SolutionStrategy):
    """The mixin on PorePy's own registry, without a model."""

    def __init__(self):
        self._nonlinear_diffusive_flux_discretizations = []


def _flux_operator(wrapper_class, keyword="flow"):
    sd = pp.CartGrid([2, 2])
    sd.compute_geometry()
    return wrapper_class(keyword, [sd], 2).flux()


@pytest.mark.parametrize(
    "wrapper", [mpxa.TpfaAd, mpxa.MpfaAd, pp.ad.TpfaAd, pp.ad.MpfaAd]
)
def test_mixin_registers_tpfa_and_mpfa_once(wrapper):
    registry = _Registry()
    operator = _flux_operator(wrapper)
    registry.add_nonlinear_diffusive_flux_discretization(operator)
    registry.add_nonlinear_diffusive_flux_discretization(operator)
    assert registry._nonlinear_diffusive_flux_discretizations == [operator]


def test_mixin_rejects_unrelated_discretizations_as_porepy_does():
    class MyTpfa(pp.Tpfa):
        pass

    sd = pp.CartGrid([2, 2])
    sd.compute_geometry()
    discretization = pp.ad.TpfaAd("flow", [sd], 2)
    discretization._discretization = MyTpfa("flow")
    pp.ad.wrap_discretization(
        discretization, discretization._discretization, nd=2, subdomains=[sd]
    )
    operator = discretization.flux()
    registry = _Registry()
    with pytest.raises(TypeError, match="Expecting discretizations of type"):
        registry.add_nonlinear_diffusive_flux_discretization(operator)
    assert registry._nonlinear_diffusive_flux_discretizations == []
