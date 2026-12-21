"""Integration of mpxa's TPSA and TPFA/MPFA into PorePy's poromechanics model: the same
simulation with PorePy's discretizations and with mpxa's (``mpxa.TpsaAd`` for the
momentum balance, ``mpxa.TpfaAd`` or ``mpxa.MpfaAd`` for the mass balance) gives the
same solution, in 2d and 3d, with and without a fracture that opens or closes.

The model is PorePy's ``Poromechanics`` with ``TpsaPoromechanicsMixin``, in which the
fluid pressure enters the TPSA equations algebraically (tpsa.pdf eqs. (1.2c), (1.3a)
with (1.7), (1.8)), so mpxa needs no discretization of the coupling."""

import warnings

import numpy as np
import porepy as pp
import pytest
from model_test_utils import assert_models_equal
from porepy.applications.boundary_conditions.model_boundary_conditions import (
    BoundaryConditionsEnergyDirNorthSouth,
    BoundaryConditionsMassDirNorthSouth,
    TimeDependentMechanicalBCsDirNorthSouth,
)
from porepy.applications.md_grids.model_geometries import (
    CubeDomainOrthogonalFractures,
    SquareDomainOrthogonalFractures,
)
from porepy.models.poromechanics import Poromechanics, TpsaPoromechanicsMixin
from porepy.models.thermoporomechanics import Thermoporomechanics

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


def _model_pair(geometry, flow: str, model_class=Poromechanics, boundary=_Boundary):
    """The model with PorePy's discretizations and with mpxa's."""
    pp_flow, mpxa_flow = {
        "tpfa": (pp.ad.TpfaAd, mpxa.TpfaAd),
        "mpfa": (pp.ad.MpfaAd, mpxa.MpfaAd),
    }[flow]

    class Expected(geometry, TpsaPoromechanicsMixin, boundary, model_class):
        def darcy_flux_discretization(self, subdomains):
            return pp_flow(self.darcy_keyword, subdomains, self.nd)

    class Tested(
        mpxa.MpxaFluxDiscretizationMixin,
        geometry,
        TpsaPoromechanicsMixin,
        boundary,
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


# Thermo-poromechanics. PorePy's TPSA model has no thermal stress (the coupling of
# the temperature to the momentum balance is missing), which mpxa reproduces and warns
# about when the thermal expansion is non-zero.


class _ThermalBoundary(_Boundary, BoundaryConditionsEnergyDirNorthSouth):
    """Adds temperature Dirichlet data on the north (``T_north``) and the south
    (``T_south``) side to ``_Boundary``."""

    def bc_values_temperature(self, bg: pp.BoundaryGrid) -> np.ndarray:
        sides = self.domain_boundary_sides(bg)
        values = np.zeros(bg.num_cells)
        values[sides.north] = self.params.get("T_north", 0.0)
        values[sides.south] = self.params.get("T_south", 0.0)
        return values


def _thm_params(thermal_expansion: float = 0.0, **extra) -> dict:
    params = _params(T_north=1.0, T_south=-0.5, **extra)
    params["material_constants"] = dict(params["material_constants"])
    params["material_constants"]["solid"] = pp.SolidConstants(
        shear_modulus=2.0,
        lame_lambda=3.0,
        biot_coefficient=0.8,
        permeability=0.5,
        porosity=0.2,
        thermal_expansion=thermal_expansion,
        thermal_conductivity=1.0,
        specific_heat_capacity=1.0,
    )
    return params


def _thm_pair(geometry, flow: str):
    """The THM model with PorePy's discretizations and with mpxa's; the Darcy and the
    Fourier flux use the same method."""
    pp_flow, mpxa_flow = {
        "tpfa": (pp.ad.TpfaAd, mpxa.TpfaAd),
        "mpfa": (pp.ad.MpfaAd, mpxa.MpfaAd),
    }[flow]

    class Expected(
        geometry, TpsaPoromechanicsMixin, _ThermalBoundary, Thermoporomechanics
    ):
        def darcy_flux_discretization(self, subdomains):
            return pp_flow(self.darcy_keyword, subdomains, self.nd)

        def fourier_flux_discretization(self, subdomains):
            return pp_flow(self.fourier_keyword, subdomains, self.nd)

    class Tested(
        mpxa.MpxaFluxDiscretizationMixin,
        geometry,
        TpsaPoromechanicsMixin,
        _ThermalBoundary,
        Thermoporomechanics,
    ):
        def stress_discretization(self, subdomains):
            return mpxa.TpsaAd(self.stress_keyword, subdomains, self.nd)

        def darcy_flux_discretization(self, subdomains):
            return mpxa_flow(self.darcy_keyword, subdomains, self.nd)

        def fourier_flux_discretization(self, subdomains):
            return mpxa_flow(self.fourier_keyword, subdomains, self.nd)

    return Expected, Tested


THM_CASES = {
    "2d": (
        SquareDomainOrthogonalFractures,
        _thm_params(fracture_indices=[], u_north=_u_north(2, 0.01)),
    ),
    "2d_expansion": (
        SquareDomainOrthogonalFractures,
        _thm_params(1e-2, fracture_indices=[], u_north=_u_north(2, 0.01)),
    ),
    "2d_opening": (
        SquareDomainOrthogonalFractures,
        _thm_params(1e-2, fracture_indices=[1], u_north=_u_north(2, 0.2)),
    ),
    "3d_opening": (
        CubeDomainOrthogonalFractures,
        _thm_params(1e-2, fracture_indices=[1], u_north=_u_north(3, 0.2)),
    ),
}


@pytest.mark.parametrize("flow", ["tpfa", "mpfa"])
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, marks=pytest.mark.slow) if c.startswith("3d") else c
        for c in THM_CASES
    ],
)
def test_thermoporomechanics_matches_porepy(case, flow):
    geometry, params = THM_CASES[case]
    expected_class, tested_class = _thm_pair(geometry, flow)
    expected = _solve(expected_class, params)
    expansion = params["material_constants"]["solid"].thermal_expansion != 0
    if expansion:
        with pytest.warns(mpxa.TpsaCouplingIgnoredWarning):
            tested = _solve(tested_class, params)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", mpxa.TpsaCouplingIgnoredWarning)
            tested = _solve(tested_class, params)

    sds = tested.mdg.subdomains()
    assert isinstance(tested.stress_discretization(sds), mpxa.TpsaAd)
    for method in ("darcy_flux_discretization", "fourier_flux_discretization"):
        assert isinstance(
            getattr(tested, method)(sds)._discretization,
            getattr(mpxa, flow.capitalize()),
        )
    # The temperature is loaded by its boundary data and changes in the domain.
    temperature = tested.equation_system.evaluate(tested.temperature(sds))
    assert np.max(np.abs(temperature)) > 1e-2
    _check_loaded(tested, case)
    assert_models_equal(
        expected, tested, scale_variables=("u", "pressure", "temperature")
    )


def _thm_model_after_setup(thermal_expansion: float, biot: float = 0.8):
    geometry, _ = THM_CASES["2d"]
    params = _thm_params(thermal_expansion, fracture_indices=[])
    params["material_constants"]["solid"] = pp.SolidConstants(
        shear_modulus=2.0,
        lame_lambda=3.0,
        biot_coefficient=biot,
        permeability=0.5,
        porosity=0.2,
        thermal_expansion=thermal_expansion,
        thermal_conductivity=1.0,
        specific_heat_capacity=1.0,
    )
    params["time_manager"] = pp.TimeManager(schedule=[0, 2], dt_init=1)
    _, tested_class = _thm_pair(geometry, "mpfa")
    model = tested_class(params)
    model.prepare_simulation()
    return model


def _stress_discretize(model):
    """Run ``mpxa.Tpsa`` on the full-dimensional subdomain of a prepared model."""
    sd, data = model.mdg.subdomains(dim=model.nd, return_data=True)[0]
    mpxa.Tpsa(model.stress_keyword).discretize(sd, data)
    return data


@pytest.mark.parametrize(
    "thermal_expansion, biot, warns",
    [
        (1e-2, 0.8, True),
        (1e-2, 0.0, True),  # no fluid pressure entry: the thermal one still found
        (0.0, 0.8, False),
    ],
)
def test_tpsa_warns_about_the_thermal_stress_only_when_it_is_ignored(
    thermal_expansion, biot, warns
):
    model = _thm_model_after_setup(thermal_expansion, biot)
    if warns:
        with pytest.warns(mpxa.TpsaCouplingIgnoredWarning, match="enthalpy"):
            _stress_discretize(model)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", mpxa.TpsaCouplingIgnoredWarning)
            _stress_discretize(model)


def test_tpsa_does_not_warn_in_poromechanics():
    geometry, params = CASES["2d"]
    _, tested_class = _model_pair(geometry, "mpfa")
    model = tested_class(dict(params))
    model.prepare_simulation()
    mappings = model.mdg.subdomains(dim=2, return_data=True)[0][1][pp.PARAMETERS][
        model.stress_keyword
    ]["scalar_vector_mappings"]
    assert list(mappings) == [model.darcy_keyword]
    with warnings.catch_warnings():
        warnings.simplefilter("error", mpxa.TpsaCouplingIgnoredWarning)
        _stress_discretize(model)


def test_tpsa_does_not_warn_without_mappings():
    sd = pp.CartGrid([2, 2])
    sd.compute_geometry()
    data = pp.initialize_data(
        {},
        "mechanics",
        {
            "fourth_order_tensor": pp.FourthOrderTensor(np.ones(4), np.ones(4)),
            "bc": pp.BoundaryConditionVectorial(sd),
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", mpxa.TpsaCouplingIgnoredWarning)
        mpxa.Tpsa("mechanics").discretize(sd, data)


def test_warning_does_not_change_the_mappings():
    model = _thm_model_after_setup(1e-2)
    _sd, data = model.mdg.subdomains(dim=model.nd, return_data=True)[0]
    mappings = data[pp.PARAMETERS][model.stress_keyword]["scalar_vector_mappings"]
    before = {k: v.values.copy() for k, v in mappings.items()}
    with pytest.warns(mpxa.TpsaCouplingIgnoredWarning):
        _stress_discretize(model)
    mappings_after = data[pp.PARAMETERS][model.stress_keyword]["scalar_vector_mappings"]
    assert mappings_after is mappings
    assert before.keys() == mappings.keys()
    for key, values in before.items():
        np.testing.assert_array_equal(mappings[key].values, values)


def test_darcys_law_ad_in_fractured_poromechanics_matches_porepy():
    """The differentiable flux of a fractured simplex model with circumcentres chooses
    its discretization by ``isinstance`` on the wrapper (MPFA or TPFA) and reads the
    base discretization of mpxa; the model must equal PorePy's with either method."""
    from porepy.models.constitutive_laws import CubicLawPermeability, DarcysLawAd

    params = _params(
        grid_type="simplex",
        fracture_indices=[1],
        u_north=_u_north(2, 0.1),
        meshing_arguments={"cell_size": 0.25, "circumcenter_threshold": 0.3},
    )
    params["material_constants"]["solid"] = pp.SolidConstants(
        shear_modulus=2.0,
        lame_lambda=3.0,
        biot_coefficient=0.8,
        permeability=0.5,
        porosity=0.2,
        residual_aperture=0.01,
    )

    class Geometry(DarcysLawAd, CubicLawPermeability, SquareDomainOrthogonalFractures):
        pass

    for flow in ("mpfa", "tpfa"):
        expected_class, tested_class = _model_pair(Geometry, flow)
        expected = _solve(expected_class, params)
        tested = _solve(tested_class, params)
        assert_models_equal(expected, tested, scale_variables=("u", "pressure"))


def test_fracture_flux_matrices_are_replaced_in_every_iteration(monkeypatch):
    """The Darcy flux on the fracture is re-discretized in every Newton iteration; each
    call stores new matrices (older references stay valid) and the last ones equal
    PorePy's."""
    stored = []
    discretize = mpxa.Mpfa.discretize

    def recording(self, sd, data):
        discretize(self, sd, data)
        if sd.dim == 1:
            stored.append(data[pp.DISCRETIZATION_MATRICES][self.keyword]["flux"])

    monkeypatch.setattr(mpxa.Mpfa, "discretize", recording)
    geometry, params = CASES["2d_opening"]
    expected_class, tested_class = _model_pair(geometry, "mpfa")
    expected = _solve(expected_class, params)
    tested = _solve(tested_class, params)

    assert len(stored) > 2
    assert len({id(matrix) for matrix in stored}) == len(stored)
    for sd in tested.mdg.subdomains(dim=1):
        last = tested.mdg.subdomain_data(sd)[pp.DISCRETIZATION_MATRICES][
            tested.darcy_keyword
        ]["flux"]
        reference = expected.mdg.subdomain_data(expected.mdg.subdomains(dim=1)[0])[
            pp.DISCRETIZATION_MATRICES
        ][expected.darcy_keyword]["flux"]
        assert last is stored[-1]
        np.testing.assert_allclose(
            last.toarray(), reference.toarray(), rtol=1e-12, atol=1e-12
        )


# Edge cases: Robin conditions for the displacement, a simplex grid with circumcentres,
# and a 2d model whose two fractures intersect.


class _RobinWest(_Boundary):
    """Robin conditions on the west side for the displacement (weight 3 for both
    components), Dirichlet on the north and south sides, traction free elsewhere."""

    def bc_type_mechanics(self, sd: pp.Grid) -> pp.BoundaryConditionVectorial:
        sides = self.domain_boundary_sides(sd)
        bc = pp.BoundaryConditionVectorial(sd, sides.north | sides.south, "dir")
        bc.is_neu[:, sides.west] = False
        bc.is_rob[:, sides.west] = True
        bc.robin_weight = np.tile(
            3.0 * np.eye(sd.dim)[:, :, None], (1, 1, sd.num_faces)
        )
        bc.internal_to_dirichlet(sd)
        return bc

    def bc_values_displacement(self, bg: pp.BoundaryGrid) -> np.ndarray:
        values = super().bc_values_displacement(bg).reshape((self.nd, -1), order="F")
        values[:, self.domain_boundary_sides(bg).west] = [[0.02], [-0.01]][: self.nd]
        return values.ravel("F")


@pytest.mark.parametrize("flow", ["tpfa", "mpfa"])
def test_robin_displacement_conditions_match_porepy(flow):
    geometry, params = CASES["2d"]
    expected_class, tested_class = _model_pair(geometry, flow, boundary=_RobinWest)
    expected = _solve(expected_class, params)
    tested = _solve(tested_class, params)
    _check_loaded(tested, "2d")
    sd = tested.mdg.subdomains()[0]
    assert tested.mdg.subdomain_data(sd)[pp.PARAMETERS][tested.stress_keyword][
        "bc"
    ].is_rob.any()
    assert_models_equal(expected, tested, scale_variables=("u", "pressure"))


@pytest.mark.parametrize("flow", ["tpfa", "mpfa"])
def test_two_intersecting_fractures_match_porepy(flow):
    geometry, params = CASES["2d_opening"]
    # With cell size 0.5 the intersection of the two fractures is a single cell and
    # PorePy's own model does not converge, so the mesh is finer than in CASES.
    params = dict(
        params, fracture_indices=[0, 1], meshing_arguments={"cell_size": 0.25}
    )
    expected_class, tested_class = _model_pair(geometry, flow)
    expected = _solve(expected_class, params)
    tested = _solve(tested_class, params)
    assert len(tested.mdg.subdomains(dim=0)) == 1
    _check_loaded(tested, "2d_opening")
    assert_models_equal(expected, tested, scale_variables=("u", "pressure"))


def test_simplex_grid_with_circumcentres_matches_porepy():
    """TPFA flow on a simplex grid whose cell centres are moved to the circumcentres,
    as PorePy does for a ``TpfaAd`` flux."""
    geometry, params = CASES["2d"]
    params = dict(
        params,
        grid_type="simplex",
        meshing_arguments={"cell_size": 0.25, "circumcenter_threshold": 0.3},
    )
    expected_class, tested_class = _model_pair(geometry, "tpfa")
    expected = _solve(expected_class, params)
    tested = _solve(tested_class, params)
    for sd_expected, sd_tested in zip(
        expected.mdg.subdomains(), tested.mdg.subdomains()
    ):
        np.testing.assert_array_equal(sd_expected.cell_centers, sd_tested.cell_centers)
    _check_loaded(tested, "2d")
    assert_models_equal(expected, tested, scale_variables=("u", "pressure"))
