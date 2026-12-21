"""The class hierarchy of mpxa's TPFA and MPFA in PorePy, and what it changes in models.

``mpxa.Tpfa`` and ``mpxa.Mpfa`` are ``pp.Tpfa`` and ``pp.Mpfa`` with only ``discretize``
replaced, and PorePy's partial update, which would run PorePy code on mpxa's data, is
refused. ``mpxa.TpfaAd`` and ``mpxa.MpfaAd`` are ``pp.ad.TpfaAd`` and ``pp.ad.MpfaAd``,
which models test for."""


import numpy as np
import porepy as pp
import pytest
from porepy.applications.md_grids.model_geometries import (
    SquareDomainOrthogonalFractures,
)
from porepy.models.constitutive_laws import DarcysLawAd

import mpxa


@pytest.mark.parametrize("name", ["Tpfa", "Mpfa"])
def test_discretization_subclasses_porepys(name):
    cls = getattr(mpxa, name)
    assert issubclass(cls, getattr(pp, name))
    assert issubclass(cls, pp.FVElliptic)
    assert cls("flow").keyword == "flow"
    assert cls.discretize is not getattr(pp, name).discretize
    assert cls.__doc__


def test_mpfa_partial_update_is_refused():
    sd = pp.CartGrid([2, 2])
    sd.compute_geometry()
    with pytest.raises(NotImplementedError, match="discretize"):
        mpxa.Mpfa("flow").update_discretization(sd, {})


# The wrappers: PorePy models test isinstance against pp.ad.TpfaAd and pp.ad.MpfaAd.


def _wrappers(name: str):
    return getattr(mpxa, f"{name}Ad"), getattr(pp.ad, f"{name}Ad")


@pytest.mark.parametrize("name", ["Tpfa", "Mpfa"])
def test_wrapper_is_porepys_wrapper(name):
    mpxa_ad, pp_ad = _wrappers(name)
    sd = pp.CartGrid([2, 2])
    sd.compute_geometry()
    tested = mpxa_ad("flow", [sd], nd=2)
    expected = pp_ad("flow", [sd], nd=2)
    assert isinstance(tested, pp_ad)
    assert isinstance(tested._discretization, getattr(mpxa, name))
    assert tested.__doc__

    # Same public and private attributes as PorePy's wrapper, and the same operators.
    assert set(vars(tested)) == set(vars(expected))
    for key, value in vars(expected).items():
        if key == "_discretization":
            continue
        if callable(value):
            assert callable(vars(tested)[key]), key
        else:
            assert vars(tested)[key] == value, key


class _Plain:
    """A mixin that changes nothing."""


class _Flow(pp.SinglePhaseFlow):
    """Pressure Dirichlet west and east, values 5 and 2, the other sides sealed."""

    def bc_type_darcy_flux(self, sd):
        sides = self.domain_boundary_sides(sd)
        return pp.BoundaryCondition(sd, sides.west + sides.east, "dir")

    def bc_values_pressure(self, bg):
        sides = self.domain_boundary_sides(bg)
        values = np.zeros(bg.num_cells)
        values[sides.west] = 5.0
        values[sides.east] = 2.0
        return values


def _run_flow(model_class, wrapper, **extra):
    class Model(model_class, SquareDomainOrthogonalFractures, _Flow):
        def darcy_flux_discretization(self, subdomains):
            return wrapper(self.darcy_keyword, subdomains, nd=self.nd)

    params = {
        "times_to_export": [],
        "grid_type": "simplex",
        "meshing_arguments": {"cell_size": 0.25},
        "fracture_indices": [],
        "material_constants": {
            "solid": pp.SolidConstants(permeability=0.5, porosity=0.25)
        },
    } | extra
    model = Model(params)
    pp.run_time_dependent_model(model)
    return model, model.equation_system.evaluate(
        model.pressure(model.mdg.subdomains())
    )


def test_differentiable_flux_uses_mpfa_with_mpxa_mpfa():
    """``DarcysLawAd`` chooses the differentiable flux by ``isinstance(..., MpfaAd)``;
    with ``mpxa.MpfaAd`` it must give the MPFA solution, not PorePy's TPFA one."""
    _, expected = _run_flow(DarcysLawAd, pp.ad.MpfaAd)
    _, tpfa = _run_flow(DarcysLawAd, pp.ad.TpfaAd)
    _, tested = _run_flow(DarcysLawAd, mpxa.MpfaAd)
    scale = np.max(np.abs(expected))
    # The two methods differ on this grid, so the test can tell them apart.
    assert np.max(np.abs(expected - tpfa)) > 1e-3 * scale
    np.testing.assert_allclose(tested, expected, rtol=0, atol=1e-10 * scale)


def test_circumcenters_with_mpxa_tpfa():
    """Cell centers of simplex grids move to circumcenters when the Darcy flux is a
    ``pp.ad.TpfaAd``, and so they must with ``mpxa.TpfaAd``."""
    extra = {"meshing_arguments": {"cell_size": 0.25, "circumcenter_threshold": 0.3}}
    expected, p_expected = _run_flow(_Plain, pp.ad.TpfaAd, **extra)
    tested, p_tested = _run_flow(_Plain, mpxa.TpfaAd, **extra)

    sd_expected = expected.mdg.subdomains()[0]
    sd_tested = tested.mdg.subdomains()[0]
    np.testing.assert_array_equal(sd_tested.cell_centers, sd_expected.cell_centers)
    nodes = sd_tested.cell_nodes().tocsc().indices.reshape(-1, 3)
    vertex_means = sd_tested.nodes[:, nodes].mean(axis=2)
    assert np.max(np.abs(sd_tested.cell_centers - vertex_means)) > 1e-3

    scale = np.max(np.abs(p_expected))
    np.testing.assert_allclose(p_tested, p_expected, rtol=0, atol=1e-10 * scale)
