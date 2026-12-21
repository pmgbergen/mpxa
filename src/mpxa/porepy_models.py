"""Mixins for PorePy models that use mpxa's discretizations."""

from __future__ import annotations

import porepy as pp

import mpxa


class MpxaFluxDiscretizationMixin:
    """Lets a PorePy model re-discretize fluxes with ``mpxa.Tpfa`` and ``mpxa.Mpfa``.

    Every poromechanics and thermo-poromechanics model of PorePy registers its Darcy
    flux (and Fourier flux) discretization for re-discretization in every non-linear
    iteration, through ``add_nonlinear_diffusive_flux_discretization``. That method
    accepts a discretization only if its type is exactly ``pp.Tpfa`` or ``pp.Mpfa``
    (``type(...) in [pp.Mpfa, pp.Tpfa]`` in ``solution_strategy.py``), so a subclass,
    ``mpxa.Tpfa`` or ``mpxa.Mpfa``, raises a ``TypeError``. The mixin admits exactly
    these two classes and leaves every other discretization to PorePy, which keeps its
    rejection of unrelated types. If PorePy relaxes its test to ``issubclass``, the
    mixin does nothing more than PorePy and can be dropped.

    Mix it in before the PorePy model classes, together with the overrides that select
    mpxa's discretizations::

        class Model(
            mpxa.MpxaFluxDiscretizationMixin,
            pp.poromechanics.TpsaPoromechanicsMixin,
            pp.Poromechanics,
        ):
            def stress_discretization(self, subdomains):
                return mpxa.TpsaAd(self.stress_keyword, subdomains, self.nd)

            def darcy_flux_discretization(self, subdomains):
                return mpxa.MpfaAd(self.darcy_keyword, subdomains, self.nd)

    Add an override of ``fourier_flux_discretization`` in a thermo-poromechanics model.

    PorePy's TPSA model for thermo-poromechanics does not include the thermal stress
    (the force from thermal expansion), and mpxa reproduces that model.
    """

    def add_nonlinear_diffusive_flux_discretization(
        self, discretization: pp.ad.MergedOperator
    ) -> None:
        """Register an mpxa TPFA or MPFA discretization for re-discretization.

        Args:
            discretization: The flux discretization to register. If its type is
                ``mpxa.Tpfa`` or ``mpxa.Mpfa`` it is appended to the model's list of
                non-linear diffusive flux discretizations unless it is in the list
                already; any other type is handled by PorePy, which raises a
                ``TypeError`` for those it does not support.
        """
        if type(discretization._discr) in (mpxa.Tpfa, mpxa.Mpfa):
            # Same uniqueness rule as PorePy's method.
            if discretization not in self._nonlinear_diffusive_flux_discretizations:
                self._nonlinear_diffusive_flux_discretizations.append(discretization)
        else:
            super().add_nonlinear_diffusive_flux_discretization(discretization)
