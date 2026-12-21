"""The class hierarchy of mpxa's TPFA and MPFA in PorePy: ``mpxa.Tpfa`` and
``mpxa.Mpfa`` are ``pp.Tpfa`` and ``pp.Mpfa``, with only ``discretize`` replaced, and
PorePy's partial update, which would run PorePy code on mpxa's data, is refused."""

import porepy as pp
import pytest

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
