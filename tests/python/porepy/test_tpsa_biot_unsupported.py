"""Cases that PorePy's TPFA, MPFA and TPSA reject or do not compute, and mpxa's answer.

A model must not get a result from mpxa that PorePy would not give: where PorePy raises,
mpxa raises too (with the same exception type where PorePy's is a deliberate
``NotImplementedError``); where PorePy computes something mpxa does not, mpxa raises
``NotImplementedError`` instead of ignoring the request. Where mpxa is stricter than
PorePy, or where PorePy's own exception is incidental (an ``IndexError`` from a wrong
array size), only mpxa's exception is specified.
"""

import numpy as np
import porepy as pp
import pytest

import mpxa

FLUX = {"Tpfa": (pp.Tpfa, mpxa.Tpfa), "Mpfa": (pp.Mpfa, mpxa.Mpfa)}


def _grid(dim: int) -> pp.Grid:
    sd = pp.CartGrid([2] * dim)
    sd.compute_geometry()
    return sd


def _parameters(sd: pp.Grid, **extra) -> dict:
    parameters = {
        "second_order_tensor": pp.SecondOrderTensor(np.ones(sd.num_cells)),
        "bc": pp.BoundaryCondition(sd),
        "ambient_dimension": max(sd.dim, 1),
    }
    parameters.update(extra)
    return parameters


def _discretize(cls, sd: pp.Grid, parameters: dict) -> dict:
    data = pp.initialize_data({}, "flow", parameters)
    data[pp.DISCRETIZATION_MATRICES] = {"flow": {}}
    cls("flow").discretize(sd, data)
    return data[pp.DISCRETIZATION_MATRICES]["flow"]


@pytest.mark.parametrize("name", FLUX)
@pytest.mark.parametrize("dim", [2, 3])
def test_tensor_with_wrong_number_of_cells(name, dim):
    """PorePy fails on an index error; mpxa checks the size in C++ (otherwise it would
    read outside the tensor)."""
    sd = _grid(dim)
    pp_class, mpxa_class = FLUX[name]
    wrong = pp.SecondOrderTensor(np.ones(sd.num_cells - 1))
    parameters = _parameters(sd, second_order_tensor=wrong)
    with pytest.raises(IndexError):
        _discretize(pp_class, sd, parameters)
    with pytest.raises(ValueError, match="one value per cell"):
        _discretize(mpxa_class, sd, parameters)


@pytest.mark.parametrize("name", FLUX)
def test_robin_conditions(name):
    """PorePy discretizes Robin conditions; mpxa does not and says so."""
    sd = _grid(2)
    pp_class, mpxa_class = FLUX[name]
    bc = pp.BoundaryCondition(sd, sd.tags["domain_boundary_faces"], "rob")
    parameters = _parameters(sd, bc=bc)
    _discretize(pp_class, sd, parameters)
    with pytest.raises(RuntimeError, match="Robin"):
        _discretize(mpxa_class, sd, parameters)


@pytest.mark.parametrize("name", FLUX)
def test_missing_boundary_condition(name):
    sd = _grid(2)
    pp_class, mpxa_class = FLUX[name]
    parameters = _parameters(sd)
    del parameters["bc"]
    with pytest.raises(KeyError):
        _discretize(pp_class, sd, parameters)
    with pytest.raises(KeyError):
        _discretize(mpxa_class, sd, parameters)


@pytest.mark.parametrize(
    "name, key, value",
    [
        ("Tpfa", "reconstruct_on_internal_faces", True),
        ("Mpfa", "reconstruct_on_internal_faces", True),
        ("Mpfa", "specified_cells", np.array([0])),
        ("Mpfa", "specified_faces", np.array([0])),
        ("Mpfa", "specified_nodes", np.array([0])),
        ("Mpfa", "update_discretization", True),
    ],
)
def test_requests_that_mpxa_does_not_compute_raise(name, key, value):
    """PorePy computes a partial discretization, or the pressure trace on internal
    faces, on request; mpxa would ignore the key and return other matrices."""
    sd = _grid(2)
    with pytest.raises(NotImplementedError, match=key):
        _discretize(FLUX[name][1], sd, _parameters(sd, **{key: value}))


@pytest.mark.parametrize("false", [False, 0, np.False_, None])
@pytest.mark.parametrize("name", FLUX)
def test_keys_set_to_false_or_none_are_absent(name, false):
    sd = _grid(2)
    expected = _discretize(FLUX[name][1], sd, _parameters(sd))
    parameters = _parameters(
        sd, reconstruct_on_internal_faces=false, update_discretization=false
    )
    if name == "Mpfa":
        parameters["specified_cells"] = None
    actual = _discretize(FLUX[name][1], sd, parameters)
    assert (actual["flux"] != expected["flux"]).nnz == 0


@pytest.mark.parametrize("dim", [0, 1, 2, 3])
@pytest.mark.parametrize("name", FLUX)
def test_lower_dimensional_grids_are_discretized_as_in_porepy(name, dim):
    """The fracture and intersection subdomains of a fractured model (3d and 2d models
    have 2d, 1d and 0d subdomains) are accepted."""
    sd = _grid(dim) if dim else pp.PointGrid(np.zeros(3))
    if dim == 0:
        sd.compute_geometry()
    pp_class, mpxa_class = FLUX[name]
    parameters = _parameters(sd)
    expected = _discretize(pp_class, sd, parameters)
    actual = _discretize(mpxa_class, sd, parameters)
    assert actual["flux"].shape == expected["flux"].shape
    if dim:
        assert abs(actual["flux"] - expected["flux"]).max() < 1e-12


@pytest.mark.parametrize("name", FLUX)
def test_vector_source_with_other_ambient_dimension_matches_porepy(name):
    """A 2d grid in a 3d model: the vector source has three components per cell."""
    sd = _grid(2)
    pp_class, mpxa_class = FLUX[name]
    parameters = _parameters(sd, ambient_dimension=3)
    expected = _discretize(pp_class, sd, parameters)
    actual = _discretize(mpxa_class, sd, parameters)
    assert (
        actual["vector_source"].shape
        == expected["vector_source"].shape
        == (
            sd.num_faces,
            3 * sd.num_cells,
        )
    )
    assert abs(actual["vector_source"] - expected["vector_source"]).max() < 1e-12


def test_mpfa_eta_is_ignored():
    """Documented difference: PorePy honours ``mpfa_eta`` in MPFA, mpxa ignores it (its
    MPFA-O uses the PorePy default); the matrices do not depend on it."""
    sd = _grid(2)
    plain = _discretize(mpxa.Mpfa, sd, _parameters(sd))
    with_eta = _discretize(mpxa.Mpfa, sd, _parameters(sd, mpfa_eta=0.3))
    assert (plain["flux"] != with_eta["flux"]).nnz == 0
