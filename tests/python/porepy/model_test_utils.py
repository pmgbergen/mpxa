"""Helpers shared by the tests that compare a PorePy model run with mpxa's
discretizations to the same run with PorePy's own."""

import numpy as np
import porepy as pp


def assert_models_equal(
    expected: pp.Model, tested: pp.Model, scale_variables: tuple[str, ...] = ("u",)
) -> None:
    """Assert that all variables of ``tested`` equal those of ``expected`` to 1e-10.

    Each variable is compared to the largest absolute value of that variable in
    ``expected``, but never to less than the largest absolute value of any of
    ``scale_variables`` that are in the model. Variables that are zero up to round-off
    (a rotation under a rigid translation, say) are thus compared at round-off of the
    solution, not of themselves.

    Args:
        expected: The model run with PorePy's discretizations.
        tested: The model run with mpxa's discretizations.
        scale_variables: Names of the variables that set the lowest scale. Names not in
            the model are ignored.
    """

    def values(model: pp.Model, name: str) -> np.ndarray:
        return model.equation_system.get_variable_values(
            variables=[name], time_step_index=0
        )

    names = {v.name for v in expected.equation_system.variables}
    assert names == {v.name for v in tested.equation_system.variables}
    present = [name for name in scale_variables if name in names]
    assert present, "none of the scale variables is in the model"
    floor = max(np.max(np.abs(values(expected, name))) for name in present)
    for name in sorted(names):
        x_expected = values(expected, name)
        x_tested = values(tested, name)
        assert x_expected.size == x_tested.size, name
        scale = max(np.max(np.abs(x_expected)), floor)
        np.testing.assert_allclose(
            x_tested, x_expected, rtol=0, atol=1e-10 * scale, err_msg=name
        )
