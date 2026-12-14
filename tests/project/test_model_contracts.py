"""Model families expose only outputs for the selected problem."""

import pytest

from machine_learning_lib.pipeline.problems import problem_type
from machine_learning_lib.types import Capabilities


@pytest.mark.parametrize(
    ("problem", "field"),
    [("binary", "probability"), ("multiclass", "probabilities"), ("regression", "value")],
)
def test_multi_problem_fields(problem, field):
    caps = Capabilities(
        frozenset({"binary", "multiclass", "regression"}),
        frozenset({"probability", "probabilities", "value"}),
        1,
    )
    assert caps.fields_for(problem) == {field}
    definition = problem_type(problem)
    definition.check_estimator(caps)
    assert definition.required_output == field


def test_custom_estimator_fields_are_preserved():
    caps = Capabilities(frozenset({"binary"}), frozenset({"probability", "value"}), 1)
    assert caps.fields_for("binary") == {"probability", "value"}
    with pytest.raises(ValueError, match="regression"):
        caps.fields_for("regression")
