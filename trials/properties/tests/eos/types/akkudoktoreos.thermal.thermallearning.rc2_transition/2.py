# These tests check only the published signature of rc2_transition.
# They do NOT verify any numerical result, so passing them is not evidence that the
# transition is correct. The documentation given does not define the RoomModel fields
# or the layout of the returned array, so no expected value can be derived from it.

import inspect

import numpy as np  # noqa: F401

from akkudoktoreos.thermal.thermallearning import rc2_transition


def test_parameters_are_model_then_seconds():
    # Documented signature: (model, seconds)
    assert list(inspect.signature(rc2_transition).parameters) == ["model", "seconds"]


def test_parameters_have_no_defaults():
    # Documented signature gives no default for either parameter
    parameters = inspect.signature(rc2_transition).parameters.values()
    assert all(p.default is inspect.Parameter.empty for p in parameters)


def test_annotations_match_documented_types():
    # Documented: model: RoomModel, seconds: float, return: np.ndarray
    # str() covers both evaluated and postponed (string) annotations
    signature = inspect.signature(rc2_transition)
    assert "RoomModel" in str(signature.parameters["model"].annotation)
    assert "float" in str(signature.parameters["seconds"].annotation)
    assert "ndarray" in str(signature.return_annotation)


# NOT SETTLED: RoomModel's fields, units and room/mass circuit (where heat and outdoor coupling enter) are not given; what are they, and which differential equations do they define?
# NOT SETTLED: the returned array's shape and ordering are not given; is it an augmented matrix or separate blocks stacked, and in what order are room, mass, watts and outdoor temperature?
