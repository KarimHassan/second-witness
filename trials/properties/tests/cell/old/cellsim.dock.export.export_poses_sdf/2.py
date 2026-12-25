# SCOPE: these tests check only the call signature. They are NOT evidence that the
# exported SDF, its properties or the returned pose count are correct.
# The documentation does not say how to build a DockingResult (fields, pose type,
# affinity or seed storage), so no behavioural test can be written without guessing.

import inspect

import pytest

from cellsim.dock.export import export_poses_sdf


def _parameters():
    return inspect.signature(export_poses_sdf).parameters


def test_parameter_names_and_order():
    # Documented: result, out_path, then include_properties, top_k, extra_props
    assert list(_parameters()) == [
        "result",
        "out_path",
        "include_properties",
        "top_k",
        "extra_props",
    ]


@pytest.mark.parametrize("name", ["result", "out_path"])
def test_required_parameters_are_positional_without_defaults(name):
    parameter = _parameters()[name]
    # Documented before the "*" and with no default
    assert parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert parameter.default is inspect.Parameter.empty


@pytest.mark.parametrize(
    "name, default",
    [
        ("include_properties", True),  # documented: bool=True
        ("top_k", None),  # documented: Optional[int]=None
        ("extra_props", None),  # documented: Optional[dict]=None
    ],
)
def test_optional_parameters_are_keyword_only_with_documented_defaults(name, default):
    parameter = _parameters()[name]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is default


# NOT SETTLED: the structure of DockingResult is not given, so the pose count, top_k, skipping of bad poses and SDF properties are untested; how is a minimal valid result (and a bad pose) constructed?
# NOT SETTLED: Kd_nM has no stated formula or temperature; which equation, gas constant and temperature convert affinity_kcalmol to Kd_nM?
