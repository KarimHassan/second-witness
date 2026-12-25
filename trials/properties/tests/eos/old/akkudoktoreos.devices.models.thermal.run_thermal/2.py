# WARNING: these tests are NOT evidence that run_thermal computes correct results.
# They check its interface only. The documentation does not give the layout of
# `data` or the thermal and electrical equations, so no simulated temperature,
# energy, run share or return code can be derived from it independently.
# A pass must not be cited as numerical validation.

import inspect

from akkudoktoreos.devices.models import thermal
from akkudoktoreos.devices.models.thermal import run_thermal


def test_run_thermal_has_documented_parameters_in_order():
    # Taken directly from the documented signature.
    expected = [
        "data",
        "start_slot",
        "temperature0",
        "previous_share",
        "heat_w",
        "temperatures",
        "electric_wh",
        "share",
    ]
    assert list(inspect.signature(run_thermal).parameters) == expected


def test_run_thermal_is_annotated_to_return_int():
    # The annotation may be stored as the type or as its string form.
    assert inspect.signature(run_thermal).return_annotation in (int, "int")


def test_module_defines_device_data_names():
    # The documentation refers to `D_*` for the arrays in `data`.
    assert any(name.startswith("D_") for name in dir(thermal))


# NOT SETTLED: the contents of `data` and the equations for temperature, electric energy, run share and the operating table are not given; what are the D_* entries, their shapes and units, and how are the results calculated from them?
# NOT SETTLED: "the 1-based slot" could count from the start of the horizon or from `start_slot`; which is returned when `start_slot` is greater than 0?
