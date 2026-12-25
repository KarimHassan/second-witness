import inspect

import pytest

from akkudoktoreos.devices.models.storage import discharge_slot_cap_wh

# THESE TESTS DO NOT SHOW THAT THE FUNCTION IS CORRECT.
# The documentation does not define the layout of `fields` or `tables`: their shapes,
# dtypes, axis order, column meanings or units. No valid call can be built from it
# without guessing, so no returned value is checked here.
# A passing signature test is not evidence about the calculation.


def test_signature_matches_documentation():
    # The documented signature lists these six parameters in this order.
    parameters = inspect.signature(discharge_slot_cap_wh).parameters
    assert list(parameters) == [
        "fields",
        "tables",
        "soc_wh",
        "storage",
        "slot_duration_h",
        "scale",
    ]


def test_discharge_energy_value_not_verified():
    # Reported as a skip so that the missing check is visible in the test results.
    pytest.skip(
        "Discharge energy is NOT verified: the documentation does not define "
        "the contents of `fields` and `tables` or the calculation."
    )


# NOT SETTLED: the inputs `fields` and `tables` are undocumented; what are their shapes, axis order, column meanings and units, and how does `storage` index them?
# NOT SETTLED: "raw discharge energy" and `scale` are undefined; is the energy measured at the cells or at the output, which losses, power limits and SoC limits apply, and what does `scale` multiply?
