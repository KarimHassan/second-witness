import inspect

import pytest

from akkudoktoreos.devices.models.storage import discharge_slot_cap_wh

# SCOPE: these tests do NOT show that discharge_slot_cap_wh is correct.
# The documentation does not define the contents of `fields` or `tables`, so no
# valid call can be built, and no energy value can be derived, without guessing.


def test_signature_matches_documentation():
    # Expected names and order are copied from the documented signature.
    # This checks the interface only, not any calculation.
    parameters = inspect.signature(discharge_slot_cap_wh).parameters
    assert list(parameters) == [
        "fields",
        "tables",
        "soc_wh",
        "storage",
        "slot_duration_h",
        "scale",
    ]


def test_discharge_energy_behaviour_not_verified():
    # Reported as skipped so that a passing run is not read as proof of the calculation.
    pytest.skip(
        "NOT VERIFIED: the layout of `fields` and `tables` and the definition of "
        "the raw discharge energy are not documented."
    )


# NOT SETTLED: the shape, dtype, column order, units and `storage` indexing of `fields` and `tables` are not given; what is their exact layout, or which public builder creates them?
# NOT SETTLED: "raw discharge energy" and `scale` are undefined; is the result measured at the cells or after conversion losses, which limits (minimum SoC, power, curves) apply, and what does `scale` multiply?
