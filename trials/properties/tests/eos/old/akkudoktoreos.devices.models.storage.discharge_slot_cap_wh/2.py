# IMPORTANT: these tests do NOT show that discharge_slot_cap_wh is correct.
# They check only that it can be imported and has the documented parameters.
# No numerical result is tested: the documentation gives no formula and does not
# describe the layout of `fields` or `tables`, so no valid input or expected
# energy can be derived from it. A pass is not evidence of numerical correctness.

import inspect

from akkudoktoreos.devices.models.storage import discharge_slot_cap_wh


def test_discharge_slot_cap_wh_is_callable():
    assert callable(discharge_slot_cap_wh)


def test_discharge_slot_cap_wh_has_documented_parameters_in_order():
    # Expected names and order are copied from the documented signature.
    parameters = list(inspect.signature(discharge_slot_cap_wh).parameters)
    assert parameters == [
        "fields",
        "tables",
        "soc_wh",
        "storage",
        "slot_duration_h",
        "scale",
    ]


# NOT SETTLED: the shapes, indices and units of `fields` and `tables`, and how `storage` selects from them, are not given; what layout should a caller build?
# NOT SETTLED: "raw discharge energy" has no formula; how do state of charge, minimum charge, power limits, efficiency, `slot_duration_h` and `scale` determine it, and is it measured before or after losses?
