# These tests do NOT show that discharge_slot_cap_wh computes correct values.
# The documentation gives no layout for `fields` or `tables` and no formula, so
# no valid input or expected energy can be derived from it. Only the stated
# interface is checked. A pass says nothing about the numerical result.

import inspect

from akkudoktoreos.devices.models.storage import discharge_slot_cap_wh


def test_discharge_slot_cap_wh_is_callable():
    assert callable(discharge_slot_cap_wh)


def test_discharge_slot_cap_wh_has_documented_parameters_in_order():
    parameters = list(inspect.signature(discharge_slot_cap_wh).parameters)

    # Taken directly from the documented signature.
    assert parameters == [
        "fields",
        "tables",
        "soc_wh",
        "storage",
        "slot_duration_h",
        "scale",
    ]


# NOT SETTLED: the shapes, row and column meanings and units of `fields` and `tables`, and how `storage` indexes them, are not given; what layout should a caller supply?
# NOT SETTLED: "raw discharge energy" and `scale` have no definition or formula (limits, efficiency, DC or delivered side); how is the returned Wh calculated from the inputs?
