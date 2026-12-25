"""Interface checks for discharge_slot_cap_wh.

These tests do NOT show that the function computes the correct energy. The
documentation gives neither the layout of `fields` and `tables` nor a formula,
so no valid input or expected value can be derived from it without guessing.
A passing run shows only that the function imports and has the stated parameters.
"""

import inspect

from akkudoktoreos.devices.models.storage import discharge_slot_cap_wh


def test_function_is_callable():
    assert callable(discharge_slot_cap_wh)


def test_parameters_match_documented_signature():
    # Names and order are copied from the given signature.
    expected = ["fields", "tables", "soc_wh", "storage", "slot_duration_h", "scale"]
    assert list(inspect.signature(discharge_slot_cap_wh).parameters) == expected


# NOT SETTLED: the shapes, dtypes, rows, columns and units of `fields` and `tables`, and what `storage` indexes, are not given; what layout must a caller supply?
# NOT SETTLED: "raw discharge energy" has no formula and `scale` no meaning; is it energy drawn from the store or delivered after efficiency, and how do SoC limits, power limits, slot duration and `scale` enter it?
