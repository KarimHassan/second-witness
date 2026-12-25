# SCOPE: these tests do NOT show that discharge_slot_cap_wh computes correct values.
# The documentation gives no layout for `fields` or `tables` and no formula for the result,
# so no valid input or expected energy can be derived without guessing.
# Only the stated signature is checked. A pass is not evidence of numerical correctness.

import inspect

from akkudoktoreos.devices.models.storage import discharge_slot_cap_wh


def test_signature_has_documented_parameters_in_order():
    # Expected names and order are copied from the given signature.
    expected = ["fields", "tables", "soc_wh", "storage", "slot_duration_h", "scale"]
    assert list(inspect.signature(discharge_slot_cap_wh).parameters) == expected


def test_signature_has_no_default_values():
    # The given signature declares no defaults, so all 6 arguments are required.
    parameters = inspect.signature(discharge_slot_cap_wh).parameters.values()
    assert all(p.default is inspect.Parameter.empty for p in parameters)


# NOT SETTLED: the layout of `fields` and `tables` (shapes, axes, column meanings, units, how `storage` indexes them) is not given; what is it?
# NOT SETTLED: "raw discharge energy" has no formula; how do SoC, minimum SoC, power limit, `slot_duration_h`, `scale` and efficiency determine it, and is it measured before or after losses?
