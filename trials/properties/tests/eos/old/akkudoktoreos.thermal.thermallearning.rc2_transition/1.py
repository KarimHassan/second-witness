# These tests do NOT show that rc2_transition is numerically correct.
# The documentation gives neither the fields of RoomModel nor the layout of the
# returned array, so no expected value can be derived without guessing.
# The numerical check is reported as skipped so that it is not mistaken for a pass.
import inspect

import pytest

from akkudoktoreos.thermal.thermallearning import rc2_transition


def test_signature_matches_documentation():
    # Documented signature: (model, seconds)
    assert list(inspect.signature(rc2_transition).parameters) == ["model", "seconds"]


def test_exact_transition_values():
    pytest.skip(
        "Not verified: RoomModel fields, their units, the equations and the "
        "returned array layout are not documented."
    )


# NOT SETTLED: RoomModel's fields, units and two-node network are not given, so which resistances, capacitances and heat-input paths define the room/mass equations?
# NOT SETTLED: "transition" does not define the returned array, so what are its shape, state order (room, mass) and input column order (watts, outdoor °C), and are the input matrices included?
