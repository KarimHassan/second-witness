# Scope: these tests check only the declared interface. They do NOT show that the
# total is correct or that None is returned while the flag is off. The documentation
# does not give the flag's name or the shape of ledger.net_worth's result, so
# testing either behaviour would require guessing.
import inspect
from typing import Optional, get_type_hints

from backend.services.untracked_holdings import total_now


def test_total_now_takes_a_single_base_argument():
    # documented signature: (base) -> one parameter
    assert list(inspect.signature(total_now).parameters) == ["base"]


def test_total_now_base_is_annotated_as_str():
    # documented signature: base: str
    assert get_type_hints(total_now)["base"] is str


def test_total_now_is_annotated_to_return_optional_float():
    # documented signature: -> Optional[float]
    assert get_type_hints(total_now)["return"] == Optional[float]


# NOT SETTLED: the band's total "read from net worth's own fold" has no stated source field or shape, so which part of ledger.net_worth(...)'s result should it equal for a given base?
# NOT SETTLED: "None while the flag is off" does not identify the flag, so what is it called, how is it set, and what should be returned when it is on but the band holds nothing (0.0 or None)?
