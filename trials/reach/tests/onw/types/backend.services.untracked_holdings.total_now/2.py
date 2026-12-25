import inspect
import math
import numbers
from typing import Optional, get_type_hints

from backend.services.untracked_holdings import total_now


def test_takes_a_single_base_argument():
    # documented signature: total_now(base) -> exactly one parameter
    assert list(inspect.signature(total_now).parameters) == ["base"]


def test_declares_documented_types():
    hints = get_type_hints(total_now)
    # documented: base: str
    assert hints["base"] is str
    # documented: -> Optional[float]
    assert hints["return"] == Optional[float]


def test_returns_none_or_a_finite_amount():
    result = total_now("USD")
    # documented: None while the flag is off, otherwise the band's total as a float
    if result is not None:
        assert isinstance(result, numbers.Real)
        assert not isinstance(result, bool)
        assert math.isfinite(result)


# NOT SETTLED: "None while the flag is off" does not name the flag or say how it is set, so neither the off nor the on state can be set up; which flag is it?
# NOT SETTLED: "The band's total" read from ledger.net_worth does not say what the band contains or which part of that result holds it; which holdings and which field make up the total in `base`?
