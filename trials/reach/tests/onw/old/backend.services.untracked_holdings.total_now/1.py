import inspect
import numbers
from typing import Optional, get_type_hints

import numpy as np

from backend.services.untracked_holdings import total_now

# Coverage limit: these tests check only the interface and the kind of value returned.
# They do NOT verify the amount, its agreement with ledger.net_worth, or the
# flag-off behaviour. The documentation does not say how to control the flag or
# what ledger.net_worth takes and returns, so passing is no evidence that the
# total is correct.


def test_total_now_takes_a_single_base_argument():
    # Documented signature: total_now(base)
    assert list(inspect.signature(total_now).parameters) == ["base"]


def test_total_now_declares_str_in_and_optional_float_out():
    # Documented signature: (base: str) -> Optional[float]
    hints = get_type_hints(total_now)
    assert hints["base"] is str
    assert hints["return"] == Optional[float]


def test_total_now_returns_none_or_a_finite_amount():
    # Optional[float]: either None (flag off) or an amount; no arithmetic is implied.
    result = total_now("USD")
    if result is not None:
        assert isinstance(result, numbers.Real)
        assert not isinstance(result, bool)
        assert np.isfinite(result)


# NOT SETTLED: the flag and the source of the total are not specified, so which setting turns the flag off, and which part of ledger.net_worth's result is the band's total?
# NOT SETTLED: "today" has no stated timezone or cut-off, so which calendar date should be used when the server's, the user's and UTC dates differ?
