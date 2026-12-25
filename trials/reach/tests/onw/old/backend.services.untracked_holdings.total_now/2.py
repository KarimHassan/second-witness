import inspect
import math

import pytest

from backend.services.untracked_holdings import total_now


def test_takes_a_single_base_argument():
    # documented signature: total_now(base: str)
    params = list(inspect.signature(total_now).parameters)
    assert params == ["base"]  # one parameter, named "base"


@pytest.mark.parametrize("base", ["USD", "EUR"])
def test_returns_none_or_a_finite_amount(base):
    # documented return: Optional[float]; None is reserved for "flag off"
    result = total_now(base)
    if result is not None:
        assert isinstance(result, (int, float))  # an amount
        assert not isinstance(result, bool)  # a flag value is not an amount
        assert math.isfinite(result)  # a total cannot be NaN or infinite


def test_repeated_reads_of_unchanged_data_agree():
    # "the band's total today": same day and same data give the same total
    first = total_now("USD")
    second = total_now("USD")
    if first is None:
        assert second is None  # flag still off
    else:
        assert second == pytest.approx(first)  # second total = first total


# NOT SETTLED: the flag that turns the result into None is not named or located, so which setting controls it, and what is its default?
# NOT SETTLED: the fold's output and the band's part of it are not described, so which entries of ledger.net_worth are summed, and are they converted into `base`?
