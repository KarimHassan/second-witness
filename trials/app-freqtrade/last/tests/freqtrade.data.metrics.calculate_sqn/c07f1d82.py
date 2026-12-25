import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_sqn


def _sqn(profits, starting_balance=1000.0):
    trades = pd.DataFrame({"profit_abs": profits})
    return calculate_sqn(trades, starting_balance)


def test_returns_finite_float_with_only_profit_abs_column():
    result = _sqn([10.0, -5.0, 20.0, 15.0])

    assert isinstance(result, float)
    assert np.isfinite(result)


def test_result_takes_number_of_trades_into_account():
    base = [10.0, 20.0, 30.0, 40.0]  # N = 4, mean = 100 / 4 = 25
    repeated = base * 2  # N = 8, mean = 200 / 8 = 25, same set of values

    assert _sqn(repeated) != pytest.approx(_sqn(base))


def test_result_takes_standard_deviation_into_account():
    narrow = [20.0, 30.0, 20.0, 30.0]  # N = 4, mean = 100 / 4 = 25, deviations are +/-5
    wide = [5.0, 45.0, 5.0, 45.0]  # N = 4, mean = 100 / 4 = 25, deviations are +/-20

    assert _sqn(narrow) != pytest.approx(_sqn(wide))


# LOOKS WRONG: SQN "takes into account both the number of trades and their standard deviation", but I would expect mean profit (expectancy) to be named too, since Tharp's measure rates average result relative to its variability.

# NOT SETTLED: No formula is given for SQN. Is it sqrt(N) * mean / std, is std the sample or population version, and is N capped (for example at 100)?
# NOT SETTLED: The role of starting_balance is not stated. Are profits divided by it (or converted to R-multiples by some risk unit) before the mean and std are taken, and should it affect the result?
