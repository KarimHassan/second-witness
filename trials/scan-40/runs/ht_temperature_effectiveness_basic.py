import numpy as np
import pytest

from ht.hx import temperature_effectiveness_basic

RTOL = 1e-9


def check(R1, NTU1, subtype, expected):
    result = temperature_effectiveness_basic(R1=R1, NTU1=NTU1, subtype=subtype)
    assert result == pytest.approx(expected, rel=RTOL, abs=0)


def test_parallel_R1_below_one():
    # (1 - exp(-2*1.5))/1.5 = (1 - 0.049787)/1.5 = 0.633475
    check(0.5, 2.0, "parallel", (1 - np.exp(-3.0)) / 1.5)


def test_parallel_R1_above_one():
    # (1 - exp(-1.5*3))/3 = (1 - 0.011109)/3 = 0.329630
    check(2.0, 1.5, "parallel", (1 - np.exp(-4.5)) / 3.0)


def test_counterflow_R1_below_one():
    # (1 - exp(-1))/(1 - 0.5*exp(-1)) = 0.632121/0.816060 = 0.774600
    check(0.5, 2.0, "counterflow", (1 - np.exp(-1.0)) / (1 - 0.5 * np.exp(-1.0)))


def test_counterflow_R1_above_one():
    # (1 - exp(1.5))/(1 - 2*exp(1.5)) = -3.481689/-7.963378 = 0.437213
    check(2.0, 1.5, "counterflow", (1 - np.exp(1.5)) / (1 - 2 * np.exp(1.5)))


def test_counterflow_balanced_limit():
    # limit of the counterflow equation as R1 -> 1 is NTU1/(1 + NTU1) = 3/4
    check(1.0, 3.0, "counterflow", 0.75)


def test_counterflow_documented_example():
    # (1 - exp(-3.6))/(1 - 0.1*exp(-3.6)) = 0.972676/0.997268 = 0.975341
    check(0.1, 4.0, "counterflow", 0.9753412729761263)


def test_crossflow_approximate_R1_below_one():
    # 2^0.22 = 1.16474, 2^0.78 = 1.71712
    # 1 - exp(1.16474/0.5*(exp(-0.85856) - 1)) = 1 - exp(-1.34232) = 0.73876
    expected = 1 - np.exp(2.0**0.22 / 0.5 * (np.exp(-0.5 * 2.0**0.78) - 1))
    check(0.5, 2.0, "crossflow approximate", expected)


def test_crossflow_approximate_R1_above_one():
    # 1.5^0.22 = 1.09330, 1.5^0.78 = 1.37199
    # 1 - exp(1.09330/2*(exp(-2.74398) - 1)) = 1 - exp(-0.51149) = 0.40040
    expected = 1 - np.exp(1.5**0.22 / 2.0 * (np.exp(-2.0 * 1.5**0.78) - 1))
    check(2.0, 1.5, "crossflow approximate", expected)


def test_mixed_1_R1_below_one():
    # K = 1 - exp(-1) = 0.632121; 1 - exp(-0.632121/0.5) = 0.717546
    K = 1 - np.exp(-1.0)
    check(0.5, 2.0, "crossflow, mixed 1", 1 - np.exp(-K / 0.5))


def test_mixed_1_R1_above_one():
    # K = 1 - exp(-3) = 0.950213; 1 - exp(-0.950213/2) = 0.378180
    K = 1 - np.exp(-3.0)
    check(2.0, 1.5, "crossflow, mixed 1", 1 - np.exp(-K / 2.0))


def test_mixed_2_R1_below_one():
    # K = 1 - exp(-2) = 0.864665; (1 - exp(-0.432332))/0.5 = 0.702012
    K = 1 - np.exp(-2.0)
    check(0.5, 2.0, "crossflow, mixed 2", (1 - np.exp(-K * 0.5)) / 0.5)


def test_mixed_2_R1_above_one():
    # K = 1 - exp(-1.5) = 0.776870; (1 - exp(-1.553740))/2 = 0.394272
    K = 1 - np.exp(-1.5)
    check(2.0, 1.5, "crossflow, mixed 2", (1 - np.exp(-K * 2.0)) / 2.0)


def test_both_mixed_R1_below_one():
    # K1 = 0.864665, K2 = 0.632121
    # 1/(1.156518 + 0.790988 - 0.5) = 1/1.447506 = 0.690844
    K1 = 1 - np.exp(-2.0)
    K2 = 1 - np.exp(-1.0)
    check(0.5, 2.0, "crossflow, mixed 1&2", 1 / (1 / K1 + 0.5 / K2 - 1 / 2.0))


def test_both_mixed_R1_above_one():
    # K1 = 0.776870, K2 = 0.950213
    # 1/(1.287222 + 2.104791 - 0.666667) = 1/2.725346 = 0.366926
    K1 = 1 - np.exp(-1.5)
    K2 = 1 - np.exp(-3.0)
    check(2.0, 1.5, "crossflow, mixed 1&2", 1 / (1 / K1 + 2.0 / K2 - 1 / 1.5))


@pytest.mark.parametrize(
    "subtype", ["parallel", "counterflow", "crossflow, mixed 1&2"]
)
def test_stream_symmetry(subtype):
    # For symmetric arrangements P2 = R1*P1(R1, NTU1) = P1(1/R1, R1*NTU1)
    # Here R1 = 0.4, NTU1 = 2.5, so 1/R1 = 2.5 and R1*NTU1 = 1.0
    P1 = temperature_effectiveness_basic(0.4, 2.5, subtype)
    P2 = temperature_effectiveness_basic(2.5, 1.0, subtype)
    assert P2 == pytest.approx(0.4 * P1, rel=RTOL, abs=0)


def test_mixed_1_and_mixed_2_are_stream_swaps():
    # R1 = 0.4, NTU1 = 2.5: swapping streams gives R = 2.5, NTU = 1.0
    # and P_swapped = 0.4*P1
    P1 = temperature_effectiveness_basic(0.4, 2.5, "crossflow, mixed 1")
    P2 = temperature_effectiveness_basic(2.5, 1.0, "crossflow, mixed 2")
    assert P2 == pytest.approx(0.4 * P1, rel=RTOL, abs=0)


def test_default_subtype_is_crossflow():
    # The signature gives subtype='crossflow' as the default
    default = temperature_effectiveness_basic(0.5, 2.0)
    explicit = temperature_effectiveness_basic(0.5, 2.0, "crossflow")
    assert default == pytest.approx(explicit, rel=RTOL, abs=0)


# NOT SETTLED: The text offers an exact integral and a separate 'crossflow approximate' key, but the Notes say the crossflow case is only an approximation; should 'crossflow' (the default) return the exact integral, as I would expect, or the approximation?
# NOT SETTLED: At R1 = 0 the crossflow, mixed 1, mixed 2 and mixed 1&2 equations divide by zero; should these return the limit 1 - exp(-NTU1), as I would expect, or raise an error?
# NOT SETTLED: At NTU1 = 0 the mixed 1&2 equation (and the exact crossflow integral form) divides by zero; should these return the limit P1 = 0, as I would expect, or raise an error?
