import numpy as np
import pytest

from ht.hx import NTU_from_P_basic


def unmixed_series_P1(NTU1, R1):
    # Exact crossflow, both fluids unmixed:
    # P1 = 1/(R1*NTU1) * sum_{n>=0} [1 - e^-NTU1 * sum_{m<=n} NTU1^m/m!]
    #                              * [1 - e^-(R1 NTU1) * sum_{m<=n} (R1 NTU1)^m/m!]
    a, b = NTU1, R1*NTU1
    term_a, term_b = np.exp(-a), np.exp(-b)
    cdf_a, cdf_b = term_a, term_b
    total = 0.0
    for n in range(100):
        total += (1.0 - cdf_a)*(1.0 - cdf_b)
        term_a *= a/(n + 1)
        term_b *= b/(n + 1)
        cdf_a += term_a
        cdf_b += term_b
    return total/b


@pytest.mark.parametrize("P1, R1, expected", [
    # -1/(0.1-1)*ln((0.0975-1)/(0.975-1)) = ln(36.1)/0.9
    (0.975, 0.1, np.log(36.1)/0.9),
    # -1/(0.5-1)*ln((0.25-1)/(0.5-1)) = 2*ln(1.5) = 0.810930
    (0.5, 0.5, 2.0*np.log(1.5)),
    # -1/(2-1)*ln((0.6-1)/(0.3-1)) = -ln(4/7) = 0.559616
    (0.3, 2.0, np.log(1.75)),
])
def test_counterflow(P1, R1, expected):
    assert NTU_from_P_basic(P1, R1, subtype='counterflow') == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("P1, expected", [
    # Limit of the counterflow equation as R1 -> 1: P1/(1 - P1)
    (0.5, 1.0),  # 0.5/0.5
    (0.75, 3.0),  # 0.75/0.25
])
def test_counterflow_balanced(P1, expected):
    assert NTU_from_P_basic(P1, 1.0, subtype='counterflow') == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("P1, R1, expected", [
    # ln(-1/(0.5*1.5 - 1))/1.5 = ln(4)/1.5 = 0.924196
    (0.5, 0.5, np.log(4.0)/1.5),
    # ln(-1/(0.2*3 - 1))/3 = ln(2.5)/3 = 0.305430
    (0.2, 2.0, np.log(2.5)/3.0),
    # ln(-1/(0.4*2 - 1))/2 = ln(5)/2 = 0.804719
    (0.4, 1.0, np.log(5.0)/2.0),
])
def test_parallel(P1, R1, expected):
    assert NTU_from_P_basic(P1, R1, subtype='parallel') == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("P1, R1, expected", [
    # -ln(1 + 0.5*ln(0.5))/0.5 = -2*ln(0.653426) = 0.85105
    (0.5, 0.5, -2.0*np.log(1.0 + 0.5*np.log(0.5))),
    # -ln(1 + 2*ln(0.7))/2 = -ln(0.286650)/2 = 0.6247
    (0.3, 2.0, -0.5*np.log(1.0 + 2.0*np.log(0.7))),
])
def test_crossflow_mixed_1(P1, R1, expected):
    result = NTU_from_P_basic(P1, R1, subtype='crossflow, mixed 1')
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("P1, R1, expected", [
    # -ln(1 + ln(1 - 0.25)/0.5) = -ln(0.424636) = 0.856523
    (0.5, 0.5, -np.log(1.0 + np.log(0.75)/0.5)),
    # -ln(1 + ln(1 - 0.6)/2) = -ln(0.541855) = 0.612757
    (0.3, 2.0, -np.log(1.0 + np.log(0.4)/2.0)),
])
def test_crossflow_mixed_2(P1, R1, expected):
    result = NTU_from_P_basic(P1, R1, subtype='crossflow, mixed 2')
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("NTU1, R1", [(1.0, 1.0), (0.5, 2.0), (2.0, 0.5)])
def test_crossflow_both_mixed(NTU1, R1):
    # 1/P1 = 1/(1-e^-NTU1) + R1/(1-e^-(R1 NTU1)) - 1/NTU1
    # (1, 1): P1 = 0.462117; (0.5, 2): P1 = 0.269873; (2, 0.5): P1 = 0.690844
    P1 = 1.0/(1.0/(1.0 - np.exp(-NTU1))
              + R1/(1.0 - np.exp(-R1*NTU1))
              - 1.0/NTU1)
    result = NTU_from_P_basic(P1, R1, subtype='crossflow, mixed 1&2')
    assert result == pytest.approx(NTU1, rel=1e-6)


@pytest.mark.parametrize("NTU1, R1", [(1.0, 1.0), (2.0, 0.5), (0.5, 2.0)])
def test_crossflow_approximate(NTU1, R1):
    # P1 = 1 - exp(NTU1^0.22/R1 * (exp(-R1*NTU1^0.78) - 1))
    # (1, 1): P1 = 0.468536; (2, 0.5): P1 = 0.738757
    P1 = 1.0 - np.exp(NTU1**0.22/R1*(np.exp(-R1*NTU1**0.78) - 1.0))
    result = NTU_from_P_basic(P1, R1, subtype='crossflow approximate')
    assert result == pytest.approx(NTU1, rel=1e-6)


@pytest.mark.parametrize("NTU1, R1", [(1.0, 1.0), (2.0, 0.5), (0.5, 2.0), (3.0, 1.0)])
def test_crossflow_unmixed(NTU1, R1):
    # P1 is computed from the exact series at a chosen NTU1, which must be recovered
    P1 = unmixed_series_P1(NTU1, R1)
    result = NTU_from_P_basic(P1, R1, subtype='crossflow')
    assert result == pytest.approx(NTU1, rel=1e-6)


def test_default_subtype_is_unmixed_crossflow():
    # Series value at NTU1 = 1.5, R1 = 0.8
    P1 = unmixed_series_P1(1.5, 0.8)
    assert NTU_from_P_basic(P1, 0.8) == pytest.approx(1.5, rel=1e-6)


def test_parallel_unreachable_effectiveness_raises():
    # 0.99*(1 + 0.1) = 1.089 > 1, so the logarithm argument is negative
    with pytest.raises(ValueError):
        NTU_from_P_basic(P1=0.99, R1=0.1, subtype='parallel')


# WORDING: "subtype : float" in the Parameters section, it should be "subtype : str".
# WORDING: "a bounded solver is first use" in the Notes, it should be "a bounded solver is first used".
