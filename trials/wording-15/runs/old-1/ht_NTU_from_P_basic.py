import numpy as np
import pytest

from ht.hx import NTU_from_P_basic


def crossflow_unmixed_P(NTU1, R1):
    # Exact series for crossflow with both fluids unmixed (Mason):
    # P1 = 1/(R1*NTU1) * sum_n [1 - e^-NTU1 * sum_{m<=n} NTU1^m/m!]
    #                        * [1 - e^-(R1*NTU1) * sum_{m<=n} (R1*NTU1)^m/m!]
    x, y = NTU1, R1 * NTU1
    n = np.arange(1, 80)
    tx = np.concatenate(([1.0], np.cumprod(x / n)))
    ty = np.concatenate(([1.0], np.cumprod(y / n)))
    a = 1.0 - np.exp(-x) * np.cumsum(tx)
    b = 1.0 - np.exp(-y) * np.cumsum(ty)
    return float(np.sum(a * b) / y)


def mixed_both_P(NTU1, R1):
    # 1/P1 = 1/(1 - e^-NTU1) + R1/(1 - e^-(R1*NTU1)) - 1/NTU1
    return float(1.0 / (1.0 / (1.0 - np.exp(-NTU1))
                        + R1 / (1.0 - np.exp(-R1 * NTU1))
                        - 1.0 / NTU1))


@pytest.mark.parametrize("P1, R1, expected", [
    # 1/(1-0.5) * ln((1-0.25)/(1-0.5)) = 2*ln(1.5) = 0.8109302
    (0.5, 0.5, 2.0 * np.log(1.5)),
    # 1/(1-3) * ln((1-0.6)/(1-0.2)) = -0.5*ln(0.5) = 0.3465736
    (0.2, 3.0, 0.5 * np.log(2.0)),
    # 1/(1-0.1) * ln((1-0.0975)/(1-0.975)) = ln(36.1)/0.9 = 3.9847699
    (0.975, 0.1, np.log(36.1) / 0.9),
])
def test_counterflow(P1, R1, expected):
    result = NTU_from_P_basic(P1=P1, R1=R1, subtype='counterflow')
    assert result == pytest.approx(expected, rel=1e-10)


def test_counterflow_balanced_limit():
    # Limit R1 -> 1 of the counterflow equation: P1/(1-P1) = 0.75/0.25 = 3
    result = NTU_from_P_basic(P1=0.75, R1=1.0, subtype='counterflow')
    assert result == pytest.approx(3.0, rel=1e-8)


@pytest.mark.parametrize("P1, R1, expected", [
    # -ln(1 - 0.4*1.5)/1.5 = -ln(0.4)/1.5 = 0.6108605
    (0.4, 0.5, -np.log(0.4) / 1.5),
    # -ln(1 - 0.2*4)/4 = -ln(0.2)/4 = 0.4023595
    (0.2, 3.0, -np.log(0.2) / 4.0),
    # -ln(1 - 0.3*2)/2 = -ln(0.4)/2 = 0.4581454
    (0.3, 1.0, -np.log(0.4) / 2.0),
])
def test_parallel(P1, R1, expected):
    result = NTU_from_P_basic(P1=P1, R1=R1, subtype='parallel')
    assert result == pytest.approx(expected, rel=1e-10)


def test_parallel_unreachable_effectiveness_raises():
    # Maximum P1 is 1/(1+0.1) = 0.90909, so 0.99 cannot be reached
    with pytest.raises(ValueError):
        NTU_from_P_basic(P1=0.99, R1=0.1, subtype='parallel')


@pytest.mark.parametrize("P1, R1, expected", [
    # -(1/0.5)*ln(1 + 0.5*ln(0.5)) = -2*ln(0.6534264) ~ 0.85105
    (0.5, 0.5, -2.0 * np.log(1.0 + 0.5 * np.log(0.5))),
    # -(1/2)*ln(1 + 2*ln(0.7)) = -0.5*ln(0.2866501) ~ 0.62475
    (0.3, 2.0, -0.5 * np.log(1.0 + 2.0 * np.log(0.7))),
])
def test_crossflow_mixed_1(P1, R1, expected):
    result = NTU_from_P_basic(P1=P1, R1=R1, subtype='crossflow, mixed 1')
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("P1, R1, expected", [
    # -ln(1 + ln(1 - 0.25)/0.5) = -ln(0.4246359) ~ 0.85652
    (0.5, 0.5, -np.log(1.0 + np.log(0.75) / 0.5)),
    # -ln(1 + ln(1 - 0.6)/2) = -ln(0.5418546) ~ 0.61276
    (0.3, 2.0, -np.log(1.0 + np.log(0.4) / 2.0)),
])
def test_crossflow_mixed_2(P1, R1, expected):
    result = NTU_from_P_basic(P1=P1, R1=R1, subtype='crossflow, mixed 2')
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("NTU1, R1", [
    (0.5, 0.5),
    (1.0, 1.0),
    (2.0, 0.7),
    (1.0, 2.0),
])
def test_crossflow_unmixed_recovers_NTU(NTU1, R1):
    # P1 comes from the exact series at a known NTU1, which must be returned
    P1 = crossflow_unmixed_P(NTU1, R1)
    result = NTU_from_P_basic(P1=P1, R1=R1, subtype='crossflow')
    assert result == pytest.approx(NTU1, rel=1e-6)


def test_default_subtype_is_crossflow():
    # Series evaluated at NTU1 = 1.5, R1 = 0.8
    P1 = crossflow_unmixed_P(1.5, 0.8)
    assert NTU_from_P_basic(P1=P1, R1=0.8) == pytest.approx(1.5, rel=1e-6)


@pytest.mark.parametrize("NTU1, R1", [
    # R1=1: 1/P1 = 2/0.6321206 - 1 = 2.163953, P1 ~ 0.46212
    (1.0, 1.0),
    # R1=0.5: 1/P1 = 1.581977 + 0.5/0.3934693 - 1 = 1.852718, P1 ~ 0.53975
    (1.0, 0.5),
    # R1=2: 1/P1 = 1.581977 + 2/0.8646647 - 1 = 2.895012, P1 ~ 0.34542
    (1.0, 2.0),
    # Small NTU1, well below the maximum of P1
    (0.2, 1.0),
])
def test_crossflow_mixed_both_recovers_lower_NTU(NTU1, R1):
    P1 = mixed_both_P(NTU1, R1)
    result = NTU_from_P_basic(P1=P1, R1=R1, subtype='crossflow, mixed 1&2')
    assert result == pytest.approx(NTU1, rel=1e-6)


def test_crossflow_approximate_is_monotonic():
    results = [NTU_from_P_basic(P1=P1, R1=0.5, subtype='crossflow approximate')
               for P1 in (0.2, 0.4, 0.6, 0.8)]
    assert np.all(np.diff(results) > 0)
    assert results[0] > 0


# LOOKS WRONG: `subtype : float` is stated in the Parameters section, but it should be `str`, since the signature and the listed values are all strings.

# NOT SETTLED: No equation is given for 'crossflow approximate'; which correlation (with which exponents and source) is it meant to invert?
