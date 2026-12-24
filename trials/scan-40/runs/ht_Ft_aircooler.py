import numpy as np
import pytest

from ht.air_cooler import Ft_aircooler

CASES = [(1, 1), (1, 2), (2, 2), (1, 3), (3, 3), (1, 4), (2, 4), (4, 4)]  # (Ntp, rows)

THI, TCI = 400.0, 300.0
SPAN = THI - TCI


def r_from_p(p, R):
    # q = R*p = (Thi-Tho)/(Thi-Tci), p = (Tco-Tci)/(Thi-Tci)
    # counterflow end differences divided by (Thi-Tci): 1-p and 1-q
    # r = dTlm/(Thi-Tci) = (q-p)/ln((1-p)/(1-q)); r = 1-p when p == q
    q = R * p
    if abs(q - p) < 1e-12:
        return 1.0 - p
    return (q - p) / (np.log1p(-p) - np.log1p(-q))


def temperatures(R, r):
    # Bisection for p: r falls from 1 at p=0 towards 0 at p=1/max(1, R)
    lo, hi = 0.0, 1.0 / max(1.0, R)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if r_from_p(mid, R) > r:
            lo = mid
        else:
            hi = mid
    p = 0.5 * (lo + hi)
    return THI, THI - R * p * SPAN, TCI, TCI + p * SPAN  # Thi, Tho, Tci, Tco


def outlet_ratio(K, R, rows):
    # Exact (Tho-Tci)/(Thi-Tci) for one tube pass, tube fluid mixed in each row,
    # air unmixed; from the energy balance on each row in turn.
    # K = 1 - exp(-NTU_air/rows), R = C_air/C_tube
    if rows == 1:
        series = 1.0
    elif rows == 2:
        series = 1.0 + R * K**2
    elif rows == 3:
        series = 1.0 + R * K**2 * (3 - K) + 1.5 * R**2 * K**4
    else:
        series = (1.0 + R * K**2 * (6 - 4 * K + K**2)
                  + 4 * R**2 * K**4 * (2 - K) + 8.0 / 3.0 * R**3 * K**6)
    return np.exp(-rows * K * R) * series


def exact_single_pass_Ft(R, r, rows):
    Thi, Tho, Tci, Tco = temperatures(R, r)
    p = (Tco - Tci) / (Thi - Tci)
    target = (Tho - Tci) / (Thi - Tci)
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if outlet_ratio(mid, R, rows) > target:
            lo = mid
        else:
            hi = mid
    ntu_crossflow = -rows * np.log1p(-0.5 * (lo + hi))
    ntu_counterflow = p / r  # Q/(C_air*dTlm)
    return ntu_counterflow / ntu_crossflow  # Ft = UA_counterflow/UA_crossflow


@pytest.mark.parametrize("rows", [1, 2, 3, 4])
@pytest.mark.parametrize("R", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("r", [0.7, 0.8, 0.9])
def test_single_pass_matches_exact_crossflow_solution(rows, R, r):
    # expected = (p/r)/NTU_exact, documented error < 0.1%
    expected = exact_single_pass_Ft(R, r, rows)
    result = Ft_aircooler(*temperatures(R, r), Ntp=1, rows=rows)
    assert result == pytest.approx(expected, rel=1e-3)


def test_one_row_hand_calculation():
    # R = (400-380)/(320-300) = 1; dTlm = 80 (equal ends); r = 80/100 = 0.8
    # p = 20/100 = 0.2; NTU = -ln(1 + ln(1-0.2)/1) = -ln(0.776856) = 0.252499
    # Ft = (0.2/0.8)/0.252499 = 0.99010
    result = Ft_aircooler(400.0, 380.0, 300.0, 320.0, Ntp=1, rows=1)
    assert result == pytest.approx(0.99010, rel=1e-3)


def test_documented_example():
    # Documented output, not independently derived (coefficients are not given)
    # inputs: R = 80/70; r = (10/ln(30/20))/100 = 0.246630
    result = Ft_aircooler(Thi=125.0, Tho=45.0, Tci=25.0, Tco=95.0, Ntp=1, rows=4)
    assert result == pytest.approx(0.550509360409, abs=1e-9)


@pytest.mark.parametrize("Ntp, rows", CASES)
def test_follows_documented_series_form(Ntp, rows):
    # 1 - Ft = sum_{i=1..4} sum_{k=1..4} a_ik*(1-r)^k*sin(2i*atan(R))
    # 16 coefficients (4 x 4): fit on 36 points, residual must vanish
    matrix, lhs = [], []
    for R in [0.3, 0.6, 0.9, 1.4, 2.0, 3.0]:
        for r in [0.45, 0.55, 0.65, 0.73, 0.82, 0.9]:
            matrix.append([(1 - r)**k * np.sin(2 * i * np.arctan(R))
                           for i in range(1, 5) for k in range(1, 5)])
            lhs.append(1.0 - Ft_aircooler(*temperatures(R, r), Ntp=Ntp, rows=rows))
    matrix, lhs = np.array(matrix), np.array(lhs)
    coeffs = np.linalg.lstsq(matrix, lhs, rcond=None)[0]
    np.testing.assert_allclose(matrix @ coeffs, lhs, rtol=0, atol=1e-8)


@pytest.mark.parametrize("Ntp, rows", CASES)
def test_tends_to_one_for_vanishing_duty(Ntp, rows):
    # R = 0.001/0.001 = 1; r = 99.999/100 = 0.99999
    # every term has (1-r)^k = (1e-5)^k, so Ft -> 1
    result = Ft_aircooler(400.0, 399.999, 300.0, 300.001, Ntp=Ntp, rows=rows)
    assert result == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("Ntp, rows", CASES)
def test_continuous_at_equal_end_differences(Ntp, rows):
    # Tho = 370, Tco = 330: both end differences are 70, so dTlm -> 70
    # expected = mean of the values just either side of R = 1
    below = Ft_aircooler(400.0, 370.0001, 300.0, 330.0, Ntp=Ntp, rows=rows)
    above = Ft_aircooler(400.0, 369.9999, 300.0, 330.0, Ntp=Ntp, rows=rows)
    result = Ft_aircooler(400.0, 370.0, 300.0, 330.0, Ntp=Ntp, rows=rows)
    assert result == pytest.approx(0.5 * (below + above), abs=1e-7)


@pytest.mark.parametrize("Ntp, rows", CASES)
def test_depends_only_on_dimensionless_groups(Ntp, rows):
    # R = 80/70 and r = 0.246630 are unchanged by T -> a*T + b
    base = Ft_aircooler(125.0, 45.0, 25.0, 95.0, Ntp=Ntp, rows=rows)
    shifted = Ft_aircooler(398.15, 318.15, 298.15, 368.15, Ntp=Ntp, rows=rows)  # +273.15
    scaled = Ft_aircooler(250.0, 90.0, 50.0, 190.0, Ntp=Ntp, rows=rows)  # *2
    assert shifted == pytest.approx(base, rel=1e-10)
    assert scaled == pytest.approx(base, rel=1e-10)


def test_defaults_are_one_pass_one_row():
    # default Ntp=1, rows=1
    args = (125.0, 45.0, 25.0, 95.0)
    assert Ft_aircooler(*args) == pytest.approx(Ft_aircooler(*args, Ntp=1, rows=1), rel=1e-14)


# NOT SETTLED: The a_ik coefficients are not given, so multi-pass values and the exact 4-decimal results cannot be derived independently; which published table supplies each of the 8 cases?
# NOT SETTLED: Combinations outside the 8 listed (such as rows=5, rows=6, or Ntp=2 with rows=3) have only unspecified "approximations"; which coefficient set should each use, or should they raise an error?
# NOT SETTLED: The "< 0.1%" error has no stated range of R and r (the documented example has r = 0.247); over what range does it hold, and what should happen outside it?
# NOT SETTLED: The multi-pass circuit arrangement is not stated (counter-cross or co-current-cross, mixing between passes); which arrangement do the multi-pass coefficients represent? I would expect counter-cross.
