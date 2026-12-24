import numpy as np
import pytest

from ht.conv_tube_bank import dP_Zukauskas

# The equation is dP = N_L * chi * (rho * Vmax**2 / 2) * f.
# chi and f are read from charts that the documentation does not tabulate.
# Most tests therefore check relations that hold for any chart values.

# Two pitch layouts, both taken from the documented examples (ST != SL and ST == SL).
CASES = [
    dict(Re=13943.0, n=7, ST=0.0313, SL=0.0343, D=0.0164, rho=1.217, Vmax=12.6),
    dict(Re=13943.0, n=7, ST=0.0313, SL=0.0313, D=0.0164, rho=1.217, Vmax=12.6),
]


@pytest.mark.parametrize("case", CASES)
def test_result_is_finite_and_positive(case):
    # N_L, chi, rho*Vmax**2/2 and f are all positive, so dP > 0.
    result = dP_Zukauskas(**case)
    assert np.isfinite(result)
    assert result > 0


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("n", [1, 14, 30])
def test_proportional_to_number_of_rows(case, n):
    # chi and f are unchanged, so dP(n) = dP(7) * n / 7.
    expected = dP_Zukauskas(**case) * n / 7
    assert dP_Zukauskas(**dict(case, n=n)) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("factor", [0.5, 3.0, 800.0])
def test_proportional_to_density(case, factor):
    # At fixed Re, dP(factor*rho) = factor * dP(rho).
    expected = factor * dP_Zukauskas(**case)
    result = dP_Zukauskas(**dict(case, rho=case["rho"] * factor))
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("factor", [0.5, 2.0, 3.0])
def test_proportional_to_velocity_squared(case, factor):
    # Re is a separate argument and is held fixed, so dP scales as factor**2.
    expected = factor**2 * dP_Zukauskas(**case)
    result = dP_Zukauskas(**dict(case, Vmax=case["Vmax"] * factor))
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("factor", [0.5, 2.0, 10.0])
def test_depends_on_geometry_only_through_pitch_ratios(case, factor):
    # chi and f depend on Re, ST/D and SL/D. Scaling ST, SL and D together
    # leaves these unchanged, and no other length appears in the equation.
    scaled = dict(case, ST=case["ST"] * factor, SL=case["SL"] * factor,
                  D=case["D"] * factor)
    assert dP_Zukauskas(**scaled) == pytest.approx(dP_Zukauskas(**case), rel=1e-9)


def test_textbook_tube_bank_chart_reading():
    # Staggered bank example in Bergman et al. (values recalled, not supplied here):
    # chi ~ 1.04, f ~ 0.35
    # rho*Vmax**2/2 = 1.217 * 12.6**2 / 2 = 96.60546 Pa
    # dP = 7 * 1.04 * 96.60546 * 0.35 = 246.15 Pa
    # The 10% tolerance allows for chart-reading error.
    expected = 7 * 1.04 * (1.217 * 12.6**2 / 2) * 0.35
    assert dP_Zukauskas(**CASES[0]) == pytest.approx(expected, rel=0.10)

# NOT SETTLED: No argument or rule says whether the bank is aligned or staggered (ST == SL meaning aligned is only an inference), so how should a caller specify an aligned bank with ST != SL or a staggered bank with ST == SL?
# NOT SETTLED: The chi and f chart values, digitization and interpolation scheme are not given, so what reference values of chi and f should the absolute pressure drop be checked against, and to what tolerance?
# NOT SETTLED: Behaviour for Re or pitch ratios beyond the charted curves is unstated, so should the function clamp, extrapolate or raise an error?
# NOT SETTLED: The note says "Example 2" matches [2] to 0.3%, but I recall the textbook's staggered case as about 246 Pa against 235.2 (first example) and 161.1 (second), so which example and published value are meant?
