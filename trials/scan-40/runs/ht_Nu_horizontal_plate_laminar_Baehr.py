import numpy as np
import pytest

from ht.conv_external import Nu_horizontal_plate_laminar_Baehr


@pytest.mark.parametrize(
    "Re, Pr, expected",
    [
        # Pr < 0.005: 1.128 * sqrt(1e4) * sqrt(0.001) = 112.8 * 0.0316227766 = 3.5670492
        (1e4, 0.001, 3.5670492),
        # Pr < 0.005: 1.128 * sqrt(100) * sqrt(0.004) = 11.28 * 0.0632455532 = 0.7134098
        (100.0, 0.004, 0.7134098),
        # 0.005 < Pr < 0.05: 1.0 * sqrt(1e5) * sqrt(0.006) = sqrt(600) = 24.494897
        (1e5, 0.006, 24.494897),
        # 0.005 < Pr < 0.05: 1.0 * sqrt(1e4) * sqrt(0.01) = 100 * 0.1 = 10
        (1e4, 0.01, 10.0),
        # 0.005 < Pr < 0.05: 1.0 * sqrt(2500) * sqrt(0.04) = 50 * 0.2 = 10
        (2500.0, 0.04, 10.0),
        # 0.6 < Pr < 10: 0.664 * sqrt(1e5) * 0.7**(1/3) = 209.97524 * 0.8879040 = 186.43785
        (1e5, 0.7, 186.43785),
        # 0.6 < Pr < 10: 0.664 * sqrt(1e4) * 1**(1/3) = 66.4
        (1e4, 1.0, 66.4),
        # 0.6 < Pr < 10: 0.664 * sqrt(1e4) * 8**(1/3) = 66.4 * 2 = 132.8
        (1e4, 8.0, 132.8),
        # Pr > 10: 0.678 * sqrt(1e4) * 11**(1/3) = 67.8 * 2.2239801 = 150.78585
        (1e4, 11.0, 150.78585),
        # Pr > 10: 0.678 * sqrt(1e4) * 27**(1/3) = 67.8 * 3 = 203.4
        (1e4, 27.0, 203.4),
        # Pr > 10: 0.678 * sqrt(400) * 1000**(1/3) = 13.56 * 10 = 135.6
        (400.0, 1000.0, 135.6),
    ],
)
def test_documented_correlation_in_each_range(Re, Pr, expected):
    assert Nu_horizontal_plate_laminar_Baehr(Re, Pr) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("Pr", [0.001, 0.02, 0.7, 50.0])
def test_nusselt_scales_with_square_root_of_reynolds(Pr):
    low = Nu_horizontal_plate_laminar_Baehr(1e3, Pr)
    high = Nu_horizontal_plate_laminar_Baehr(4e3, Pr)
    # sqrt(4e3 / 1e3) = sqrt(4) = 2
    assert high / low == pytest.approx(2.0, rel=1e-12)


@pytest.mark.parametrize(
    "Pr_low, Pr_high, ratio",
    [
        # Pr < 0.005, exponent 1/2: sqrt(0.004 / 0.001) = 2
        (0.001, 0.004, 2.0),
        # 0.005 < Pr < 0.05, exponent 1/2: sqrt(0.04 / 0.01) = 2
        (0.01, 0.04, 2.0),
        # 0.6 < Pr < 10, exponent 1/3: (8 / 1)**(1/3) = 2
        (1.0, 8.0, 2.0),
        # Pr > 10, exponent 1/3: (216 / 27)**(1/3) = 2
        (27.0, 216.0, 2.0),
    ],
)
def test_prandtl_exponent_in_each_range(Pr_low, Pr_high, ratio):
    low = Nu_horizontal_plate_laminar_Baehr(1e4, Pr_low)
    high = Nu_horizontal_plate_laminar_Baehr(1e4, Pr_high)
    assert high / low == pytest.approx(ratio, rel=1e-12)


def test_zero_reynolds_gives_zero_nusselt():
    # 0.664 * sqrt(0) * 0.7**(1/3) = 0
    assert Nu_horizontal_plate_laminar_Baehr(0.0, 0.7) == pytest.approx(0.0, abs=1e-12)


# NOT SETTLED: No equation is given for 0.05 <= Pr <= 0.6 (e.g. liquid metals or gas mixtures), so which formula, interpolation or error should apply there?
# NOT SETTLED: The strict inequalities leave Pr = 0.005, 0.05, 0.6 and 10 unassigned (0.05 and 0.6 also border the gap), so which coefficient and exponent apply at each of these values?
