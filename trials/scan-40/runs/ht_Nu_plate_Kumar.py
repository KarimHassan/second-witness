import numpy as np
import pytest

from ht.conv_plate import Nu_plate_Kumar

# Nu = C1 * Re^m * Pr^0.33 * (mu/mu_wall)^0.17
#
# (C1, m) are from the Kumar (1984) table as reproduced by Ayub (2003) and in
# heat exchanger handbooks. The table was recalled from memory, not checked
# against a copy of either source. The docstring examples independently agree
# only with the 30 degree, high-Re entry.
#
# Re values are chosen away from the range boundaries, and angles are limited to
# tabulated rows (including the "<= 30" and ">= 65" end rows).

TABLE_CASES = [
    # angle, Re, C1, m
    (30, 0.5, 0.718, 0.349),     # 0.718*0.5^0.349*Pr^0.33
    (30, 5, 0.718, 0.349),       # 0.718*5^0.349*Pr^0.33
    (30, 50, 0.348, 0.663),      # 0.348*50^0.663*Pr^0.33
    (30, 5000, 0.348, 0.663),    # 0.348*5000^0.663*Pr^0.33
    (45, 5, 0.718, 0.349),       # 0.718*5^0.349*Pr^0.33
    (45, 50, 0.400, 0.598),      # 0.400*50^0.598*Pr^0.33
    (45, 5000, 0.300, 0.663),    # 0.300*5000^0.663*Pr^0.33
    (50, 5, 0.630, 0.333),       # 0.630*5^0.333*Pr^0.33
    (50, 100, 0.291, 0.591),     # 0.291*100^0.591*Pr^0.33
    (50, 5000, 0.130, 0.732),    # 0.130*5000^0.732*Pr^0.33
    (60, 5, 0.562, 0.326),       # 0.562*5^0.326*Pr^0.33
    (60, 100, 0.306, 0.529),     # 0.306*100^0.529*Pr^0.33
    (60, 5000, 0.108, 0.703),    # 0.108*5000^0.703*Pr^0.33
    (65, 5, 0.562, 0.326),       # 0.562*5^0.326*Pr^0.33
    (65, 100, 0.331, 0.503),     # 0.331*100^0.503*Pr^0.33
    (65, 5000, 0.087, 0.718),    # 0.087*5000^0.718*Pr^0.33
]


@pytest.mark.parametrize("angle, Re, C1, m", TABLE_CASES)
@pytest.mark.parametrize("Pr", [0.7, 7.0])
def test_tabulated_coefficients(angle, Re, C1, m, Pr):
    # Expected = C1 * Re^m * Pr^0.33, using the row noted in TABLE_CASES
    expected = C1 * Re**m * Pr**0.33
    result = Nu_plate_Kumar(Re=Re, Pr=Pr, chevron_angle=angle)
    np.testing.assert_allclose(result, expected, rtol=1e-10)


@pytest.mark.parametrize("angle, Re, C1, m", [
    (0, 5, 0.718, 0.349),        # <= 30 row: 0.718*5^0.349*3^0.33
    (15, 2000, 0.348, 0.663),    # <= 30 row: 0.348*2000^0.663*3^0.33
    (75, 100, 0.331, 0.503),     # >= 65 row: 0.331*100^0.503*3^0.33
    (90, 5000, 0.087, 0.718),    # >= 65 row: 0.087*5000^0.718*3^0.33
])
def test_end_rows_of_table(angle, Re, C1, m):
    expected = C1 * Re**m * 3.0**0.33
    result = Nu_plate_Kumar(Re=Re, Pr=3.0, chevron_angle=angle)
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_documented_example_without_wall_correction():
    # 0.348 * 2000^0.663 * 0.7^0.33 = 0.348 * 154.38 * 0.88896 = 47.76
    result = Nu_plate_Kumar(Re=2000, Pr=0.7, chevron_angle=30)
    np.testing.assert_allclose(result, 47.757818892853955, rtol=1e-10)


def test_documented_example_with_wall_correction():
    # 47.757818892853955 * (1e-3/8e-4)^0.17 = 47.7578 * 1.03866 = 49.604
    result = Nu_plate_Kumar(Re=2000, Pr=0.7, chevron_angle=30,
                            mu=1e-3, mu_wall=8e-4)
    np.testing.assert_allclose(result, 49.604284135097544, rtol=1e-10)


@pytest.mark.parametrize("mu, mu_wall", [
    (1e-3, 5e-4),    # ratio 2, factor 2^0.17
    (5e-4, 1e-3),    # ratio 0.5, factor 0.5^0.17
    (2e-3, 2e-3),    # ratio 1, factor 1
])
def test_wall_viscosity_correction(mu, mu_wall):
    # 0.300 * 1000^0.663 * 5^0.33 * (mu/mu_wall)^0.17
    expected = 0.300 * 1000**0.663 * 5.0**0.33 * (mu / mu_wall)**0.17
    result = Nu_plate_Kumar(Re=1000, Pr=5.0, chevron_angle=45,
                            mu=mu, mu_wall=mu_wall)
    np.testing.assert_allclose(result, expected, rtol=1e-10)

# NOT SETTLED: For angles between the tabulated rows (such as 35, 55 or 62 degrees), should the function use the next higher row, the next lower or nearest row, or interpolate?
# NOT SETTLED: The C1 and m values are not in the documentation and these tests use values recalled from memory; do they match the table in Ayub (2003), apart from the 30 degree high-Re pair that the examples confirm?
# NOT SETTLED: At an exact range boundary (Re = 10, 20, 100, 300, 400 or 500, depending on angle), which side's coefficients apply, given that Nu jumps there?
# NOT SETTLED: If only one of mu and mu_wall is given, should the correction be silently omitted (my expectation) or should an error be raised?
