import numpy as np
import pytest

from cellsim.cell.partitioning import neutral_fraction


@pytest.mark.parametrize("ion_type", ["acid", "base"])
@pytest.mark.parametrize("pKa", [3.0, 7.4, 9.5])
def test_half_ionised_when_ph_equals_pka(ion_type, pKa):
    # 1 / (1 + 10**0) = 1 / 2 = 0.5
    assert neutral_fraction(pKa, pKa, ion_type) == pytest.approx(0.5, rel=1e-12)


@pytest.mark.parametrize(
    "pH, pKa, expected",
    [
        (7.4, 4.4, 1.0 / 1001.0),    # 1 / (1 + 10**(7.4 - 4.4)) = 1 / (1 + 1000)
        (5.4, 4.4, 1.0 / 11.0),      # 1 / (1 + 10**(5.4 - 4.4)) = 1 / (1 + 10)
        (2.4, 4.4, 100.0 / 101.0),   # 1 / (1 + 10**(2.4 - 4.4)) = 1 / (1 + 0.01)
        (7.0, 9.0, 100.0 / 101.0),   # 1 / (1 + 10**(7 - 9)) = 1 / 1.01
    ],
)
def test_acid_follows_henderson_hasselbalch(pH, pKa, expected):
    assert neutral_fraction(pH, pKa, "acid") == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "pH, pKa, expected",
    [
        (7.4, 9.4, 1.0 / 101.0),     # 1 / (1 + 10**(9.4 - 7.4)) = 1 / (1 + 100)
        (8.4, 9.4, 1.0 / 11.0),      # 1 / (1 + 10**(9.4 - 8.4)) = 1 / (1 + 10)
        (7.4, 4.4, 1000.0 / 1001.0), # 1 / (1 + 10**(4.4 - 7.4)) = 1 / (1 + 0.001)
        (5.0, 9.0, 1.0 / 10001.0),   # 1 / (1 + 10**(9 - 5)) = 1 / (1 + 10000)
    ],
)
def test_base_follows_henderson_hasselbalch(pH, pKa, expected):
    assert neutral_fraction(pH, pKa, "base") == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "pH, pKa",
    [(1.0, 4.4), (4.4, 4.4), (7.4, 4.4), (7.4, 9.4), (13.0, 7.0)],
)
def test_neutral_drug_is_always_fully_permeant(pH, pKa):
    # A neutral drug has f_neutral = 1 at any pH and pKa
    assert neutral_fraction(pH, pKa, "neutral") == pytest.approx(1.0, rel=1e-12)


def test_acid_neutral_fraction_decreases_as_ph_rises():
    # An acid loses its proton, and so becomes charged, as pH rises
    values = np.array([neutral_fraction(pH, 6.0, "acid") for pH in (3.0, 5.0, 6.0, 7.0, 9.0)])
    assert np.all(np.diff(values) < 0)


def test_base_neutral_fraction_increases_as_ph_rises():
    # A base loses its proton, and so becomes neutral, as pH rises
    values = np.array([neutral_fraction(pH, 8.0, "base") for pH in (5.0, 7.0, 8.0, 9.0, 11.0)])
    assert np.all(np.diff(values) > 0)


@pytest.mark.parametrize("ion_type", ["acid", "base"])
@pytest.mark.parametrize("pH", [2.0, 5.5, 7.4, 10.0])
def test_fraction_lies_between_zero_and_one(ion_type, pH):
    # A fraction of the total drug cannot leave the interval [0, 1]
    value = neutral_fraction(pH, 7.0, ion_type)
    assert np.isfinite(value)
    assert 0.0 <= value <= 1.0


@pytest.mark.parametrize("pH", [4.0, 7.4, 9.0])
def test_acid_and_base_fractions_are_complementary(pH):
    # 1/(1 + 10**d) + 1/(1 + 10**-d) = 1, where d = pH - pKa
    total = neutral_fraction(pH, 6.5, "acid") + neutral_fraction(pH, 6.5, "base")
    assert total == pytest.approx(1.0, rel=1e-12)

# NOT SETTLED: The accepted `ion_type` strings are not listed (these tests assume "acid", "base" and "neutral"); which exact values should the function accept?
