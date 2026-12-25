import numpy as np
import pytest

from cellsim.cell.partitioning import neutral_fraction


@pytest.mark.parametrize("ion_type", ["acid", "base"])
@pytest.mark.parametrize("pKa", [3.0, 7.4, 9.5])
def test_half_ionised_when_ph_equals_pka(ion_type, pKa):
    # pH = pKa: 1 / (1 + 10**0) = 1 / 2 = 0.5
    assert neutral_fraction(pKa, pKa, ion_type) == pytest.approx(0.5, rel=1e-12)


@pytest.mark.parametrize(
    "pH, pKa, expected",
    [
        (7.4, 4.4, 1 / 1001),     # 1 / (1 + 10**(7.4 - 4.4)) = 1 / (1 + 1000)
        (7.4, 6.4, 1 / 11),       # 1 / (1 + 10**(7.4 - 6.4)) = 1 / (1 + 10)
        (7.4, 9.4, 100 / 101),    # 1 / (1 + 10**(7.4 - 9.4)) = 1 / (1 + 0.01)
        (2.0, 5.0, 1000 / 1001),  # 1 / (1 + 10**(2.0 - 5.0)) = 1 / (1 + 0.001)
    ],
)
def test_acid_follows_henderson_hasselbalch(pH, pKa, expected):
    assert neutral_fraction(pH, pKa, "acid") == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "pH, pKa, expected",
    [
        (7.4, 9.4, 1 / 101),      # 1 / (1 + 10**(9.4 - 7.4)) = 1 / (1 + 100)
        (7.4, 8.4, 1 / 11),       # 1 / (1 + 10**(8.4 - 7.4)) = 1 / (1 + 10)
        (7.4, 4.4, 1000 / 1001),  # 1 / (1 + 10**(4.4 - 7.4)) = 1 / (1 + 0.001)
        (10.0, 7.0, 1000 / 1001), # 1 / (1 + 10**(7.0 - 10.0)) = 1 / (1 + 0.001)
    ],
)
def test_base_follows_henderson_hasselbalch(pH, pKa, expected):
    assert neutral_fraction(pH, pKa, "base") == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("pH", [1.0, 4.5, 7.4, 12.0])
@pytest.mark.parametrize("pKa", [3.0, 7.4, 10.0])
def test_neutral_drug_is_fully_permeant(pH, pKa):
    # A neutral drug has no ionised form, so the fraction is 1
    assert neutral_fraction(pH, pKa, "neutral") == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("pH", [2.0, 5.0, 7.4, 9.0, 12.0])
def test_acid_and_base_fractions_are_complementary(pH):
    # 1 / (1 + 10**x) + 1 / (1 + 10**(-x)) = 1, where x = pH - pKa
    total = neutral_fraction(pH, 7.0, "acid") + neutral_fraction(pH, 7.0, "base")
    assert total == pytest.approx(1.0, rel=1e-12)


def test_acid_fraction_decreases_as_ph_rises():
    # An acid loses its proton, and so becomes charged, as pH rises
    values = np.array([neutral_fraction(pH, 6.0, "acid") for pH in np.linspace(2, 10, 17)])
    assert np.all(np.diff(values) < 0)
    assert np.all((values > 0) & (values < 1))


def test_base_fraction_increases_as_ph_rises():
    # A base loses its charge-carrying proton as pH rises
    values = np.array([neutral_fraction(pH, 8.0, "base") for pH in np.linspace(4, 12, 17)])
    assert np.all(np.diff(values) > 0)
    assert np.all((values > 0) & (values < 1))


# NOT SETTLED: the accepted ion_type strings are not listed (these tests assume "acid", "base" and "neutral"), so which exact values should the function accept?
