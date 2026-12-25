import numpy as np
import pytest

from cellsim.cell.partitioning import neutral_fraction


@pytest.mark.parametrize("ion_type", ["acid", "base"])
@pytest.mark.parametrize("pKa", [2.0, 4.5, 7.4, 9.0, 12.0])
def test_half_ionised_when_ph_equals_pka(ion_type, pKa):
    # pH = pKa: neutral fraction = 1 / (1 + 10**0) = 1/2 = 0.5
    assert neutral_fraction(pKa, pKa, ion_type) == pytest.approx(0.5, rel=1e-12)


@pytest.mark.parametrize(
    "pH, pKa, expected",
    [
        (7.4, 4.4, 1 / 1001),   # 1 / (1 + 10**(7.4 - 4.4)) = 1 / (1 + 1000)
        (7.4, 6.4, 1 / 11),     # 1 / (1 + 10**(7.4 - 6.4)) = 1 / (1 + 10)
        (7.4, 8.4, 10 / 11),    # 1 / (1 + 10**(7.4 - 8.4)) = 1 / (1 + 0.1)
        (5.4, 7.4, 100 / 101),  # 1 / (1 + 10**(5.4 - 7.4)) = 1 / (1 + 0.01)
        (2.0, 5.0, 1000 / 1001),  # 1 / (1 + 10**(2 - 5)) = 1 / (1 + 0.001)
    ],
)
def test_acid_follows_henderson_hasselbalch(pH, pKa, expected):
    assert neutral_fraction(pH, pKa, "acid") == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "pH, pKa, expected",
    [
        (7.4, 9.4, 1 / 101),    # 1 / (1 + 10**(9.4 - 7.4)) = 1 / (1 + 100)
        (7.4, 8.4, 1 / 11),     # 1 / (1 + 10**(8.4 - 7.4)) = 1 / (1 + 10)
        (7.4, 6.4, 10 / 11),    # 1 / (1 + 10**(6.4 - 7.4)) = 1 / (1 + 0.1)
        (9.0, 6.0, 1000 / 1001),  # 1 / (1 + 10**(6 - 9)) = 1 / (1 + 0.001)
        (4.0, 7.0, 1 / 1001),   # 1 / (1 + 10**(7 - 4)) = 1 / (1 + 1000)
    ],
)
def test_base_follows_henderson_hasselbalch(pH, pKa, expected):
    assert neutral_fraction(pH, pKa, "base") == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("pH", [1.0, 5.0, 7.4, 10.0, 13.0])
@pytest.mark.parametrize("pKa", [2.0, 7.4, 11.0])
def test_neutral_drug_is_fully_permeant(pH, pKa):
    # a neutral drug does not ionise: f_neutral = 1
    assert neutral_fraction(pH, pKa, "neutral") == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("ion_type", ["acid", "base"])
@pytest.mark.parametrize("pKa", [3.0, 7.4, 10.0])
def test_fraction_lies_between_zero_and_one(ion_type, pKa):
    values = [neutral_fraction(float(pH), pKa, ion_type) for pH in np.linspace(0, 14, 57)]
    assert all(0.0 <= v <= 1.0 for v in values)


def test_acid_neutral_fraction_decreases_as_ph_rises():
    values = [neutral_fraction(float(pH), 7.0, "acid") for pH in np.linspace(3, 11, 33)]
    assert np.all(np.diff(values) < 0)


def test_base_neutral_fraction_increases_as_ph_rises():
    values = [neutral_fraction(float(pH), 7.0, "base") for pH in np.linspace(3, 11, 33)]
    assert np.all(np.diff(values) > 0)


@pytest.mark.parametrize("offset", [-3.0, -1.0, 0.0, 0.5, 2.0])
def test_acid_and_base_are_mirror_images_about_pka(offset):
    # 1 / (1 + 10**offset) for both: acid at pKa + offset, base at pKa - offset
    pKa = 7.0
    acid = neutral_fraction(pKa + offset, pKa, "acid")
    base = neutral_fraction(pKa - offset, pKa, "base")
    assert acid == pytest.approx(base, rel=1e-9)

# NOT SETTLED: the accepted ion_type strings are not listed (these tests assume "acid", "base" and "neutral"); which exact values should the function accept?
