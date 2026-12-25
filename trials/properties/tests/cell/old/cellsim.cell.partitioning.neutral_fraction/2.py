import numpy as np
import pytest

from cellsim.cell.partitioning import neutral_fraction


@pytest.mark.parametrize("ion_type", ["acid", "base"])
@pytest.mark.parametrize("pKa", [2.0, 4.5, 7.4, 9.0, 12.0])
def test_half_ionised_when_ph_equals_pka(ion_type, pKa):
    # pH = pKa, so ionised/neutral = 10**0 = 1 and f = 1 / (1 + 1) = 0.5
    assert neutral_fraction(pKa, pKa, ion_type) == pytest.approx(0.5, rel=1e-12)


@pytest.mark.parametrize(
    "pH, pKa, expected",
    [
        (5.0, 4.0, 1 / 11),    # 1 / (1 + 10**(5 - 4)) = 1/11
        (3.0, 4.0, 10 / 11),   # 1 / (1 + 10**(3 - 4)) = 1/1.1 = 10/11
        (6.0, 4.0, 1 / 101),   # 1 / (1 + 10**(6 - 4)) = 1/101
        (2.0, 4.0, 100 / 101), # 1 / (1 + 10**(2 - 4)) = 1/1.01 = 100/101
        (7.4, 4.4, 1 / 1001),  # 1 / (1 + 10**(7.4 - 4.4)) = 1/1001
    ],
)
def test_acid_follows_henderson_hasselbalch(pH, pKa, expected):
    assert neutral_fraction(pH, pKa, "acid") == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "pH, pKa, expected",
    [
        (8.0, 9.0, 1 / 11),     # 1 / (1 + 10**(9 - 8)) = 1/11
        (10.0, 9.0, 10 / 11),   # 1 / (1 + 10**(9 - 10)) = 1/1.1 = 10/11
        (7.4, 9.4, 1 / 101),    # 1 / (1 + 10**(9.4 - 7.4)) = 1/101
        (11.0, 9.0, 100 / 101), # 1 / (1 + 10**(9 - 11)) = 1/1.01 = 100/101
        (5.0, 8.0, 1 / 1001),   # 1 / (1 + 10**(8 - 5)) = 1/1001
    ],
)
def test_base_follows_henderson_hasselbalch(pH, pKa, expected):
    assert neutral_fraction(pH, pKa, "base") == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("pH", [1.0, 4.5, 7.4, 10.0, 13.0])
@pytest.mark.parametrize("pKa", [2.0, 7.4, 12.0])
def test_neutral_drug_is_fully_neutral(pH, pKa):
    # a neutral drug does not ionise, so f = 1 at any pH and pKa
    assert neutral_fraction(pH, pKa, "neutral") == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("pH", [2.0, 5.5, 7.4, 9.0])
def test_acid_and_base_are_complementary(pH):
    # with x = 10**(pH - pKa): 1/(1 + x) + 1/(1 + 1/x) = 1
    total = neutral_fraction(pH, 6.0, "acid") + neutral_fraction(pH, 6.0, "base")
    assert total == pytest.approx(1.0, rel=1e-12)


def test_acid_decreases_and_base_increases_with_ph():
    pH_values = np.linspace(2.0, 12.0, 21)
    acid = np.array([neutral_fraction(float(p), 7.0, "acid") for p in pH_values])
    base = np.array([neutral_fraction(float(p), 7.0, "base") for p in pH_values])
    assert np.all(np.diff(acid) < 0)
    assert np.all(np.diff(base) > 0)
    assert np.all((acid >= 0) & (acid <= 1))
    assert np.all((base >= 0) & (base <= 1))


# NOT SETTLED: the accepted ion_type strings are not listed (these tests assume "acid", "base" and "neutral"), so which exact values should the function accept?
