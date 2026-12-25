import numpy as np
import pytest

from src.quantlib.credit import expected_loss


def test_typical_exposure():
    result = expected_loss(1_000_000.0, 0.02, 0.45)
    # 1,000,000 * 0.02 = 20,000; 20,000 * 0.45 = 9,000
    assert result == pytest.approx(9000.0, rel=1e-12)


def test_keyword_arguments():
    result = expected_loss(ead=250_000.0, pd=0.1, lgd=0.6)
    # 250,000 * 0.1 = 25,000; 25,000 * 0.6 = 15,000
    assert result == pytest.approx(15000.0, rel=1e-12)


def test_fractional_exposure():
    result = expected_loss(1234.56, 0.25, 0.5)
    # 1234.56 * 0.25 = 308.64; 308.64 * 0.5 = 154.32
    assert result == pytest.approx(154.32, rel=1e-12)


def test_large_exposure():
    result = expected_loss(5e12, 0.003, 0.4)
    # 5e12 * 0.003 = 1.5e10; 1.5e10 * 0.4 = 6e9
    assert result == pytest.approx(6e9, rel=1e-12)


def test_small_probability():
    result = expected_loss(1e6, 1e-8, 0.5)
    # 1e6 * 1e-8 = 0.01; 0.01 * 0.5 = 0.005
    assert result == pytest.approx(0.005, rel=1e-12)


def test_zero_exposure():
    # 0 * 0.5 * 0.5 = 0
    assert expected_loss(0.0, 0.5, 0.5) == 0.0


def test_zero_pd():
    # 1000 * 0 * 0.5 = 0
    assert expected_loss(1000.0, 0.0, 0.5) == 0.0


def test_zero_lgd():
    # 1000 * 0.5 * 0 = 0
    assert expected_loss(1000.0, 0.5, 0.0) == 0.0


def test_pd_and_lgd_at_upper_bound():
    # 1000 * 1 * 1 = 1000
    assert expected_loss(1000.0, 1.0, 1.0) == pytest.approx(1000.0, rel=1e-12)


def test_certain_default_partial_loss():
    # 800 * 1 * 0.25 = 200
    assert expected_loss(800.0, 1.0, 0.25) == pytest.approx(200.0, rel=1e-12)


def test_total_loss_given_default():
    # 800 * 0.25 * 1 = 200
    assert expected_loss(800.0, 0.25, 1.0) == pytest.approx(200.0, rel=1e-12)


def test_integer_inputs():
    # 500 * 1 * 1 = 500
    assert expected_loss(500, 1, 1) == pytest.approx(500.0, rel=1e-12)


def test_matches_formula_on_random_inputs():
    rng = np.random.default_rng(12345)
    for _ in range(100):
        ead = float(rng.uniform(0.0, 1e7))
        prob = float(rng.uniform(0.0, 1.0))
        lgd = float(rng.uniform(0.0, 1.0))
        # expected = EAD * PD * LGD
        expected = ead * prob * lgd
        assert expected_loss(ead, prob, lgd) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("ead", [-1e-9, -1.0, -1e6])
def test_negative_ead_raises(ead):
    with pytest.raises(ValueError):
        expected_loss(ead, 0.5, 0.5)


@pytest.mark.parametrize("prob", [-1.0, -1e-9, 1.000001, 2.0, 45.0])
def test_pd_out_of_range_raises(prob):
    with pytest.raises(ValueError):
        expected_loss(1000.0, prob, 0.5)


@pytest.mark.parametrize("lgd", [-1.0, -1e-9, 1.000001, 2.0, 45.0])
def test_lgd_out_of_range_raises(lgd):
    with pytest.raises(ValueError):
        expected_loss(1000.0, 0.5, lgd)
