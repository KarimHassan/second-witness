import numpy as np
import pytest

from src.quantlib.credit import expected_loss


@pytest.mark.parametrize(
    "ead, pd, lgd, expected",
    [
        # 1,000,000 * 0.02 = 20,000; 20,000 * 0.45 = 9,000
        (1_000_000.0, 0.02, 0.45, 9_000.0),
        # 500 * 0.5 = 250; 250 * 0.5 = 125
        (500.0, 0.5, 0.5, 125.0),
        # 250,000 * 0.1 = 25,000; 25,000 * 0.6 = 15,000
        (250_000.0, 0.1, 0.6, 15_000.0),
        # 80 * 0.25 = 20; 20 * 0.75 = 15
        (80.0, 0.25, 0.75, 15.0),
        # 1e12 * 0.0003 = 3e8; 3e8 * 0.4 = 1.2e8
        (1e12, 0.0003, 0.4, 1.2e8),
        # 0.01 * 0.5 = 0.005; 0.005 * 0.2 = 0.001
        (0.01, 0.5, 0.2, 0.001),
    ],
)
def test_expected_loss_is_product_of_inputs(ead, pd, lgd, expected):
    assert expected_loss(ead, pd, lgd) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "ead, pd, lgd, expected",
    [
        # 0 * 0.3 * 0.4 = 0
        (0.0, 0.3, 0.4, 0.0),
        # 1000 * 0 * 0.4 = 0
        (1000.0, 0.0, 0.4, 0.0),
        # 1000 * 0.3 * 0 = 0
        (1000.0, 0.3, 0.0, 0.0),
        # 1000 * 1 * 0.4 = 400
        (1000.0, 1.0, 0.4, 400.0),
        # 1000 * 0.3 * 1 = 300
        (1000.0, 0.3, 1.0, 300.0),
        # 1000 * 1 * 1 = 1000
        (1000.0, 1.0, 1.0, 1000.0),
    ],
)
def test_expected_loss_at_inclusive_bounds(ead, pd, lgd, expected):
    assert expected_loss(ead, pd, lgd) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_expected_loss_matches_formula_on_random_inputs():
    rng = np.random.default_rng(12345)
    for _ in range(200):
        ead = float(rng.uniform(0.0, 1e7))
        pd = float(rng.uniform(0.0, 1.0))
        lgd = float(rng.uniform(0.0, 1.0))
        # expected = EAD * PD * LGD, as documented
        expected = ead * pd * lgd
        assert expected_loss(ead, pd, lgd) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("ead", [-1e-9, -1.0, -1_000_000.0])
def test_negative_ead_raises(ead):
    with pytest.raises(ValueError):
        expected_loss(ead, 0.02, 0.45)


@pytest.mark.parametrize("pd", [-1.0, -1e-9, 1.0 + 1e-9, 2.0, 45.0])
def test_pd_out_of_range_raises(pd):
    with pytest.raises(ValueError):
        expected_loss(1000.0, pd, 0.45)


@pytest.mark.parametrize("lgd", [-1.0, -1e-9, 1.0 + 1e-9, 2.0, 45.0])
def test_lgd_out_of_range_raises(lgd):
    with pytest.raises(ValueError):
        expected_loss(1000.0, 0.02, lgd)
