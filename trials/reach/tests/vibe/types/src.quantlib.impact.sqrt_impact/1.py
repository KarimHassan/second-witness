import numpy as np
import pytest

from src.quantlib.impact import DEFAULT_SQRT_IMPACT_ETA, sqrt_impact


def valid_args(**overrides):
    args = dict(
        price=100.0,
        direction=1,
        volume_traded=10_000.0,
        adv=1_000_000.0,
        volatility=0.02,
        eta=0.5,
    )
    args.update(overrides)
    return args


@pytest.mark.parametrize(
    "price, direction, volume, adv, vol, eta, expected",
    [
        # 100 * (1 + 0.5*0.02*sqrt(0.01)) = 100 * 1.001 = 100.1
        (100.0, 1, 10_000.0, 1_000_000.0, 0.02, 0.5, 100.1),
        # 100 * (1 - 0.5*0.02*sqrt(0.01)) = 100 * 0.999 = 99.9
        (100.0, -1, 10_000.0, 1_000_000.0, 0.02, 0.5, 99.9),
        # 50 * (1 + 1.0*0.03*sqrt(1)) = 50 * 1.03 = 51.5
        (50.0, 1, 500.0, 500.0, 0.03, 1.0, 51.5),
        # 200 * (1 + 0.7*0.01*sqrt(4)) = 200 * 1.014 = 202.8
        (200.0, 1, 4_000.0, 1_000.0, 0.01, 0.7, 202.8),
        # 80 * (1 - 2.0*0.05*sqrt(0.25)) = 80 * 0.95 = 76.0
        (80.0, -1, 250.0, 1_000.0, 0.05, 2.0, 76.0),
    ],
)
def test_fill_price_matches_square_root_formula(price, direction, volume, adv, vol, eta, expected):
    result = sqrt_impact(price, direction, volume, adv, vol, eta)
    assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("direction", [1, -1])
def test_zero_volume_has_no_impact(direction):
    # 100 * (1 +/- 0.5*0.02*sqrt(0)) = 100
    assert sqrt_impact(**valid_args(direction=direction, volume_traded=0.0)) == pytest.approx(100.0)


@pytest.mark.parametrize("name", ["volatility", "eta"])
def test_zero_volatility_or_eta_has_no_impact(name):
    # impact = 0, so fill = 100
    assert sqrt_impact(**valid_args(**{name: 0.0})) == pytest.approx(100.0)


def test_quadrupling_volume_doubles_impact():
    small = sqrt_impact(**valid_args(volume_traded=10_000.0)) - 100.0  # 100*0.001 = 0.1
    large = sqrt_impact(**valid_args(volume_traded=40_000.0)) - 100.0  # 100*0.002 = 0.2
    assert small == pytest.approx(0.1)
    assert large == pytest.approx(2 * small)


def test_marginal_impact_falls_with_order_size():
    fills = [sqrt_impact(**valid_args(volume_traded=v)) for v in (10_000.0, 20_000.0, 30_000.0)]
    assert fills[1] > fills[0]
    assert fills[2] - fills[1] < fills[1] - fills[0]


def test_only_volume_to_adv_ratio_matters():
    # both ratios are 0.01, so both fills are 100.1
    scaled = sqrt_impact(**valid_args(volume_traded=10.0, adv=1_000.0))
    assert scaled == pytest.approx(100.1)
    assert scaled == pytest.approx(sqrt_impact(**valid_args()))


def test_default_eta_is_module_constant():
    args = valid_args()
    del args["eta"]
    assert sqrt_impact(**args) == pytest.approx(sqrt_impact(**args, eta=DEFAULT_SQRT_IMPACT_ETA))


def test_numpy_real_scalars_are_accepted():
    result = sqrt_impact(
        np.float64(100.0),
        np.int64(1),
        np.int64(10_000),
        np.int64(1_000_000),
        np.float64(0.02),
        np.float64(0.5),
    )
    # 100 * (1 + 0.5*0.02*0.1) = 100.1
    assert result == pytest.approx(100.1)


@pytest.mark.parametrize("name", ["price", "direction", "volume_traded", "adv", "volatility", "eta"])
@pytest.mark.parametrize("bad", [np.array([1.0, 1.0]), [1.0], "1", None, 1 + 1j])
def test_non_real_scalar_raises_type_error(name, bad):
    with pytest.raises(TypeError):
        sqrt_impact(**valid_args(**{name: bad}))


@pytest.mark.parametrize(
    "name, bad",
    [
        ("price", 0.0),
        ("price", -100.0),
        ("direction", 0),
        ("direction", 2),
        ("direction", -2),
        ("volume_traded", -1.0),
        ("adv", 0.0),
        ("adv", -1_000.0),
        ("volatility", -0.01),
        ("eta", -0.5),
    ],
)
def test_out_of_range_argument_raises_value_error(name, bad):
    with pytest.raises(ValueError):
        sqrt_impact(**valid_args(**{name: bad}))


# LOOKS WRONG: the square-root term is called "familiar from the Almgren-Chriss literature", but I would expect it to be attributed to the empirical square-root law, because the Almgren-Chriss optimal execution model assumes linear permanent and temporary impact.
