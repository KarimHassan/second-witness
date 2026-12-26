import numpy as np
import pytest
from scipy.special import ndtr, ndtri

import gstools as gs
from gstools.transform.field import zinnharvey

# Standard normal quantiles with a hand-checkable transform
Q625 = 0.31863936396437514  # Phi(Q625) = 0.625
Q750 = 0.6744897501960817  # Phi(Q750) = 0.750
Q875 = 1.1503493803760079  # Phi(Q875) = 0.875

SPECIAL = np.array([-Q875, -Q750, -Q625, Q625, Q750, Q875])

# Zinn & Harvey: u = Phi^-1(2 * Phi(|z|) - 1) connects the low values
# (values near the median of z become the smallest), -u connects the high ones.
# |z| = Q625: 2 * 0.625 - 1 = 0.25, Phi^-1(0.25) = -Q750
# |z| = Q750: 2 * 0.750 - 1 = 0.50, Phi^-1(0.50) = 0
# |z| = Q875: 2 * 0.875 - 1 = 0.75, Phi^-1(0.75) = +Q750
EXPECTED_LOW = np.array([Q750, 0.0, -Q750, -Q750, 0.0, Q750])
EXPECTED_HIGH = -EXPECTED_LOW  # [-Q750, 0, Q750, Q750, 0, -Q750]


def standard_data():
    """
    Symmetric sample with mean 0 and mean square 1.

    The first six entries are SPECIAL; the rest are scaled normal quantiles.
    Model and sample moments therefore agree.
    """
    n = 200000
    filler = ndtri((np.arange(n) + 0.5) / n)
    # (sum(SPECIAL^2) + a^2 * sum(filler^2)) / (n + 6) = 1
    a = np.sqrt((n + 6 - np.sum(SPECIAL**2)) / np.sum(filler**2))
    return np.concatenate((SPECIAL, a * filler))


def make_field(mean=0.0, var=1.0, trend=None):
    z = standard_data()
    x = np.linspace(0.0, 1.0, z.size)
    model = gs.Gaussian(dim=1, var=var, len_scale=1.0)
    fld = gs.field.Field(model, mean=mean, trend=trend)
    data = mean + np.sqrt(var) * z
    if trend is not None:
        data = data + trend(x)
    fld(x, field=data.copy(), post_process=False)
    return fld, x, z, data


def reference(z, conn):
    u = ndtri(2.0 * ndtr(np.abs(z)) - 1.0)
    return u if conn == "low" else -u


@pytest.mark.parametrize(
    "conn, expected", [("low", EXPECTED_LOW), ("high", EXPECTED_HIGH)]
)
def test_known_quantiles_standard_field(conn, expected):
    fld, _, _, _ = make_field()
    result = zinnharvey(fld, conn=conn)
    np.testing.assert_allclose(result[:6], expected, atol=1e-4)


@pytest.mark.parametrize(
    "conn, expected", [("low", EXPECTED_LOW), ("high", EXPECTED_HIGH)]
)
def test_known_quantiles_shifted_scaled_field(conn, expected):
    # input = 3 + 2 * z, so output = 3 + 2 * u
    fld, _, _, _ = make_field(mean=3.0, var=4.0)
    result = zinnharvey(fld, conn=conn)
    np.testing.assert_allclose(result[:6], 3.0 + 2.0 * expected, atol=2e-4)


def test_default_connectivity_is_high():
    fld, _, _, _ = make_field()
    result = zinnharvey(fld)
    np.testing.assert_allclose(result[:6], EXPECTED_HIGH, atol=1e-4)


@pytest.mark.parametrize("conn", ["low", "high"])
def test_whole_field_matches_formula(conn):
    fld, _, z, _ = make_field(mean=-1.5, var=0.25)
    result = zinnharvey(fld, conn=conn)
    # output = -1.5 + sqrt(0.25) * u = -1.5 + 0.5 * u
    np.testing.assert_allclose(
        result, -1.5 + 0.5 * reference(z, conn), atol=1e-3
    )


@pytest.mark.parametrize("conn", ["low", "high"])
def test_output_is_still_normal(conn):
    fld, _, _, _ = make_field(mean=3.0, var=4.0)
    result = zinnharvey(fld, conn=conn)
    standardized = (result - 3.0) / 2.0  # (output - mean) / sqrt(4)
    assert np.mean(standardized) == pytest.approx(0.0, abs=1e-2)
    assert np.std(standardized) == pytest.approx(1.0, abs=1e-2)
    probs = np.array([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
    np.testing.assert_allclose(
        np.quantile(standardized, probs), ndtri(probs), atol=2e-2
    )


@pytest.mark.parametrize("conn, sign", [("low", 1.0), ("high", -1.0)])
def test_connected_values_come_from_median(conn, sign):
    fld, _, z, _ = make_field()
    result = zinnharvey(fld, conn=conn)
    order = np.argsort(np.abs(z))
    # sign * u increases strictly with |z|; equal |z| give equal values
    assert np.all(np.diff(sign * result[order]) >= -1e-8)
    assert sign * result[order[0]] < -3.0
    assert sign * result[order[-1]] > 3.0


def test_store_true_overwrites_field():
    fld, _, _, _ = make_field()
    result = zinnharvey(fld, store=True)
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(fld.field, result)
    np.testing.assert_allclose(fld.field[:6], EXPECTED_HIGH, atol=1e-4)


def test_store_false_keeps_field():
    fld, _, _, data = make_field()
    result = zinnharvey(fld, store=False)
    np.testing.assert_allclose(result[:6], EXPECTED_HIGH, atol=1e-4)
    np.testing.assert_allclose(fld.field, data)


def test_store_under_name():
    fld, _, _, data = make_field()
    result = zinnharvey(fld, store="connected")
    np.testing.assert_allclose(fld.field, data)
    np.testing.assert_allclose(getattr(fld, "connected"), result)
    np.testing.assert_allclose(result[:6], EXPECTED_HIGH, atol=1e-4)


def test_field_argument_selects_input():
    fld, _, _, data = make_field()
    # "other" is the negated reversal-free copy of the data with entries rolled,
    # so its first six values are [Q875, -Q875, -Q750, -Q625, Q625, Q750]
    other = data.copy()
    other[:6] = np.roll(data[:6], 1)
    fld.post_field(other.copy(), name="other", process=False)
    result = zinnharvey(fld, conn="low", field="other")
    np.testing.assert_allclose(result[:6], np.roll(EXPECTED_LOW, 1), atol=1e-4)
    np.testing.assert_allclose(getattr(fld, "other"), result)
    np.testing.assert_allclose(fld.field, data)


@pytest.mark.parametrize("conn", ["low", "high"])
def test_process_keeps_mean_and_restores_trend(conn):
    def trend(x):
        return 5.0 + 10.0 * x

    fld, x, z, _ = make_field(mean=3.0, var=4.0, trend=trend)
    result = zinnharvey(fld, conn=conn, process=True, keep_mean=True)
    # remove trend, transform 3 + 2 * z to 3 + 2 * u, add trend again
    expected = 5.0 + 10.0 * x + 3.0 + 2.0 * reference(z, conn)
    np.testing.assert_allclose(result, expected, atol=2e-3)


# NOT SETTLED: the docs do not say which mean and variance standardise the field (model mean and variance, with or without nugget, or sample moments); which should be used?
# NOT SETTLED: "keep the mean" with keep_mean=False could mean the output lacks the mean or only that the mean is removed during the transform and added back; which is intended?
