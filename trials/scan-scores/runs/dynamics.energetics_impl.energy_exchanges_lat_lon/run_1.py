import numpy as np
import pytest
import xarray as xr

from scores.dynamics.energetics_impl import energy_exchanges_lat_lon

RADIUS = 6.371e6  # m, mean Earth radius
A = 1000.0  # geopotential amplitude, m2 s-2
V = 10.0  # wind amplitude, m s-1
RTOL = 0.03  # allows for finite differences and quadrature

LAT = np.arange(-89.0, 90.0, 2.0)
LON = np.arange(0.0, 360.0, 2.0)
LEVELS = np.linspace(200.0, 1000.0, 81)
TIMES = np.array(["2020-01-01", "2020-01-02", "2020-01-03"], dtype="datetime64[ns]")


def _dataset(flow="meridional", amp=A, amp_s=0.0, levels=LEVELS, time_factors=(1.0, 1.0, 1.0)):
    """z - zs and zs share one horizontal shape, with amplitudes amp and amp_s."""
    phi = xr.DataArray(np.deg2rad(LAT), dims="latitude", coords={"latitude": LAT})
    lam = xr.DataArray(np.deg2rad(LON), dims="longitude", coords={"longitude": LON})
    lev = xr.DataArray(np.ones(len(levels)), dims="level", coords={"level": levels})
    time = xr.DataArray(np.array(time_factors), dims="time", coords={"time": TIMES})
    one = xr.ones_like(phi) * xr.ones_like(lam)

    if flow == "meridional":
        shape = np.sin(phi) * one
        u = 0.0 * one
        v = V * np.cos(phi) * one
    else:
        shape = np.cos(phi) * np.sin(lam)
        u = V * np.cos(lam) * one
        v = 0.0 * one

    dims = ("time", "level", "latitude", "longitude")
    zs = (amp_s * shape).transpose("latitude", "longitude")
    z = ((amp + amp_s) * shape * lev * xr.ones_like(time)).transpose(*dims)
    u = (u * lev * time).transpose(*dims)
    v = (v * lev * time).transpose(*dims)
    return xr.Dataset({"u": u, "v": v, "z": z, "zs": zs})


def _terms(out):
    """Return the four exchange terms as a list, without assuming their names."""
    if isinstance(out, xr.Dataset):
        arrays = list(out.data_vars.values())
    elif isinstance(out, xr.DataArray):
        arrays = [out]
    else:
        arrays = list(out)
    if len(arrays) == 1:
        known = {"time", "level", "latitude", "longitude"}
        dims = [d for d in arrays[0].dims if d not in known and arrays[0].sizes[d] == 4]
        assert len(dims) == 1, "cannot find the four exchange terms"
        arrays = [arrays[0].isel({dims[0]: i}) for i in range(4)]
    assert len(arrays) == 4
    return arrays


def _series(out):
    """Array of shape (4 terms, 3 times)."""
    result = []
    for term in _terms(out):
        assert set(term.dims) == {"time"}
        result.append(term.values)
    return np.array(result, dtype=float)


def _assert_values(actual, expected, scale):
    """Compare the four terms at each time, independent of their order."""
    np.testing.assert_allclose(
        np.sort(actual, axis=0),
        np.sort(np.array(expected, dtype=float), axis=0),
        rtol=RTOL,
        atol=1e-3 * scale,
    )


@pytest.mark.parametrize("flow", ["meridional", "zonal"])
@pytest.mark.parametrize("surface_only", [False, True])
def test_single_pair_is_equal_and_opposite(flow, surface_only):
    # Divergence theorem on a closed sphere: int grad(f).u dO = -int f div(u) dO.
    # So the active pair is (+H, -H) and the pair with a zero field is (0, 0).
    ds = _dataset(flow, amp=0.0 if surface_only else A, amp_s=A if surface_only else 0.0)
    actual = _series(energy_exchanges_lat_lon(ds))
    scale = np.max(np.abs(actual))
    assert scale > 0
    big = actual.max(axis=0)  # +H
    zero = np.zeros(3)
    _assert_values(actual, [big, -big, zero, zero], scale)


@pytest.mark.parametrize("flow", ["meridional", "zonal"])
def test_absolute_magnitude(flow):
    # Meridional: z = A sin(phi), v = V cos(phi)
    #   grad(z).u = A V cos^2(phi) / a
    #   int dO = a^2 cos(phi) dphi dlambda
    #   H = a A V * 2 pi * int cos^3 = 8 pi a A V / 3
    # Zonal: z = A cos(phi) sin(lambda), u = V cos(lambda)
    #   grad(z).u = A V cos^2(lambda) / a
    #   H = a A V * pi * int cos(phi) dphi = 2 pi a A V
    # Vertical: integrand is constant, so int dp = 1000 - 200 = 800 level units.
    # The level unit may be kept (factor 1) or converted hPa -> Pa (factor 100).
    horizontal = {"meridional": 8 * np.pi / 3, "zonal": 2 * np.pi}[flow] * RADIUS * A * V
    expected = horizontal * 800.0
    actual = _series(energy_exchanges_lat_lon(_dataset(flow)))
    ratio = np.max(actual, axis=0) / expected
    factor = 100.0 if ratio[0] > 10 else 1.0
    np.testing.assert_allclose(ratio, factor, rtol=RTOL)


def test_both_pairs_scale_with_their_own_geopotential():
    # z - zs has amplitude A and zs has amplitude 3A, so the terms are +H, -H, +3H, -3H.
    actual = _series(energy_exchanges_lat_lon(_dataset(amp=A, amp_s=3 * A)))
    h = actual.max(axis=0) / 3.0
    _assert_values(actual, [h, -h, 3 * h, -3 * h], np.max(np.abs(actual)))


def test_time_series_follows_wind_amplitude():
    # Every term is linear in the wind: factors 1, 2, -1 carry through.
    ds = _dataset(amp_s=3 * A, time_factors=(1.0, 2.0, -1.0))
    actual = _series(energy_exchanges_lat_lon(ds))
    expected = actual[:, [0]] * np.array([1.0, 2.0, -1.0])
    assert np.all(np.abs(actual[:, 0]) > 0)
    np.testing.assert_allclose(actual, expected, rtol=1e-6)


def test_zero_wind_gives_zero_exchange():
    # u = 0 makes every integrand zero.
    ds = _dataset(amp_s=A, time_factors=(0.0, 0.0, 0.0))
    actual = _series(energy_exchanges_lat_lon(ds))
    np.testing.assert_allclose(actual, 0.0, atol=1e-8)


def test_integral_scales_with_pressure_depth():
    # Constant integrand: depth 800 (200..1000) is twice depth 400 (200..600).
    full = _series(energy_exchanges_lat_lon(_dataset(amp_s=3 * A)))
    half = _series(energy_exchanges_lat_lon(_dataset(amp_s=3 * A, levels=np.linspace(200.0, 600.0, 41))))
    np.testing.assert_allclose(full, 2.0 * half, rtol=RTOL)


@pytest.mark.parametrize(
    "option,kept",
    [
        ("preserve_horizontal", {"latitude", "longitude"}),
        ("preserve_vertical", {"level"}),
    ],
)
def test_preserved_components_sum_to_total(option, kept):
    # The preserved values are already weighted, so their plain sum is the integral.
    ds = _dataset(amp_s=3 * A, levels=np.linspace(200.0, 1000.0, 9))
    total = _series(energy_exchanges_lat_lon(ds))
    parts = _terms(energy_exchanges_lat_lon(ds, **{option: True}))
    summed = []
    for term in parts:
        assert kept <= set(term.dims)
        summed.append(term.sum(list(kept)).transpose("time").values)
    np.testing.assert_allclose(
        np.sort(np.array(summed), axis=0),
        np.sort(total, axis=0),
        rtol=1e-6,
        atol=1e-8 * np.max(np.abs(total)),
    )


def test_reduce_time_removes_time_and_keeps_term_ratios():
    # Fields are constant in time, so each term is multiplied by the same duration T.
    # Terms +H, -H, +3H, -3H become T times those values.
    ds = _dataset(amp_s=3 * A, levels=np.linspace(200.0, 1000.0, 9))
    series = _series(energy_exchanges_lat_lon(ds))
    reduced = _terms(energy_exchanges_lat_lon(ds, reduce_time=True))
    assert all("time" not in term.dims for term in reduced)
    values = np.sort([float(term) for term in reduced])
    base = np.sort(series[:, 0])
    duration = values[-1] / base[-1]
    assert duration > 0
    np.testing.assert_allclose(values, duration * base, rtol=1e-6)


def test_custom_names_give_same_result():
    ds = _dataset(amp_s=3 * A, levels=np.linspace(200.0, 1000.0, 9))
    renamed = ds.rename(
        {
            "u": "uu",
            "v": "vv",
            "z": "phi",
            "zs": "phis",
            "latitude": "lat",
            "longitude": "lon",
            "level": "plev",
            "time": "t",
        }
    )
    expected = _series(energy_exchanges_lat_lon(ds))
    out = energy_exchanges_lat_lon(
        renamed,
        latitude_name="lat",
        longitude_name="lon",
        pressure_level_name="plev",
        time_name="t",
        zonal_velocity_name="uu",
        meridional_velocity_name="vv",
        geopotential_name="phi",
        surface_geopotential_name="phis",
    )
    actual = np.array([term.values for term in _terms(out)])
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


# LOOKS WRONG: the integrals use dΩ dp with no 1/g, I would expect dΩ dp/g, because the mass element is dp dΩ/g and without it the results are not energy exchange rates in watts.
# LOOKS WRONG: preserve_vertical says "area weighting" in the vertical, I would expect pressure-thickness (dp) weighting, because levels have no area.
# LOOKS WRONG: the return is described as a "2D array" time series, I would expect a description of four named terms whose dimensions depend on the preserve and reduce_time options, because four exchanges are computed.

# NOT SETTLED: the unit of the level coordinate is not stated; is it hPa converted to Pa before integrating, or used as given?
# NOT SETTLED: reduce_time says "integrate" over time; should this be a plain sum or a time integral, and if an integral, in seconds or another unit?
