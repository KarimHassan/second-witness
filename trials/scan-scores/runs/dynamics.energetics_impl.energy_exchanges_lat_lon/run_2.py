import numpy as np
import pytest
import xarray as xr

from scores.dynamics.energetics_impl import energy_exchanges_lat_lon

A = 6.371e6  # mean Earth radius in metres
U, V = 10.0, 5.0
Z, D = 1000.0, 2000.0
LAT = np.arange(-89.0, 90.0, 2.0)
LON = np.arange(0.0, 360.0, 2.0)
LEV = np.linspace(500.0, 1000.0, 51)
TIME = np.array(["2000-01-01T00", "2000-01-01T06", "2000-01-01T12"], dtype="datetime64[ns]")
RTOL = 0.05  # allows for finite differences and quadrature


def make_data(kind="zonal", time_scale=(1.0, 1.0, 1.0), lat=LAT, surface_offset=0.0, level_profile=False):
    phi = xr.DataArray(np.deg2rad(lat), coords={"latitude": lat}, dims="latitude")
    lam = xr.DataArray(np.deg2rad(LON), coords={"longitude": LON}, dims="longitude")
    t = xr.DataArray(np.array(time_scale), coords={"time": TIME}, dims="time")
    p = xr.DataArray(LEV, coords={"level": LEV}, dims="level")
    one = xr.ones_like(t * p * phi * lam)

    if kind == "zonal":
        u = U * np.cos(phi) * np.cos(lam)
        v = 0.0 * u
        zs = Z * np.cos(phi) * np.sin(lam)
        thick = D * np.cos(phi) * np.sin(lam)
    else:
        u = 0.0 * phi * lam
        v = V * np.cos(phi) * xr.ones_like(lam)
        zs = Z * np.sin(phi) * xr.ones_like(lam)
        thick = D * np.sin(phi) * xr.ones_like(lam)

    zs = (zs + surface_offset).transpose("latitude", "longitude")
    if level_profile:
        thick = thick * p / 1000.0

    order = ("time", "level", "latitude", "longitude")
    return xr.Dataset(
        {
            "u": (one * u * t).transpose(*order),
            "v": (one * v * t).transpose(*order),
            "z": (one * (zs + thick)).transpose(*order),
            "zs": zs,
        }
    )


def components(result):
    """Returns [K->I, I->K, K->P, P->K], matched by name where possible, else in documented order."""
    if isinstance(result, (tuple, list)):
        parts = list(result)
    elif isinstance(result, xr.Dataset):
        names = list(result.data_vars)
        pairs = [("kin", "int"), ("int", "kin"), ("kin", "pot"), ("pot", "kin")]
        matched = []
        for first, second in pairs:
            hits = [
                n
                for n in names
                if first in str(n).lower()
                and second in str(n).lower()
                and str(n).lower().find(first) < str(n).lower().find(second)
            ]
            if len(hits) == 1:
                matched.append(hits[0])
        parts = [result[n] for n in (matched if len(matched) == 4 else names)]
    else:
        known = {"time", "level", "latitude", "longitude"}
        extra = [d for d in result.dims if d not in known]
        assert len(extra) == 1
        parts = [result.isel({extra[0]: i}) for i in range(result.sizes[extra[0]])]
    assert len(parts) == 4
    return parts


def assert_integral(actual, horizontal, pressure_integral):
    """The pressure coordinate may be integrated in hPa (as given) or converted to Pa."""
    actual = np.asarray(actual, dtype=float)
    expected_hpa = horizontal * pressure_integral
    factor = 100.0 if np.all(np.abs(actual) > 10 * abs(expected_hpa)) else 1.0
    np.testing.assert_allclose(actual, expected_hpa * factor, rtol=RTOL)


# Zonal case:
#   int zs-gradient . u dOmega = a*Z*U * int cos^2(phi) dphi * int cos^2(lam) dlam
#                              = a*Z*U*pi^2/2
#   int zs div(u) dOmega = -a*Z*U*pi^2/2
ZONAL_P = A * Z * U * np.pi**2 / 2
ZONAL_I = A * D * U * np.pi**2 / 2

# Meridional case (v = V cos(phi), zs = Z sin(phi)):
#   grad(zs).v = Z*V*cos^2(phi)/a
#   integral = a*Z*V * 2pi * int cos^3 = a*Z*V * 2pi * 4/3 = 8*pi*a*Z*V/3
#   div = -2V sin(phi)/a
#   integral of zs*div = -2*a*Z*V * 2pi * 2/3 = -8*pi*a*Z*V/3
MERID_P = 8 * np.pi * A * Z * V / 3
MERID_I = 8 * np.pi * A * D * V / 3


@pytest.mark.parametrize("index, expected", [(0, ZONAL_I), (1, -ZONAL_I), (2, ZONAL_P), (3, -ZONAL_P)])
def test_zonal_flow_matches_analytic_integral(index, expected):
    result = components(energy_exchanges_lat_lon(make_data("zonal")))[index]
    # pressure integral: 1000 - 500 = 500
    assert result.sizes["time"] == 3
    assert_integral(result.values, expected, 500.0)


@pytest.mark.parametrize("index, expected", [(0, MERID_I), (1, -MERID_I), (2, MERID_P), (3, -MERID_P)])
def test_meridional_flow_matches_analytic_integral(index, expected):
    result = components(energy_exchanges_lat_lon(make_data("meridional")))[index]
    # pressure integral: 1000 - 500 = 500
    assert_integral(result.values, expected, 500.0)


def test_descending_latitude_gives_same_physical_result():
    result = components(energy_exchanges_lat_lon(make_data("meridional", lat=LAT[::-1])))
    # K->P = +8*pi*a*Z*V/3 * 500, independent of storage order
    assert_integral(result[2].values, MERID_P, 500.0)
    # P->K is its negative
    assert_integral(result[3].values, -MERID_P, 500.0)


def test_level_dependent_thickness_is_integrated_over_pressure():
    result = components(energy_exchanges_lat_lon(make_data("zonal", level_profile=True)))
    # int_500^1000 p/1000 dp = (1000^2 - 500^2) / 2000 = 375
    assert_integral(result[0].values, ZONAL_I, 375.0)
    assert_integral(result[1].values, -ZONAL_I, 375.0)
    # surface terms have no level dependence: 500
    assert_integral(result[2].values, ZONAL_P, 500.0)


def test_each_time_is_computed_independently():
    result = components(energy_exchanges_lat_lon(make_data("zonal", time_scale=(1.0, -2.0, 3.0))))
    for part in result:
        series = part.values
        # every term is linear in velocity, so ratios are 1 : -2 : 3
        np.testing.assert_allclose(series / series[0], [1.0, -2.0, 3.0], rtol=1e-6)


def test_constant_surface_geopotential_offset_does_not_change_global_terms():
    base = components(energy_exchanges_lat_lon(make_data("zonal")))
    shifted = components(energy_exchanges_lat_lon(make_data("zonal", surface_offset=5000.0)))
    for a, b in zip(base, shifted):
        # int c*div(u) dOmega = 0 on the sphere, and grad(c) = 0
        np.testing.assert_allclose(b.values, a.values, rtol=0.02)


def test_preserve_horizontal_contributions_sum_to_total():
    data = make_data("zonal")
    total = components(energy_exchanges_lat_lon(data))
    kept = components(energy_exchanges_lat_lon(data, preserve_horizontal=True))
    for t, k in zip(total, kept):
        assert {"latitude", "longitude", "time"} <= set(k.dims)
        assert "level" not in k.dims
        # area-weighted elements summed over the sphere equal the domain integral
        np.testing.assert_allclose(k.sum(["latitude", "longitude"]).values, t.values, rtol=1e-6)


def test_preserve_vertical_contributions_sum_to_total():
    data = make_data("zonal", level_profile=True)
    total = components(energy_exchanges_lat_lon(data))
    kept = components(energy_exchanges_lat_lon(data, preserve_vertical=True))
    for t, k in zip(total, kept):
        assert "level" in k.dims
        assert "latitude" not in k.dims and "longitude" not in k.dims
        # pressure-weighted layers summed equal the vertical integral
        np.testing.assert_allclose(k.sum("level").values, t.values, rtol=1e-6)


def test_reduce_time_removes_time_dimension_and_is_linear():
    one = components(energy_exchanges_lat_lon(make_data("zonal"), reduce_time=True))
    two = components(energy_exchanges_lat_lon(make_data("zonal", time_scale=(2.0, 2.0, 2.0)), reduce_time=True))
    for a, b in zip(one, two):
        assert "time" not in a.dims
        # doubling velocity at every time doubles the time integral
        np.testing.assert_allclose(b.values, 2.0 * a.values, rtol=1e-6)


def test_custom_variable_and_dimension_names():
    data = make_data("zonal")
    renamed = data.rename(
        {
            "u": "uu",
            "v": "vv",
            "z": "gz",
            "zs": "orog",
            "latitude": "lat",
            "longitude": "lon",
            "level": "plev",
            "time": "when",
        }
    )
    expected = components(energy_exchanges_lat_lon(data))
    result = energy_exchanges_lat_lon(
        renamed,
        latitude_name="lat",
        longitude_name="lon",
        pressure_level_name="plev",
        time_name="when",
        zonal_velocity_name="uu",
        meridional_velocity_name="vv",
        geopotential_name="gz",
        surface_geopotential_name="orog",
    )
    if isinstance(result, xr.DataArray):
        extra = [d for d in result.dims if d != "when"]
        assert len(extra) == 1
        actual = [result.isel({extra[0]: i}) for i in range(4)]
    else:
        actual = components(result)
    for a, e in zip(actual, expected):
        # renaming cannot change the values
        np.testing.assert_allclose(a.values, e.values, rtol=1e-10)


# LOOKS WRONG: the integrals are written as int int (...) dOmega dp with no 1/g, I would expect dp/g, because Taylor (2011) uses mass dp/g and without it the result is not an energy exchange rate in watts.
# LOOKS WRONG: Returns says "2D array containing the time series", I would expect a description of four named components whose dimensions depend on the flags, because preserve_horizontal, preserve_vertical and reduce_time all change the shape.

# NOT SETTLED: the pressure unit used for dp is unstated, so should a level coordinate in hPa be converted to Pa or integrated as given?
# NOT SETTLED: reduce_time says "integrate over the temporal dimension", so is this a plain sum over time steps or an integral weighted by time intervals, and in which time unit?
