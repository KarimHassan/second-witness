import numpy as np
import pytest
import xarray as xr

from scores.dynamics.energetics_impl import energy_exchanges_lat_lon

DIMS = ("time", "level", "latitude", "longitude")
INPUT_DIMS = set(DIMS)
GLOBAL_LAT = np.arange(-89.0, 90.0, 2.0)
GLOBAL_LON = np.arange(0.0, 360.0, 2.0)
LEVELS = np.array([200.0, 500.0, 850.0])
TIMES = np.array(["2000-01-01T00", "2000-01-01T01", "2000-01-01T02"], dtype="datetime64[ns]")


def make_data(lat, lon, u2d, v2d, za2d, zs2d, levels=LEVELS, time_factors=(1.0, 1.0, 1.0)):
    """u and v are multiplied by time_factors; z = zs + za."""
    shape = (len(TIMES), len(levels), len(lat), len(lon))
    factors = np.array(time_factors)[:, None, None, None]
    u = factors * np.broadcast_to(u2d, shape)
    v = factors * np.broadcast_to(v2d, shape)
    z = np.broadcast_to(za2d + zs2d, shape).copy()
    return xr.Dataset(
        {
            "u": (DIMS, u),
            "v": (DIMS, v),
            "z": (DIMS, z),
            "zs": (("latitude", "longitude"), np.array(zs2d)),
        },
        coords={"time": TIMES, "level": levels, "latitude": lat, "longitude": lon},
    )


def zonal_global(za=3000.0, zs=1000.0, u0=10.0, **kwargs):
    lam, phi = np.meshgrid(np.deg2rad(GLOBAL_LON), np.deg2rad(GLOBAL_LAT))
    u = u0 * np.cos(phi) * np.cos(lam)
    shape_f = np.cos(phi) * np.sin(lam)
    return make_data(GLOBAL_LAT, GLOBAL_LON, u, np.zeros_like(u), za * shape_f, zs * shape_f, **kwargs)


def meridional_global(za=3000.0, zs=1000.0, v0=10.0):
    _, phi = np.meshgrid(np.deg2rad(GLOBAL_LON), np.deg2rad(GLOBAL_LAT))
    v = v0 * np.cos(phi)
    return make_data(GLOBAL_LAT, GLOBAL_LON, np.zeros_like(v), v, za * np.sin(phi), zs * np.sin(phi))


def components(out):
    """Return the four exchanges without assuming their names or order."""
    if isinstance(out, xr.Dataset):
        parts = [out[name] for name in out.data_vars]
    else:
        extra = [d for d in out.dims if d not in INPUT_DIMS]
        assert len(extra) == 1, f"expected one component dimension, got {out.dims}"
        parts = [out.isel({extra[0]: i}) for i in range(out.sizes[extra[0]])]
    assert len(parts) == 4
    return parts


def totals(out):
    """4 x n_time array of default (fully space-integrated) results."""
    parts = components(out)
    for part in parts:
        assert set(part.dims) == {"time"}
    return np.array([part.values for part in parts], dtype=float)


def test_returns_four_finite_time_series():
    result = totals(energy_exchanges_lat_lon(zonal_global()))
    assert result.shape == (4, 3)
    assert np.all(np.isfinite(result))


def test_global_zonal_flow_component_ratios():
    # f = Z cos(phi) sin(lam), u = U cos(phi) cos(lam)
    # int grad(f).u dOmega = +a Z U pi^2 / 2
    # int f div(u) dOmega  = -a Z U pi^2 / 2
    # Za = 3000, Zs = 1000 => (K->I, I->K, K->P, P->K) proportional to (3, -3, 1, -1)
    result = totals(energy_exchanges_lat_lon(zonal_global()))
    for column in result.T:
        scaled = np.sort(column) / np.max(np.abs(column))
        np.testing.assert_allclose(scaled, [-1.0, -1 / 3, 1 / 3, 1.0], rtol=0.02)


def test_global_meridional_flow_component_ratios():
    # f = Z sin(phi), v = V cos(phi)
    # int grad(f).u dOmega = a Z V 2pi int cos^3 = +8 pi a Z V / 3
    # int f div(u) dOmega  = -2 a Z V 2pi int sin^2 cos = -8 pi a Z V / 3
    result = totals(energy_exchanges_lat_lon(meridional_global()))
    for column in result.T:
        scaled = np.sort(column) / np.max(np.abs(column))
        np.testing.assert_allclose(scaled, [-1.0, -1 / 3, 1 / 3, 1.0], rtol=0.02)


def test_meridional_to_zonal_magnitude_ratio():
    # zonal: a Z U pi^2 / 2 ; meridional: 8 pi a Z V / 3 ; U = V
    # ratio = 16 / (3 pi) = 1.6977
    zonal = totals(energy_exchanges_lat_lon(zonal_global()))
    merid = totals(energy_exchanges_lat_lon(meridional_global()))
    ratio = np.max(np.abs(merid), axis=0) / np.max(np.abs(zonal), axis=0)
    np.testing.assert_allclose(ratio, 16 / (3 * np.pi), rtol=0.02)


def test_regional_nondivergent_flow_signs_and_values():
    # u = U cos(phi), v = 0 => div(u) = 0, so I->K = P->K = 0
    # f = F * lam => grad(f).u = F U / a > 0, so K->I and K->P are positive
    # F is 3000 for z - zs and 1000 for zs => ratio 3
    lat = np.arange(-30.0, 31.0, 2.0)
    lon = np.arange(10.0, 51.0, 2.0)
    lam, phi = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
    u = 10.0 * np.cos(phi)
    data = make_data(lat, lon, u, np.zeros_like(u), 3000.0 * lam, 1000.0 * lam)
    result = totals(energy_exchanges_lat_lon(data))
    for column in result.T:
        scaled = np.sort(column) / np.max(np.abs(column))
        np.testing.assert_allclose(scaled, [0.0, 0.0, 1 / 3, 1.0], rtol=1e-3, atol=1e-6)


def test_zero_surface_geopotential_gives_no_potential_exchange():
    # zs = 0 => K->P = P->K = 0 ; K->I = X, I->K = -X
    result = totals(energy_exchanges_lat_lon(zonal_global(zs=0.0)))
    for column in result.T:
        scaled = np.sort(column) / np.max(np.abs(column))
        np.testing.assert_allclose(scaled, [-1.0, 0.0, 0.0, 1.0], rtol=0.02, atol=1e-6)


def test_linear_in_velocity_at_each_time():
    # all four integrands are linear in u, so factors (1, 2, -3) carry through
    data = zonal_global(time_factors=(1.0, 2.0, -3.0))
    result = totals(energy_exchanges_lat_lon(data))
    np.testing.assert_allclose(result[:, 1], 2.0 * result[:, 0], rtol=1e-6)
    np.testing.assert_allclose(result[:, 2], -3.0 * result[:, 0], rtol=1e-6)


def test_pressure_integral_scales_with_pressure_interval():
    # fields independent of p, so doubling every p doubles int dp
    base = totals(energy_exchanges_lat_lon(zonal_global()))
    doubled = totals(energy_exchanges_lat_lon(zonal_global(levels=2 * LEVELS)))
    np.testing.assert_allclose(doubled, 2.0 * base, rtol=1e-6)


@pytest.mark.parametrize(
    "kwargs, kept",
    [
        ({"preserve_horizontal": True}, {"latitude", "longitude"}),
        ({"preserve_vertical": True}, {"level"}),
        ({"preserve_horizontal": True, "preserve_vertical": True}, {"latitude", "longitude", "level"}),
    ],
)
def test_preserved_dimensions_sum_to_domain_integral(kwargs, kept):
    # preserved values are weighted contributions, so their sum is the integral
    data = zonal_global()
    full = totals(energy_exchanges_lat_lon(data))
    parts = components(energy_exchanges_lat_lon(data, **kwargs))
    for part, expected in zip(parts, full):
        assert set(part.dims) == kept | {"time"}
        summed = part.sum(list(kept)).values
        np.testing.assert_allclose(summed, expected, rtol=1e-6)


def test_reduce_time_removes_time_and_keeps_component_ratios():
    # steady fields: the time integral is k * (value at one time), same k for all four
    data = zonal_global()
    series = totals(energy_exchanges_lat_lon(data))[:, 0]
    parts = components(energy_exchanges_lat_lon(data, reduce_time=True))
    for part in parts:
        assert "time" not in part.dims
    reduced = np.array([float(part.values) for part in parts])
    k = reduced / series
    assert np.all(k > 0)
    np.testing.assert_allclose(k, k[0], rtol=1e-6)


def test_custom_names_give_same_result():
    data = zonal_global()
    renamed = data.rename(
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
    if isinstance(out, xr.DataArray):
        out = out.rename({"t": "time"})
    else:
        out = out.rename({"t": "time"})
    np.testing.assert_allclose(totals(out), totals(energy_exchanges_lat_lon(data)), rtol=1e-10)


# LOOKS WRONG: the integrals are taken as dOmega dp with no 1/g, but I would expect (1/g) dOmega dp, because dp dOmega/g is the mass element needed for an energy exchange rate in watts.
# LOOKS WRONG: z - zs is assigned to kinetic-internal exchange and zs to kinetic-potential exchange, but I would expect the Taylor (2011) internal energy exchange to involve the pressure-work term (RT omega/p), because u.grad(z) on pressure levels does not by itself separate internal from potential energy.
# LOOKS WRONG: preserve_vertical is said to "apply area weighting" in the vertical, but I would expect pressure-thickness (dp) weighting, because pressure levels have no area.

# NOT SETTLED: the units of the level coordinate and the normalisation of the result: should hPa be converted to Pa, and which vertical quadrature and area units set the absolute magnitude?
# NOT SETTLED: the meaning of reduce_time: is it a plain sum over time steps or an integral in time, and if an integral, in seconds or some other unit?
