import numpy as np
import pytest
import xarray as xr

from scores.dynamics.energetics_impl import energy_components_lat_lon

LEVELS = np.array([1.0, 250.0, 500.0, 850.0, 1000.0])  # hPa
LATS = np.arange(-90.0, 91.0, 30.0)
LONS = np.arange(0.0, 360.0, 45.0)
TIMES = np.array([0, 1])


def _data(u=30.0, v=40.0, w=10.0, t=250.0, q=0.01, sp=100000.0, zs=5000.0):
    dims4 = ("time", "level", "latitude", "longitude")
    shape4 = (len(TIMES), len(LEVELS), len(LATS), len(LONS))
    dims3 = ("time", "latitude", "longitude")
    shape3 = (len(TIMES), len(LATS), len(LONS))
    variables = {name: (dims4, np.full(shape4, value)) for name, value in dict(u=u, v=v, w=w, t=t, q=q).items()}
    variables["sp"] = (dims3, np.full(shape3, sp))
    variables["zs"] = (("latitude", "longitude"), np.full(shape3[1:], zs))
    return xr.Dataset(variables, coords={"time": TIMES, "level": LEVELS, "latitude": LATS, "longitude": LONS})


def _components(out):
    """Split the output into its energy components without assuming their labels."""
    if isinstance(out, xr.Dataset):
        return dict(out.data_vars)
    spatial_or_time = ("time", "level", "latitude", "longitude")
    extra = [d for d in out.dims if d not in spatial_or_time]
    assert len(extra) == 1, f"expected one component dimension, got {extra}"
    return {i: out.isel({extra[0]: i}) for i in range(out.sizes[extra[0]])}


def _changed(base, other):
    return {k for k in base if not np.allclose(base[k].values, other[k].values, rtol=1e-9, atol=0.0)}


def _only(keys):
    assert len(keys) == 1, f"expected exactly one component, got {keys}"
    return next(iter(keys))


def _keys(**kwargs):
    base = _components(energy_components_lat_lon(_data(), **kwargs))

    def changed(**change):
        return _changed(base, _components(energy_components_lat_lon(_data(**change), **kwargs)))

    internal = _only(changed(t=300.0))
    return {
        "internal": internal,
        "latent": _only(changed(q=0.02) - {internal}),
        "potential": _only(changed(zs=10000.0)),
        "kinetic_h": _only(changed(u=60.0)),
        "kinetic_v": _only(changed(w=20.0)),
    }


def _series(data, name):
    keys = _keys()
    return _components(energy_components_lat_lon(data))[keys[name]].values


def test_five_distinct_components():
    assert len(set(_keys().values())) == 5


def test_default_output_is_time_series():
    for component in _components(energy_components_lat_lon(_data())).values():
        assert component.dims == ("time",)
        assert component.sizes["time"] == 2


def test_vertical_to_horizontal_kinetic_ratio():
    # (0.5 * 10^2) / (0.5 * (30^2 + 40^2)) = 50 / 1250 = 0.04
    ratio = _series(_data(), "kinetic_v") / _series(_data(), "kinetic_h")
    np.testing.assert_allclose(ratio, 0.04, rtol=1e-6)


def test_latent_to_horizontal_kinetic_ratio():
    # Lv*q / 1250 = 2.501e6 * 0.01 / 1250 = 20.008
    ratio = _series(_data(), "latent") / _series(_data(), "kinetic_h")
    np.testing.assert_allclose(ratio, 20.008, rtol=0.01)


def test_internal_to_horizontal_kinetic_ratio():
    # (1004.6*0.99 + 1846*0.01) * 250 / 1250 = 1013.014 * 0.2 = 202.60
    ratio = _series(_data(), "internal") / _series(_data(), "kinetic_h")
    np.testing.assert_allclose(ratio, 202.60, rtol=0.01)


def test_internal_uses_moist_heat_capacity():
    # q=0.2: (1004.6*0.8 + 1846*0.2) / 1004.6 = 1172.88 / 1004.6 = 1.1675
    ratio = _series(_data(q=0.2), "internal") / _series(_data(q=0.0), "internal")
    np.testing.assert_allclose(ratio, 1.1675, rtol=0.005)


def test_dry_air_has_no_latent_energy():
    # Lv * 0 = 0
    np.testing.assert_allclose(_series(_data(q=0.0), "latent"), 0.0, atol=1e-6)


def test_internal_linear_in_temperature():
    # 300 / 250 = 1.2
    ratio = _series(_data(t=300.0), "internal") / _series(_data(), "internal")
    np.testing.assert_allclose(ratio, 1.2, rtol=1e-6)


def test_horizontal_kinetic_uses_both_wind_components():
    # (30^2 + 0^2) / (0^2 + 40^2) = 900 / 1600 = 0.5625
    ratio = _series(_data(v=0.0), "kinetic_h") / _series(_data(u=0.0), "kinetic_h")
    np.testing.assert_allclose(ratio, 0.5625, rtol=1e-6)


def test_potential_linear_in_surface_geopotential():
    # column potential energy is ps * Phi_s / g, so 10000 / 5000 = 2
    ratio = _series(_data(zs=10000.0), "potential") / _series(_data(), "potential")
    np.testing.assert_allclose(ratio, 2.0, rtol=1e-6)


def test_potential_proportional_to_surface_pressure():
    # ps * Phi_s / g, so 200000 / 100000 = 2 (within 1% if the 1 hPa top is subtracted)
    ratio = _series(_data(sp=200000.0), "potential") / _series(_data(), "potential")
    np.testing.assert_allclose(ratio, 2.0, rtol=0.01)


def test_each_time_is_computed_separately():
    data = _data(v=0.0)
    data["u"][1] = 60.0
    values = _series(data, "kinetic_h")
    # 60^2 / 30^2 = 4
    np.testing.assert_allclose(values[1] / values[0], 4.0, rtol=1e-6)


def test_area_weighting_follows_cosine_of_latitude():
    keys = _keys(preserve_horizontal=True)
    out = _components(energy_components_lat_lon(_data(), preserve_horizontal=True))
    kinetic = out[keys["kinetic_h"]].isel(time=0)
    by_lat = kinetic.sum([d for d in kinetic.dims if d != "latitude"])
    # cos(60 deg) / cos(0 deg) = 0.5
    ratio = float(by_lat.sel(latitude=60.0)) / float(by_lat.sel(latitude=0.0))
    assert ratio == pytest.approx(0.5, rel=1e-3)


def test_preserve_horizontal_sums_to_total():
    total = _components(energy_components_lat_lon(_data()))
    kept = _components(energy_components_lat_lon(_data(), preserve_horizontal=True))
    keys = _keys()
    for name in ("internal", "latent", "kinetic_h", "kinetic_v"):
        part = kept[keys[name]]
        assert {"latitude", "longitude"} <= set(part.dims)
        summed = part.sum(["latitude", "longitude"])
        np.testing.assert_allclose(summed.values, total[keys[name]].values, rtol=1e-6)


def test_preserve_vertical_sums_to_total():
    total = _components(energy_components_lat_lon(_data()))
    kept = _components(energy_components_lat_lon(_data(), preserve_vertical=True))
    keys = _keys()
    for name in ("internal", "latent", "kinetic_h", "kinetic_v"):
        part = kept[keys[name]]
        assert "level" in part.dims
        np.testing.assert_allclose(part.sum("level").values, total[keys[name]].values, rtol=1e-6)


def test_custom_variable_and_coordinate_names():
    names = {
        "longitude": "lon",
        "latitude": "lat",
        "level": "plev",
        "time": "when",
        "u": "uu",
        "v": "vv",
        "w": "ww",
        "t": "temp",
        "q": "hum",
        "sp": "psurf",
        "zs": "phis",
    }
    renamed = energy_components_lat_lon(
        _data().rename(names),
        longitude_name="lon",
        latitude_name="lat",
        pressure_level_name="plev",
        time_name="when",
        zonal_velocity_name="uu",
        meridional_velocity_name="vv",
        vertical_velocity_name="ww",
        temperature_name="temp",
        vapour_mass_fraction_name="hum",
        surface_pressure_name="psurf",
        surface_geopotential_name="phis",
    )
    original = energy_components_lat_lon(_data())
    if isinstance(original, xr.Dataset):
        original, renamed = original.to_array(), renamed.to_array()
    np.testing.assert_allclose(np.sort(renamed.values, axis=None), np.sort(original.values, axis=None), rtol=1e-9)


# LOOKS WRONG: Potential is stated as (1/g)∫z_s Φ_s dΩ, I would expect (1/g)∫p_s Φ_s dΩ, because Trenberth's column integral of surface geopotential over pressure gives p_s Φ_s and the stated form is not an energy.
# LOOKS WRONG: Returns is stated as a 2D array of time series, I would expect extra level or latitude and longitude dimensions to be documented, because preserve_vertical and preserve_horizontal keep them.
# LOOKS WRONG: preserve_vertical is said to apply "area weighting" in the vertical, I would expect pressure-thickness (dp/g) weighting, because pressure levels have no area.
# NOT SETTLED: The units of the pressure coordinate and surface pressure are unstated, so are levels in hPa or Pa, and is any conversion applied before integrating?
# NOT SETTLED: No equation includes liquid or ice mass fractions, so how should they change the heat capacity, dry-air fraction and latent energy when supplied?
