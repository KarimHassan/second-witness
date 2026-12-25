import numpy as np
import pytest
import xarray as xr

from scores.dynamics.energetics_impl import energy_components_lat_lon

# Reference values (textbook; the tolerances allow for small differences between constant sets)
CPD = 1004.64  # J/kg/K
CPV = 1850.0  # J/kg/K
LV = 2.501e6  # J/kg
G = 9.80665  # m/s^2
RADIUS = 6.371e6  # m

LAT = np.arange(-87.5, 90.0, 5.0)
LON = np.arange(0.0, 360.0, 5.0)
LEVEL = np.array([200.0, 500.0, 850.0, 1000.0])
TIME = np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]")


def make_data(t=250.0, q=0.01, u=30.0, v=40.0, w=2.0, sp=1.0e5, zs=5000.0, level=LEVEL):
    dims4 = ("time", "level", "latitude", "longitude")
    coords = {"time": TIME, "level": level, "latitude": LAT, "longitude": LON}
    shape4 = (len(TIME), len(level), len(LAT), len(LON))
    data_vars = {
        name: (dims4, np.full(shape4, value, dtype=float))
        for name, value in {"t": t, "q": q, "u": u, "v": v, "w": w}.items()
    }
    data_vars["sp"] = (
        ("time", "latitude", "longitude"),
        np.full((len(TIME), len(LAT), len(LON)), sp, dtype=float),
    )
    data_vars["zs"] = (("latitude", "longitude"), np.full((len(LAT), len(LON)), zs, dtype=float))
    return xr.Dataset(data_vars, coords=coords)


def as_table(result):
    """Return the result as a DataArray whose first dimension indexes the energy component."""
    if isinstance(result, xr.Dataset):
        result = result.to_array("component")
    known = ("time", "level", "latitude", "longitude")
    component_dims = [d for d in result.dims if d not in known]
    assert len(component_dims) == 1
    result = result.rename({component_dims[0]: "component"}) if component_dims[0] != "component" else result
    return result.transpose("component", ...)


def compute(data, **kwargs):
    return as_table(energy_components_lat_lon(data, **kwargs))


def component_indices():
    """Identify each component by which input it responds to, without assuming labels or order."""
    base_data = make_data()
    base = compute(base_data).transpose("component", "time").values

    def changed(name):
        data = base_data.copy(deep=True)
        data[name] = data[name] * 1.1
        new = compute(data).transpose("component", "time").values
        return [i for i in range(base.shape[0]) if not np.allclose(new[i], base[i], rtol=1e-10, atol=0.0)]

    found = {}
    for key, name in {"internal": "t", "potential": "zs", "kinetic_h": "u", "kinetic_v": "w"}.items():
        indices = changed(name)
        assert len(indices) == 1, f"{name} should affect exactly one component"
        found[key] = indices[0]
    rest = [i for i in range(base.shape[0]) if i not in found.values()]
    assert len(rest) == 1
    found["latent"] = rest[0]
    return found


def components(data, **kwargs):
    idx = component_indices()
    table = compute(data, **kwargs)
    return {name: table.isel(component=i) for name, i in idx.items()}


def test_returns_five_components_by_time():
    table = compute(make_data())
    assert set(table.dims) == {"component", "time"}
    assert table.sizes["component"] == 5
    assert table.sizes["time"] == 2


def test_potential_energy_is_surface_pressure_times_surface_geopotential():
    result = components(make_data(sp=1.0e5, zs=5000.0))
    # ps * Phi_s / g * 4*pi*a^2 = 1e5 * 5000 / 9.80665 * 4*pi*(6.371e6)^2
    # = 5.0986e7 J/m^2 * 5.1006e14 m^2 = 2.6006e22 J
    expected = 1.0e5 * 5000.0 / G * 4.0 * np.pi * RADIUS**2
    np.testing.assert_allclose(result["potential"].values, expected, rtol=0.02)


def test_potential_energy_is_linear_in_surface_pressure():
    low = components(make_data(sp=5.0e4))["potential"].values
    high = components(make_data(sp=1.0e5))["potential"].values
    # 1e5 / 5e4 = 2
    np.testing.assert_allclose(high / low, 2.0, rtol=1e-6)


def test_latent_to_internal_ratio():
    result = components(make_data(t=250.0, q=0.01))
    # Lv*q = 2.501e6 * 0.01 = 25010
    # (cpd*0.99 + cpv*0.01)*250 = (994.59 + 18.50)*250 = 253273
    # ratio = 25010 / 253273 = 0.09875
    expected = LV * 0.01 / ((CPD * 0.99 + CPV * 0.01) * 250.0)
    np.testing.assert_allclose(result["latent"].values / result["internal"].values, expected, rtol=0.01)


def test_internal_energy_uses_moist_heat_capacity():
    dry = components(make_data(q=0.0))["internal"].values
    moist = components(make_data(q=0.02))["internal"].values
    # (1004.64*0.98 + 1850*0.02) / 1004.64 = 1021.547 / 1004.64 = 1.01683
    expected = (CPD * 0.98 + CPV * 0.02) / CPD
    np.testing.assert_allclose(moist / dry, expected, rtol=1e-3)


def test_latent_energy_is_zero_for_dry_air():
    result = components(make_data(q=0.0))
    # Lv * 0 = 0
    np.testing.assert_allclose(result["latent"].values, 0.0, atol=1e-6)


def test_horizontal_kinetic_to_internal_ratio():
    result = components(make_data(t=250.0, q=0.01, u=30.0, v=40.0))
    # 0.5*(30^2 + 40^2) = 1250; 1250 / 253273 = 0.004935
    expected = 1250.0 / ((CPD * 0.99 + CPV * 0.01) * 250.0)
    np.testing.assert_allclose(result["kinetic_h"].values / result["internal"].values, expected, rtol=0.01)


def test_vertical_to_horizontal_kinetic_ratio():
    result = components(make_data(u=30.0, v=40.0, w=2.0))
    # (0.5*2^2) / (0.5*(30^2 + 40^2)) = 2 / 1250 = 0.0016
    np.testing.assert_allclose(result["kinetic_v"].values / result["kinetic_h"].values, 0.0016, rtol=1e-6)


def test_horizontal_kinetic_energy_ignores_wind_direction():
    first = components(make_data(u=30.0, v=40.0))["kinetic_h"].values
    second = components(make_data(u=-40.0, v=-30.0))["kinetic_h"].values
    # 0.5*(900 + 1600) = 0.5*(1600 + 900) = 1250
    np.testing.assert_allclose(second, first, rtol=1e-10)


def test_column_integrals_scale_with_pressure_depth():
    single = components(make_data(level=LEVEL))
    double = components(make_data(level=2.0 * LEVEL))
    # depth goes from 800 to 1600 units, so every pressure integral doubles
    for name in ("internal", "latent", "kinetic_h", "kinetic_v"):
        np.testing.assert_allclose(double[name].values / single[name].values, 2.0, rtol=1e-6)


def test_each_time_is_integrated_separately():
    data = make_data()
    data["t"][1] = 300.0
    result = components(data)
    internal = result["internal"].values
    # same q and depth, so ratio = 300 / 250 = 1.2
    np.testing.assert_allclose(internal[1] / internal[0], 1.2, rtol=1e-6)


def test_preserve_horizontal_sums_to_domain_integral():
    data = make_data()
    total = compute(data)
    preserved = compute(data, preserve_horizontal=True)
    assert preserved.sizes["latitude"] == len(LAT)
    assert preserved.sizes["longitude"] == len(LON)
    summed = preserved.sum(["latitude", "longitude"])
    np.testing.assert_allclose(
        summed.transpose("component", "time").values,
        total.transpose("component", "time").values,
        rtol=1e-6,
    )


def test_preserve_horizontal_weights_by_cosine_of_latitude():
    result = components(make_data(), preserve_horizontal=True)
    internal = result["internal"].isel(time=0, longitude=10)
    ratio = float(internal.sel(latitude=62.5)) / float(internal.sel(latitude=2.5))
    # cos(62.5 deg) / cos(2.5 deg) = 0.46175 / 0.99905 = 0.46219
    assert ratio == pytest.approx(np.cos(np.deg2rad(62.5)) / np.cos(np.deg2rad(2.5)), rel=0.01)


def test_preserve_vertical_sums_to_column_integral():
    data = make_data()
    total = components(data)
    idx = component_indices()
    preserved = compute(data, preserve_vertical=True)
    assert preserved.sizes["level"] == len(LEVEL)
    for name in ("internal", "latent", "kinetic_h", "kinetic_v"):
        summed = preserved.isel(component=idx[name]).sum("level")
        np.testing.assert_allclose(summed.values, total[name].values, rtol=1e-6)


def test_custom_variable_and_coordinate_names():
    data = make_data()
    renamed = data.rename(
        {
            "latitude": "y",
            "longitude": "x",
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
    )
    result = energy_components_lat_lon(
        renamed,
        longitude_name="x",
        latitude_name="y",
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
    expected = energy_components_lat_lon(data)
    if isinstance(result, xr.Dataset):
        result = result.to_array("component")
        expected = expected.to_array("component")
    result = result.transpose(..., "when")
    expected = expected.transpose(..., "time")
    np.testing.assert_allclose(result.values, expected.values, rtol=1e-10)


# LOOKS WRONG: potential energy is stated as (1/g) times the integral of z_s*Phi_s, but I expect p_s*Phi_s (Trenberth et al. 2002), because z_s is itself the surface geopotential, the product does not give energy, and surface pressure would go unused.

# NOT SETTLED: units of the level coordinate and of w are not stated; is level in Pa or hPa (converted internally or not), and is w in m/s or a pressure velocity in Pa/s?
# NOT SETTLED: the equations omit condensate; when liquid or ice mass fractions are supplied, how should they enter the internal and latent energies (dry fraction, heat capacities, sign and size of the latent heat of fusion)?
