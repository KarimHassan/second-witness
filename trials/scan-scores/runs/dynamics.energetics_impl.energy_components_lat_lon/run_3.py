import functools

import numpy as np
import pytest
import xarray as xr

from scores.dynamics.energetics_impl import energy_components_lat_lon

# Textbook values. The library's exact constants may differ slightly, so RTOL is 1%.
G = 9.80665  # m s-2
RADIUS = 6.371e6  # m
CPD = 1004.7  # J kg-1 K-1
CPV = 1850.0  # J kg-1 K-1
LV = 2.501e6  # J kg-1
RTOL = 1e-2

AREA = 4 * np.pi * RADIUS**2  # 4*pi*(6.371e6)^2 = 5.1006e14 m2
P_TOP = 20000.0  # Pa
P_SURF = 100000.0  # Pa
MASS = (P_SURF - P_TOP) * AREA / G  # 80000*5.1006e14/9.80665 = 4.161e18 kg

LAT = np.arange(-89.0, 90.0, 2.0)
LON = np.arange(0.0, 360.0, 2.0)
LEVELS_PA = np.array([20000.0, 40000.0, 60000.0, 80000.0, 100000.0])
TIMES = np.array([0, 1])
T_VALUES = np.array([250.0, 260.0])

# (factor applied to Pa for level, factor applied to Pa for sp)
UNIT_CONVENTIONS = [(0.01, 1.0), (1.0, 1.0), (0.01, 0.01)]

# (1/g) int (cpd(1-q)+cpv q) T: 4.161e18*(1004.7*0.99+1850*0.01)*[250,260] = [1.054e24, 1.096e24] J
INTERNAL = MASS * (CPD * 0.99 + CPV * 0.01) * T_VALUES
# (1/g) int Lv q: 4.161e18*2.501e6*0.01 = 1.041e23 J
LATENT = np.full(2, MASS * LV * 0.01)
# (1/g) int ps Phi_s: 1e5*3000*5.1006e14/9.80665 = 1.560e22 J
POTENTIAL = np.full(2, P_SURF * 3000.0 * AREA / G)
# (1/g) int (u^2+v^2)/2: 4.161e18*(30^2+40^2)/2 = 4.161e18*1250 = 5.201e21 J
KINETIC_H = np.full(2, MASS * 1250.0)
# (1/g) int w^2/2: 4.161e18*2^2/2 = 8.322e18 J
KINETIC_V = np.full(2, MASS * 2.0)


def make_data(convention, u=30.0, v=40.0, w=2.0, q=0.01, zs=3000.0):
    level_factor, sp_factor = convention
    coords = {
        "time": TIMES,
        "level": LEVELS_PA * level_factor,
        "latitude": LAT,
        "longitude": LON,
    }
    dims = ("time", "level", "latitude", "longitude")
    shape = (len(TIMES), len(LEVELS_PA), len(LAT), len(LON))

    def full(value):
        return (dims, np.broadcast_to(value, shape).astype(float).copy())

    surface_shape = (len(LAT), len(LON))
    return xr.Dataset(
        {
            "u": full(u),
            "v": full(v),
            "w": full(w),
            "q": full(q),
            "t": full(T_VALUES[:, None, None, None]),
            "sp": (
                ("time", "latitude", "longitude"),
                np.full((len(TIMES),) + surface_shape, P_SURF * sp_factor),
            ),
            "zs": (("latitude", "longitude"), np.broadcast_to(zs, surface_shape).astype(float).copy()),
        },
        coords=coords,
    )


def split_components(result):
    """Split the output into one DataArray per component, without assuming names or order."""
    arrays = [result[name] for name in result.data_vars] if isinstance(result, xr.Dataset) else [result]
    components = []
    for array in arrays:
        extra = [d for d in array.dims if d not in ("time", "level", "latitude", "longitude")]
        if not extra:
            components.append(array)
            continue
        assert len(extra) == 1, f"unexpected dimensions {array.dims}"
        components.extend(array.isel({extra[0]: i}) for i in range(array.sizes[extra[0]]))
    return components


def find_component(components, expected):
    """Index of the single component whose time series equals `expected`."""
    matches = [
        i
        for i, c in enumerate(components)
        if c.dims == ("time",) and np.allclose(c.values, expected, rtol=RTOL, atol=0)
    ]
    values = [c.values for c in components]
    assert len(matches) == 1, f"expected {expected}, got components {values}"
    return matches[0]


@functools.lru_cache(maxsize=None)
def unit_convention():
    """The documentation gives no pressure units, so find the convention the function accepts."""
    for convention in UNIT_CONVENTIONS:
        try:
            components = split_components(energy_components_lat_lon(make_data(convention)))
            find_component(components, INTERNAL)
            return convention
        except Exception:
            continue
    return UNIT_CONVENTIONS[0]


def run(data=None, **kwargs):
    if data is None:
        data = make_data(unit_convention())
    return split_components(energy_components_lat_lon(data, **kwargs))


@pytest.mark.parametrize(
    "expected",
    [INTERNAL, LATENT, POTENTIAL, KINETIC_H, KINETIC_V],
    ids=["internal", "latent", "potential", "kinetic_horizontal", "kinetic_vertical"],
)
def test_uniform_global_component(expected):
    find_component(run(), expected)


def test_kinetic_energy_uses_spherical_area_weighting():
    u = 30.0 * np.cos(np.deg2rad(LAT))[None, None, :, None]
    data = make_data(unit_convention(), u=u, v=0.0)
    # area mean of cos^2(lat) is 2/3, so (1/g) int u^2/2 = 4.161e18*450*2/3 = 1.248e21 J
    find_component(run(data), np.full(2, MASS * 450.0 * 2.0 / 3.0))


def test_potential_energy_from_one_hemisphere():
    zs = np.where(LAT > 0, 3000.0, 0.0)[:, None]
    data = make_data(unit_convention(), zs=zs)
    # half of the uniform value: 0.5*1.560e22 = 7.80e21 J
    find_component(run(data), 0.5 * POTENTIAL)


def test_dry_air_has_zero_latent_energy_and_dry_internal_energy():
    components = run(make_data(unit_convention(), q=0.0))
    # Lv*0 = 0 J
    find_component(components, np.zeros(2))
    # 4.161e18*1004.7*[250,260] = [1.045e24, 1.087e24] J
    find_component(components, MASS * CPD * T_VALUES)


def test_custom_names_give_same_values():
    names = {
        "longitude": "x",
        "latitude": "y",
        "level": "p",
        "time": "when",
        "u": "uu",
        "v": "vv",
        "w": "ww",
        "t": "temp",
        "q": "hum",
        "sp": "psurf",
        "zs": "phis",
    }
    data = make_data(unit_convention())
    original = energy_components_lat_lon(data)
    renamed = energy_components_lat_lon(
        data.rename(names),
        longitude_name="x",
        latitude_name="y",
        pressure_level_name="p",
        time_name="when",
        zonal_velocity_name="uu",
        meridional_velocity_name="vv",
        vertical_velocity_name="ww",
        temperature_name="temp",
        vapour_mass_fraction_name="hum",
        surface_pressure_name="psurf",
        surface_geopotential_name="phis",
    )
    if isinstance(original, xr.Dataset):
        original, renamed = original.to_array(), renamed.to_array()
    assert original.size == renamed.size
    np.testing.assert_allclose(np.sort(renamed.values.ravel()), np.sort(original.values.ravel()), rtol=1e-10)


def test_zero_liquid_and_ice_do_not_change_result():
    data = make_data(unit_convention())
    with_condensate = data.assign(ql=data["q"] * 0.0, qi=data["q"] * 0.0)
    components = run(with_condensate, liquid_mass_fraction_name="ql", ice_mass_fraction_name="qi")
    for expected in (INTERNAL, LATENT, POTENTIAL, KINETIC_H, KINETIC_V):
        find_component(components, expected)


def test_preserve_horizontal_sums_to_domain_integral():
    totals = run()
    preserved = run(preserve_horizontal=True)
    assert len(preserved) == len(totals)
    for part, total in zip(preserved, totals):
        assert {"time", "latitude", "longitude"} <= set(part.dims)
        summed = part.sum(["latitude", "longitude"]).transpose("time")
        np.testing.assert_allclose(summed.values, total.values, rtol=1e-6)


def test_preserve_vertical_sums_to_domain_integral():
    totals = run()
    preserved = run(preserve_vertical=True)
    # potential energy is a surface term, so only the four volume integrals are summed over level
    for expected in (INTERNAL, LATENT, KINETIC_H, KINETIC_V):
        index = find_component(totals, expected)
        assert "level" in preserved[index].dims
        summed = preserved[index].sum("level").transpose("time")
        np.testing.assert_allclose(summed.values, expected, rtol=RTOL)


# LOOKS WRONG: Potential = (1/g) int z_s Phi_s dOmega, but I expect (1/g) int p_s Phi_s dOmega (Taylor 2011), because a product of surface height or geopotential with geopotential is not an energy, and surface pressure is an input; the tests use p_s Phi_s.
# LOOKS WRONG: Kinetic (vertical) = int w^2/2 on pressure levels, but I expect no such term in a hydrostatic budget (or w explicitly in m/s), because pressure-level vertical velocity is usually in Pa/s, which does not give J/kg.
# LOOKS WRONG: Internal uses C_pd(1-q) + C_pv q even though liquid and ice fractions are accepted, but I expect dry fraction 1-q-q_l-q_i plus condensate heat capacities, because otherwise condensate is counted as dry air.
# LOOKS WRONG: Returns is described as a "2D array" time series, but I expect more dimensions when preserve_horizontal or preserve_vertical is true, because those options keep latitude, longitude or level.

# NOT SETTLED: the units of the level coordinate and surface pressure are not stated (the tests accept Pa/Pa, hPa/Pa or hPa/hPa); which units must each be supplied in?
# NOT SETTLED: the equations do not show how supplied liquid and ice fractions enter; which terms do they change, and with what heat capacities and latent heats?
