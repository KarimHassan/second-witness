import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.coaxial import Coaxial


def make_freq(npoints=3):
    return Frequency(1, 5, npoints, unit='GHz')


def assert_radius(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)


def test_a_with_default_inner_diameter():
    line = Coaxial(make_freq())
    # default Dint = 0.00081 m, so a = 0.00081 / 2 = 0.000405 m
    assert_radius(line.a, 0.000405)


@pytest.mark.parametrize(
    "dint, dout, expected",
    [
        # a = 0.91e-3 / 2 = 0.455e-3 m
        (0.91e-3, 2.95e-3, 0.455e-3),
        # a = 3.04e-3 / 2 = 1.52e-3 m
        (3.04e-3, 7.00e-3, 1.52e-3),
        # a = 1e-6 / 2 = 5e-7 m
        (1e-6, 3e-6, 5e-7),
        # a = 2 / 2 = 1 m (integer input)
        (2, 5, 1.0),
    ],
)
def test_a_is_half_of_inner_diameter(dint, dout, expected):
    line = Coaxial(make_freq(), Dint=dint, Dout=dout)
    assert_radius(line.a, expected)


def test_a_with_array_inner_diameter():
    dint = np.array([1.0e-3, 1.2e-3, 1.4e-3])
    dout = np.array([4.0e-3, 4.1e-3, 4.2e-3])
    line = Coaxial(make_freq(), Dint=dint, Dout=dout)
    # a = [1.0e-3/2, 1.2e-3/2, 1.4e-3/2] = [0.5e-3, 0.6e-3, 0.7e-3] m
    assert_radius(line.a, np.array([0.5e-3, 0.6e-3, 0.7e-3]))


def test_a_with_list_inner_diameter():
    line = Coaxial(make_freq(), Dint=[1.0e-3, 1.2e-3, 1.4e-3],
                   Dout=[4.0e-3, 4.1e-3, 4.2e-3])
    # a = [1.0e-3/2, 1.2e-3/2, 1.4e-3/2] = [0.5e-3, 0.6e-3, 0.7e-3] m
    assert_radius(line.a, np.array([0.5e-3, 0.6e-3, 0.7e-3]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epsilon_r": 2.3, "tan_delta": 2e-4},
        {"sigma": 1e6},
        {"tout": 0.2e-3},
        {"model": "tesche"},
        {"z0_port": 50},
        {"z0_override": 75},
        {"dielectric": {"ep_r": 2.3 - 0.001j, "mu_r": 1}},
        {"inner_conductor": {"sigma": 58e6, "rms_roughness": 0.6e-6}},
        {"outer_conductor": {"sigma": 58e6, "rms_roughness": 1e-6}},
        {"inner_conductor": [
            {"sigma": 41.1e6, "rms_roughness": 50e-9, "boundary_loc": 0},
            {"sigma": 58e6, "rms_roughness": 0.2e-6, "boundary_loc": 4e-6},
        ]},
    ],
)
def test_a_depends_only_on_inner_diameter(kwargs):
    line = Coaxial(make_freq(), Dint=0.91e-3, Dout=2.95e-3, **kwargs)
    # a = 0.91e-3 / 2 = 0.455e-3 m, whatever the materials or port settings
    assert_radius(line.a, 0.455e-3)


@pytest.mark.parametrize("dout", [2e-3, 5e-3, 20e-3])
def test_a_does_not_depend_on_outer_diameter(dout):
    line = Coaxial(make_freq(), Dint=1e-3, Dout=dout)
    # a = 1e-3 / 2 = 0.5e-3 m for every Dout
    assert_radius(line.a, 0.5e-3)


# LOOKS WRONG: `a` is documented as returning a float, but `Dint` may be array-like, for which I would expect an array of radii and a return type that says so.
