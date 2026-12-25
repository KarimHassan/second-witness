import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.coaxial import Coaxial


def make_frequency():
    return Frequency(1, 5, 3, unit="GHz")


def test_b_default_outer_diameter():
    line = Coaxial(make_frequency())
    # default Dout = 0.005 m, so b = 0.005 / 2 = 0.0025 m
    np.testing.assert_allclose(line.b, 0.0025, rtol=1e-12)


@pytest.mark.parametrize(
    "dint, dout, expected",
    [
        (0.91e-3, 2.95e-3, 1.475e-3),  # RG58: 2.95e-3 / 2 = 1.475e-3 m
        (3.04e-3, 7.00e-3, 3.5e-3),    # APC-7: 7.00e-3 / 2 = 3.5e-3 m
        (0.3e-6, 1.0e-6, 0.5e-6),      # 1.0e-6 / 2 = 0.5e-6 m
        (0.1, 0.4, 0.2),               # 0.4 / 2 = 0.2 m
    ],
)
def test_b_is_half_of_outer_diameter(dint, dout, expected):
    line = Coaxial(make_frequency(), Dint=dint, Dout=dout)
    np.testing.assert_allclose(line.b, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("dint", [0.5e-3, 1e-3, 3e-3])
def test_b_does_not_depend_on_inner_diameter(dint):
    line = Coaxial(make_frequency(), Dint=dint, Dout=4e-3)
    # b = 4e-3 / 2 = 2e-3 m for every Dint
    np.testing.assert_allclose(line.b, 2e-3, rtol=1e-12, atol=0)


def test_b_does_not_depend_on_materials():
    line = Coaxial(
        make_frequency(),
        Dint=1e-3,
        Dout=4e-3,
        epsilon_r=2.3,
        tan_delta=2e-4,
        sigma=1e6,
    )
    # b = 4e-3 / 2 = 2e-3 m
    np.testing.assert_allclose(line.b, 2e-3, rtol=1e-12, atol=0)


def test_b_does_not_include_outer_wall_thickness():
    line = Coaxial(make_frequency(), Dint=0.91e-3, Dout=2.95e-3, tout=0.2e-3)
    # Dout is the diameter bounding the dielectric (as in the RG58 example);
    # the wall thickness is separate: b = 2.95e-3 / 2 = 1.475e-3 m
    np.testing.assert_allclose(line.b, 1.475e-3, rtol=1e-12, atol=0)


def test_b_with_array_outer_diameter():
    line = Coaxial(
        make_frequency(),
        Dint=1e-3,
        Dout=np.array([3e-3, 4e-3, 5e-3]),
    )
    # element-wise halves: [3e-3, 4e-3, 5e-3] / 2 = [1.5e-3, 2e-3, 2.5e-3] m
    np.testing.assert_allclose(line.b, [1.5e-3, 2e-3, 2.5e-3], rtol=1e-12, atol=0)


def test_b_with_list_outer_diameter():
    line = Coaxial(
        make_frequency(),
        Dint=[1e-3, 1e-3, 1e-3],
        Dout=[3e-3, 4e-3, 5e-3],
    )
    # element-wise halves: [3e-3, 4e-3, 5e-3] / 2 = [1.5e-3, 2e-3, 2.5e-3] m
    np.testing.assert_allclose(
        np.asarray(line.b), [1.5e-3, 2e-3, 2.5e-3], rtol=1e-12, atol=0
    )


def test_b_from_z0_dout_constructor():
    line = Coaxial.from_Z0_Dout(make_frequency(), z0=50, epsilon_r=2.3, Dout=7e-3)
    # b = 7e-3 / 2 = 3.5e-3 m
    np.testing.assert_allclose(line.b, 3.5e-3, rtol=1e-12, atol=0)


# LOOKS WRONG: `b` is documented as returning "b : float", but I would expect "number or array-like", because the class states that Dout may be a vector.
# LOOKS WRONG: `Rs` is documented in "Ohm/area", but I would expect Ohm per square (dimensionally Ohm), because surface resistivity is not a resistance divided by an area.
