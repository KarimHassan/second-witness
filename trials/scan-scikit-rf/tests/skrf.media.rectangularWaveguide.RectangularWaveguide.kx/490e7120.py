import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.rectangularWaveguide import RectangularWaveguide


def make_freq():
    return Frequency(75, 110, 11, unit="GHz")


def test_kx_default_width_and_mode_index():
    wg = RectangularWaveguide(make_freq())
    # m=1, a=1 m: kx = 1*pi/1 = 3.141592653589793 rad/m
    assert wg.kx == pytest.approx(3.141592653589793, rel=1e-12)


def test_kx_wr10_te10():
    wg = RectangularWaveguide(make_freq(), a=2.54e-3)
    # kx = 1*pi/0.00254 = 1236.847501413304 rad/m
    assert wg.kx == pytest.approx(1236.847501413304, rel=1e-12)


def test_kx_te20():
    wg = RectangularWaveguide(make_freq(), a=0.01, m=2)
    # kx = 2*pi/0.01 = 200*pi = 628.3185307179587 rad/m
    assert wg.kx == pytest.approx(628.3185307179587, rel=1e-12)


def test_kx_higher_mode_index():
    wg = RectangularWaveguide(make_freq(), a=0.5, m=3)
    # kx = 3*pi/0.5 = 6*pi = 18.84955592153876 rad/m
    assert wg.kx == pytest.approx(18.84955592153876, rel=1e-12)


def test_kx_is_zero_for_te01():
    wg = RectangularWaveguide(make_freq(), a=0.02, m=0, n=1)
    # kx = 0*pi/0.02 = 0 rad/m
    assert wg.kx == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("b", [None, 0.001, 0.004, 0.02])
def test_kx_does_not_depend_on_height(b):
    wg = RectangularWaveguide(make_freq(), a=0.008, b=b)
    # kx = 1*pi/0.008 = 125*pi = 392.6990816987241 rad/m
    assert wg.kx == pytest.approx(392.6990816987241, rel=1e-12)


@pytest.mark.parametrize("mode_type", ["te", "tm"])
def test_kx_with_both_indices_nonzero(mode_type):
    wg = RectangularWaveguide(
        make_freq(), a=0.004, b=0.002, m=2, n=3,
        mode_type=mode_type, model="marcuvitz",
    )
    # kx = 2*pi/0.004 = 500*pi = 1570.7963267948965 rad/m
    assert wg.kx == pytest.approx(1570.7963267948965, rel=1e-12)


def test_kx_does_not_depend_on_filling():
    wg = RectangularWaveguide(make_freq(), a=0.002, ep_r=2.1, mu_r=1.5)
    # kx = 1*pi/0.002 = 500*pi = 1570.7963267948965 rad/m
    assert wg.kx == pytest.approx(1570.7963267948965, rel=1e-12)


@pytest.mark.parametrize("rho", [None, 0, 1 / 58e6, 1e-6])
def test_kx_does_not_depend_on_wall_resistivity(rho):
    wg = RectangularWaveguide(make_freq(), a=0.005, rho=rho)
    # kx = 1*pi/0.005 = 200*pi = 628.3185307179587 rad/m
    assert wg.kx == pytest.approx(628.3185307179587, rel=1e-12)


def test_kx_does_not_depend_on_frequency_band():
    low = RectangularWaveguide(Frequency(1, 2, 3, unit="GHz"), a=0.1)
    high = RectangularWaveguide(Frequency(100, 200, 7, unit="GHz"), a=0.1)
    # kx = 1*pi/0.1 = 10*pi = 31.41592653589793 rad/m
    assert np.allclose(low.kx, 31.41592653589793, rtol=1e-12, atol=0)
    assert np.allclose(high.kx, 31.41592653589793, rtol=1e-12, atol=0)
