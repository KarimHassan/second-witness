import numpy as np
import pytest

from filterpy.gh.gh_filter import GHKFilter

# VRF of the prediction is VAR(x_{n+1,n}) / sigma^2 in steady state, for white
# measurement noise. It uses the g-h-k equations of Brookner (the class reference):
#   predict: xp = x + T*dx + T^2*ddx/2,  dxp = dx + T*ddx,  ddxp = ddx
#   update:  x = xp + g*y,  dx = dxp + h*y/T,  ddx = ddxp + 2*k*y/T^2
# Eliminating the state gives, from measurement z to prediction p:
#   p[n] + a1*p[n-1] + a2*p[n-2] + a3*p[n-3] = b0*z[n-1] + b1*z[n-2] + b2*z[n-3]
#   a1 = g+h+k-3,  a2 = 3-2g-h+k,  a3 = g-1
#   b0 = g+h+k,    b1 = -2g-h+k,   b2 = g
# The variance r0 then follows from the autocovariance (Yule-Walker) equations.


def make_filter(g, h, k, x=0.0, dx=0.0, ddx=0.0, dt=1.0):
    return GHKFilter(x=x, dx=dx, ddx=ddx, dt=dt, g=g, h=h, k=k)


def variance_from_definition(g, h, k):
    """Solve P = A P A' + b b' for the steady-state prediction covariance."""
    F = np.array([[1.0, 1.0, 0.5], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    gain = np.array([g, h, 2.0 * k])
    H = np.array([1.0, 0.0, 0.0])
    A = F @ (np.eye(3) - np.outer(gain, H))
    b = F @ gain
    assert np.max(np.abs(np.linalg.eigvals(A))) < 1.0  # stable filter
    P = np.linalg.solve(np.eye(9) - np.kron(A, A), np.outer(b, b).ravel())
    return P[0]


def test_vrf_prediction_typical_gains():
    f = make_filter(g=0.5, h=0.4, k=0.1)
    # a = (-2, 1.7, -0.5), b = (1, -1.3, 0.5)
    # Yule-Walker reduces to: -1.15*r0 + 1.45*r1 = -0.70
    #                         -0.44*r0 + 0.60*r1 = -0.16
    # r0 = (-0.70*0.60 - 1.45*(-0.16)) / (-1.15*0.60 - 1.45*(-0.44))
    #    = -0.188 / -0.052 = 47/13
    np.testing.assert_allclose(f.VRF_prediction(), 47.0 / 13.0, rtol=1e-9)


def test_vrf_prediction_second_typical_gains():
    f = make_filter(g=0.8, h=0.5, k=0.1)
    # a = (-1.6, 1.0, -0.2), b = (1.4, -2.0, 0.8)
    # Yule-Walker reduces to: -1.40*r0 + 1.640*r1 = -2.3840
    #                          0.28*r0 - 0.176*r1 =  0.5456
    # r0 = (-2.384*(-0.176) - 1.64*0.5456) / (1.4*0.176 - 1.64*0.28)
    #    = -0.4752 / -0.2128 = 297/133
    np.testing.assert_allclose(f.VRF_prediction(), 297.0 / 133.0, rtol=1e-9)


def test_vrf_prediction_with_zero_k_matches_g_h_filter():
    f = make_filter(g=0.5, h=0.4, k=0.0)
    # g-h prediction VRF = (2g^2 + 2h + gh) / (g*(4 - 2g - h))
    # = (0.5 + 0.8 + 0.2) / (0.5*(4 - 1.0 - 0.4)) = 1.5 / 1.3
    np.testing.assert_allclose(f.VRF_prediction(), 1.5 / 1.3, rtol=1e-9)


@pytest.mark.parametrize(
    "g, h, k",
    [
        (0.2, 0.02, 0.001),
        (0.5, 0.4, 0.1),
        (0.8, 0.5, 0.1),
        (0.9, 0.7, 0.2),
        (1.0, 0.5, 0.05),
    ],
)
def test_vrf_prediction_matches_variance_definition(g, h, k):
    f = make_filter(g=g, h=h, k=k)
    # expected = P[0, 0] of the stationary prediction covariance (unit noise)
    np.testing.assert_allclose(
        f.VRF_prediction(), variance_from_definition(g, h, k), rtol=1e-8
    )


def test_vrf_prediction_very_small_result():
    g, h = 1e-12, 1e-24
    f = make_filter(g=g, h=h, k=0.0)
    # (2g^2 + 2h + gh) / (g*(4 - 2g - h))
    # = (2e-24 + 2e-24 + 1e-36) / (1e-12 * (4 - 2e-12 - 1e-24))
    # which is about 1e-12
    expected = (2e-24 + 2e-24 + 1e-36) / (1e-12 * (4.0 - 2e-12 - 1e-24))
    np.testing.assert_allclose(f.VRF_prediction(), expected, rtol=1e-6)


def test_vrf_prediction_very_large_result():
    f = make_filter(g=1e-12, h=1.0, k=0.0)
    # (2g^2 + 2h + gh) / (g*(4 - 2g - h))
    # = (2e-24 + 2 + 1e-12) / (1e-12 * (3 - 2e-12))
    # which is about 6.67e11
    expected = (2e-24 + 2.0 + 1e-12) / (1e-12 * (3.0 - 2e-12))
    np.testing.assert_allclose(f.VRF_prediction(), expected, rtol=1e-6)


@pytest.mark.parametrize(
    "scale, dt", [(1e-12, 1e-12), (1e12, 1e12), (1e-12, 1e12), (1e12, 1e-12)]
)
def test_vrf_prediction_independent_of_units(scale, dt):
    f = make_filter(
        g=0.5, h=0.4, k=0.1, x=3.0 * scale, dx=2.0 * scale, ddx=scale, dt=dt
    )
    # A ratio of variances is dimensionless, so it stays 47/13
    np.testing.assert_allclose(f.VRF_prediction(), 47.0 / 13.0, rtol=1e-9)


def test_vrf_prediction_second_call_after_changing_gains():
    f = make_filter(g=0.5, h=0.4, k=0.1)
    # first gains: 47/13 (see the typical-gains test)
    np.testing.assert_allclose(f.VRF_prediction(), 47.0 / 13.0, rtol=1e-9)

    f.g = 0.8
    f.h = 0.5
    # k stays 0.1, so the new value is 297/133 (see the second typical-gains test)
    np.testing.assert_allclose(f.VRF_prediction(), 297.0 / 133.0, rtol=1e-9)


def test_vrf_prediction_second_call_after_changing_only_k():
    f = make_filter(g=0.5, h=0.4, k=0.1)
    np.testing.assert_allclose(f.VRF_prediction(), 47.0 / 13.0, rtol=1e-9)

    f.k = 0.0
    # g-h case: (0.5 + 0.8 + 0.2) / (0.5 * 2.6) = 1.5 / 1.3
    np.testing.assert_allclose(f.VRF_prediction(), 1.5 / 1.3, rtol=1e-9)
