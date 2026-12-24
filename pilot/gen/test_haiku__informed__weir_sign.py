# generated: haiku / informed / weir-sign
import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

# Expected values come from the documented equation
#   Q = C * tan(theta/2) * sqrt(g) * (h1 + k)**2.5
# with g = 9.80665 m/s^2, and C and k linearly interpolated from the tabulated
# angles in the Notes. The implementation computes (h1 - k) instead of (h1 + k),
# so these tests are expected to fail until that sign is corrected.

RTOL = 1e-3


def test_documented_docstring_example_angle_45_h_0_6():
    # angle 45 lies between the 40 and 60 knots (fraction 0.25):
    #   C = 0.58 + 0.25*(0.575 - 0.58) = 0.57875
    #   k = 0.0017 + 0.25*(0.0012 - 0.0017) = 0.001575
    #   tan(22.5 deg) = 0.41421356
    #   sqrt(9.80665) = 3.1320919
    #   C*tan*sqrt(g) = 0.57875 * 0.41421356 * 3.1320919 = 0.7508442
    #   (0.6 + 0.001575)^2.5 = 0.601575^2.5 = 0.280688
    #   Q = 0.7508442 * 0.280688 = 0.210753
    # The docstring lists 0.2107173; the relative difference is ~2e-4, within RTOL.
    assert Q_weir_V_Shen(0.6, angle=45) == pytest.approx(0.210753, rel=RTOL)


def test_angle_90_h1_1_0():
    # angle 90 lies between the 80 and 100 knots (fraction 0.5):
    #   C = 0.575 + 0.5*(0.58 - 0.575) = 0.5775
    #   k = 0.001 + 0.5*(0.001 - 0.001) = 0.001
    #   tan(45 deg) = 1
    #   sqrt(9.80665) = 3.1320919
    #   C*tan*sqrt(g) = 0.5775 * 3.1320919 = 1.8087831
    #   (1.0 + 0.001)^2.5 = 1.0025019
    #   Q = 1.8087831 * 1.0025019 = 1.813308
    assert Q_weir_V_Shen(1.0, angle=90) == pytest.approx(1.81331, rel=RTOL)


def test_angle_60_h1_1_0_exact_knot():
    # angle 60 is a tabulated knot: C = 0.575, k = 0.0012
    #   tan(30 deg) = 0.5773503
    #   C*tan*sqrt(g) = 0.575 * 0.5773503 * 3.1320919 = 1.0397806
    #   (1.0 + 0.0012)^2.5 = 1.0012^2.5 = 1.0030027
    #   Q = 1.0397806 * 1.0030027 = 1.042903
    assert Q_weir_V_Shen(1.0, angle=60) == pytest.approx(1.04290, rel=RTOL)


def test_angle_20_h1_0_5_exact_knot():
    # angle 20 is a tabulated knot: C = 0.59, k = 0.0028
    #   tan(10 deg) = 0.1763270
    #   C*tan*sqrt(g) = 0.59 * 0.1763270 * 3.1320919 = 0.3258416
    #   (0.5 + 0.0028)^2.5 = 0.5028^2.5 = 0.179262
    #   Q = 0.3258416 * 0.179262 = 0.058407
    assert Q_weir_V_Shen(0.5, angle=20) == pytest.approx(0.058407, rel=RTOL)


def test_head_dependence_is_power_2_5_with_plus_k_offset():
    # With angle 90 the prefactor C*tan*sqrt(g) cancels in a ratio, so
    #   Q(1.0)/Q(0.5) = ((1.0 + 0.001)/(0.5 + 0.001))^2.5
    #                 = (1.001/0.501)^2.5 = 1.998004^2.5
    #   ln(1.998004) = 0.6921487; * 2.5 = 1.7303717; exp = 5.642751
    # The ratio is independent of g, C and tan, so it isolates the sign of k.
    ratio = Q_weir_V_Shen(1.0, angle=90) / Q_weir_V_Shen(0.5, angle=90)
    assert ratio == pytest.approx(5.642751, rel=1e-4)


def test_flow_increases_monotonically_with_head():
    heads = np.linspace(0.05, 1.0, 20)
    flows = np.array([Q_weir_V_Shen(float(h), angle=90) for h in heads])
    assert np.all(np.isfinite(flows))
    assert np.all(np.diff(flows) > 0)
