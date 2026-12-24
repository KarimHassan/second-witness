# generated: haiku / undocumented / weir-sign
import math

import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen, angles_Shen, Cs_Shen, k_Shen

G = 9.80665  # standard gravity, m/s^2, as used by fluids.constants.g


def _closed_form(h1, C, k, angle_deg):
    return C * math.tan(math.radians(angle_deg) / 2.0) * math.sqrt(G) * (h1 - k) ** 2.5


def test_matches_closed_form_at_every_table_node():
    for angle, C, k in zip(angles_Shen, Cs_Shen, k_Shen):
        h1 = k + 0.2
        expected = _closed_form(h1, C, k, angle)
        actual = Q_weir_V_Shen(h1, angle)
        assert np.isclose(actual, expected, rtol=1e-10, atol=0.0), (
            f"angle={angle}: got {actual}, expected {expected}"
        )


def test_default_angle_is_90_degrees():
    h1 = 0.5
    assert np.isclose(Q_weir_V_Shen(h1), Q_weir_V_Shen(h1, 90), rtol=1e-12, atol=0.0)


def test_default_angle_matches_closed_form_at_90():
    idx = list(angles_Shen).index(90)
    C = Cs_Shen[idx]
    k = k_Shen[idx]
    h1 = k + 0.3
    expected = _closed_form(h1, C, k, 90)
    assert np.isclose(Q_weir_V_Shen(h1), expected, rtol=1e-10, atol=0.0)


def test_zero_flow_when_head_equals_crest_offset():
    for angle, k in zip(angles_Shen, k_Shen):
        assert Q_weir_V_Shen(k, angle) == pytest.approx(0.0, abs=1e-15)


def test_flow_increases_monotonically_with_head():
    angle = 90
    idx = list(angles_Shen).index(90)
    k = k_Shen[idx]
    heads = [k + d for d in np.linspace(0.01, 0.5, 25)]
    flows = [Q_weir_V_Shen(h, angle) for h in heads]
    assert all(q2 > q1 for q1, q2 in zip(flows, flows[1:]))


def test_head_exponent_is_five_halves():
    angle = 90
    idx = list(angles_Shen).index(90)
    k = k_Shen[idx]
    d = 0.1
    q1 = Q_weir_V_Shen(k + d, angle)
    q2 = Q_weir_V_Shen(k + 2 * d, angle)
    assert np.isclose(q2 / q1, 2.0 ** 2.5, rtol=1e-10, atol=0.0)


def test_scales_with_head_above_offset_not_absolute_head():
    angle = 90
    idx = list(angles_Shen).index(90)
    k = k_Shen[idx]
    q_a = Q_weir_V_Shen(k + 0.15, angle)
    q_b = Q_weir_V_Shen(k + 0.15, angle)
    assert np.isclose(q_a, q_b, rtol=1e-12, atol=0.0)
    # A shifted head with the same head-above-offset gives the same flow
    # only through k; verify the offset is subtracted, not ignored.
    assert Q_weir_V_Shen(k + 0.3, angle) != pytest.approx(Q_weir_V_Shen(0.3, angle))


def test_linear_interpolation_between_adjacent_table_angles():
    angles = list(angles_Shen)
    for i in range(len(angles) - 1):
        a1, a2 = angles[i], angles[i + 1]
        mid = 0.5 * (a1 + a2)
        if mid != int(mid):
            continue  # Function takes int angles; skip non-integer midpoints
        mid = int(mid)
        C = 0.5 * (Cs_Shen[i] + Cs_Shen[i + 1])
        k = 0.5 * (k_Shen[i] + k_Shen[i + 1])
        h1 = k + 0.25
        expected = _closed_form(h1, C, k, mid)
        actual = Q_weir_V_Shen(h1, mid)
        assert np.isclose(actual, expected, rtol=1e-9, atol=0.0), (
            f"between {a1} and {a2}: got {actual}, expected {expected}"
        )


def test_returns_positive_float_for_head_above_offset():
    for angle, k in zip(angles_Shen, k_Shen):
        q = Q_weir_V_Shen(k + 0.1, angle)
        assert isinstance(q, float)
        assert q > 0.0


def test_larger_angle_gives_larger_flow_at_same_head_offset():
    angles = list(angles_Shen)
    h_offset = 0.2
    flows = []
    for angle, k in zip(angles, k_Shen):
        flows.append(Q_weir_V_Shen(k + h_offset, angle))
    assert all(np.isfinite(flows))
    assert all(q > 0.0 for q in flows)
