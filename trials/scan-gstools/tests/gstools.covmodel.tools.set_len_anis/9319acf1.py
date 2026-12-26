import numpy as np
import pytest

from gstools.covmodel.tools import set_len_anis


def check(result, expected_len, expected_anis):
    len_scale, anis = result
    assert np.ndim(len_scale) == 0
    assert len_scale == pytest.approx(expected_len)
    anis = np.asarray(anis, dtype=float)
    assert anis.shape == (len(expected_anis),)
    np.testing.assert_allclose(anis, expected_anis)


def test_scalar_len_scale_full_anis_2d():
    # one length scale, so len_scale = 10 and the given anis is kept
    check(set_len_anis(2, 10.0, [0.5]), 10.0, [0.5])


def test_scalar_len_scale_full_anis_3d():
    # dim - 1 = 2 factors are given, so both are kept in order
    check(set_len_anis(3, 10.0, [0.5, 0.25]), 10.0, [0.5, 0.25])


def test_scalar_anis_2d():
    # 2D has one transversal axis: anis = [0.3]
    check(set_len_anis(2, 4.0, 0.3), 4.0, [0.3])


def test_scalar_anis_3d_padded_with_leading_one():
    # a single value e = 0.3 in 3D equals [1, e] = [1, 0.3]
    check(set_len_anis(3, 4.0, 0.3), 4.0, [1.0, 0.3])


def test_short_anis_list_3d():
    # documented: [e] in 3D equals [1, e] = [1, 2]
    check(set_len_anis(3, 4.0, [2.0]), 4.0, [1.0, 2.0])


def test_short_anis_list_4d():
    # 4D needs 3 factors; fill the first with 1: [1, 0.5, 0.2]
    check(set_len_anis(4, 4.0, [0.5, 0.2]), 4.0, [1.0, 0.5, 0.2])


def test_single_element_len_scale_list_keeps_anis():
    # only one length value (not "at least two"), so anis is not recalculated
    check(set_len_anis(3, [7.0], [0.5, 0.25]), 7.0, [0.5, 0.25])


def test_integer_len_scale_returns_float():
    len_scale, _ = set_len_anis(2, 10, [0.5])
    assert isinstance(len_scale, float)
    # main length scale is the given value, 10
    assert len_scale == pytest.approx(10.0)


def test_one_dimension_main_length_scale():
    len_scale, anis = set_len_anis(1, 3.0, 1.0)
    # the x length scale is 3
    assert len_scale == pytest.approx(3.0)
    # dim - 1 = 0 transversal axes
    assert len(anis) == 0


@pytest.mark.parametrize("dim", [2, 3, 4])
def test_equal_length_scales_recalculate_to_isotropy(dim):
    # all lengths are 5, so there is no anisotropy: dim - 1 ones,
    # replacing the passed value 0.1
    check(set_len_anis(dim, [5.0] * dim, 0.1), 5.0, [1.0] * (dim - 1))


def test_len_scale_list_main_value_is_x_direction():
    len_scale, _ = set_len_anis(3, [10.0, 5.0, 2.0], [1.0, 1.0])
    # the x direction is the first entry, 10
    assert len_scale == pytest.approx(10.0)


def test_len_scale_list_overrides_anis():
    len_a, anis_a = set_len_anis(3, [10.0, 5.0, 2.0], [1.0, 1.0])
    len_b, anis_b = set_len_anis(3, [10.0, 5.0, 2.0], [7.0, 9.0])
    # anis is recalculated from the lengths, so the passed anis has no effect
    assert len_a == pytest.approx(len_b)
    np.testing.assert_allclose(anis_a, anis_b)
    # the transversal lengths 5 and 2 both differ from 10, so neither factor is 1
    assert len(anis_a) == 2
    assert not np.any(np.isclose(anis_a, 1.0))


def test_short_len_scale_list_repeats_last_value():
    short_len, short_anis = set_len_anis(3, [10.0, 5.0], 1.0)
    full_len, full_anis = set_len_anis(3, [10.0, 5.0, 5.0], 1.0)
    # documented: [l1, l2] in 3D equals [l1, l2, l2]
    assert short_len == pytest.approx(full_len)
    assert short_len == pytest.approx(10.0)
    np.testing.assert_allclose(short_anis, full_anis)
    # both transversal axes have length 5, so their factors are equal
    assert len(short_anis) == 2
    assert short_anis[0] == pytest.approx(short_anis[1])


@pytest.mark.parametrize("dim", [2, 3])
def test_latlon_has_no_anisotropy(dim):
    len_scale, anis = set_len_anis(dim, 100.0, 0.5, latlon=True)
    # the main length scale is unchanged, 100
    assert len_scale == pytest.approx(100.0)
    # no spatial anisotropy: every factor is 1
    assert len(anis) > 0
    np.testing.assert_allclose(anis, 1.0)


# NOT SETTLED: the formula for anis recalculated from a len_scale list is not given; is each factor l_i / l_1 or l_1 / l_i?
