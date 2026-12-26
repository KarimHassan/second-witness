import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Gau(CovModel):
    """Minimal concrete model: Gaussian correlation."""

    def cor(self, h):
        return np.exp(-(np.asarray(h, dtype=float) ** 2))


def test_isotropic_3d_ratio_is_one():
    model = Gau(dim=3, len_scale=7.0)
    # l_y = l_x = 7, so the ratio is 7 / 7 = 1 in either orientation
    assert model.pykrige_anis_y == pytest.approx(1.0)


def test_only_z_anisotropy_leaves_y_ratio_one():
    model = Gau(dim=3, len_scale=10.0, anis=[1.0, 0.2])
    # e_y = 1, so l_y / l_x = 1 / 1 = 1
    assert model.pykrige_anis_y == pytest.approx(1.0)


def test_single_anis_value_in_3d_applies_to_z_only():
    model = Gau(dim=3, len_scale=10.0, anis=0.25)
    # documented: a single anis value in 3D sets e_y = 1, so the ratio is 1
    assert model.pykrige_anis_y == pytest.approx(1.0)


def test_y_anisotropy_gives_ratio_different_from_one():
    model = Gau(dim=3, len_scale=10.0, anis=[0.25, 1.0])
    # l_y = 0.25 * 10 = 2.5 differs from l_x = 10, so the ratio is not 1
    assert model.pykrige_anis_y > 0
    assert model.pykrige_anis_y != pytest.approx(1.0)


def test_reciprocal_anisotropy_gives_reciprocal_ratio():
    short_y = Gau(dim=3, anis=[0.25, 1.0])
    long_y = Gau(dim=3, anis=[4.0, 1.0])
    # swapping the y and x lengths inverts their ratio: product = 1
    assert short_y.pykrige_anis_y * long_y.pykrige_anis_y == pytest.approx(1.0)


def test_ratio_independent_of_z_anisotropy():
    first = Gau(dim=3, anis=[0.5, 0.1])
    second = Gau(dim=3, anis=[0.5, 3.0])
    # both have e_y = 0.5; e_z is not part of the y ratio
    assert first.pykrige_anis_y == pytest.approx(second.pykrige_anis_y)


def test_len_scale_list_matches_equivalent_anis():
    from_lengths = Gau(dim=3, len_scale=[10.0, 5.0, 2.0])
    # e_y = 5 / 10 = 0.5, e_z = 2 / 10 = 0.2
    from_anis = Gau(dim=3, len_scale=10.0, anis=[0.5, 0.2])
    assert from_lengths.pykrige_anis_y == pytest.approx(
        from_anis.pykrige_anis_y
    )


def test_two_len_scales_apply_second_to_y():
    from_lengths = Gau(dim=3, len_scale=[10.0, 5.0])
    # e_y = e_z = 5 / 10 = 0.5
    from_anis = Gau(dim=3, len_scale=10.0, anis=[0.5, 0.5])
    assert from_lengths.pykrige_anis_y == pytest.approx(
        from_anis.pykrige_anis_y
    )
    assert from_lengths.pykrige_anis_y != pytest.approx(1.0)


def test_ratio_independent_of_scale_variance_nugget_and_rotation():
    plain = Gau(dim=3, len_scale=1.0, anis=[0.5, 0.2])
    changed = Gau(
        dim=3,
        var=4.0,
        len_scale=250.0,
        nugget=0.3,
        anis=[0.5, 0.2],
        angles=[0.4, 0.2, 0.1],
    )
    # both have l_y / l_x = 0.5
    assert changed.pykrige_anis_y == pytest.approx(plain.pykrige_anis_y)


def test_latlon_disables_anisotropy():
    model = Gau(latlon=True, anis=[0.5, 0.2])
    # documented: anisotropy is disabled for latlon, so the ratio is 1
    assert model.pykrige_anis_y == pytest.approx(1.0)


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", because `nugget_bounds` already covers the nugget.

# NOT SETTLED: the docs do not define `pykrige_anis_y`; should it be e_y = l_y / l_x (as `anis` is defined) or its reciprocal l_x / l_y?
# NOT SETTLED: it is called a "3D" ratio; what should it return for a 1D or 2D model?
