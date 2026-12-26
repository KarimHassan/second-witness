import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Gauss(CovModel):
    """Minimal concrete model, needed to instantiate CovModel."""

    def cor(self, h):
        return np.exp(-(np.asarray(h, dtype=float) ** 2))


@pytest.mark.parametrize("len_scale", [0.1, 1.0, 25.0])
def test_isotropic_model_has_ratio_one(len_scale):
    model = Gauss(dim=2, len_scale=len_scale)
    # l_y = l_x = len_scale, so the ratio is len_scale / len_scale = 1
    assert model.pykrige_anis == pytest.approx(1.0)


def test_result_is_a_scalar():
    model = Gauss(dim=2, anis=0.5)
    assert np.ndim(model.pykrige_anis) == 0


@pytest.mark.parametrize("e_y", [0.2, 0.5, 2.0, 4.0])
def test_is_a_ratio_of_the_two_length_scales(e_y):
    model = Gauss(dim=2, len_scale=10.0, anis=e_y)
    result = model.pykrige_anis
    # l_x = 10 and l_y = 10 * e_y, so a ratio of the two is e_y or 1 / e_y.
    # The direction is not documented, so either one is accepted.
    assert result == pytest.approx(e_y) or result == pytest.approx(1 / e_y)


def test_len_scale_list_matches_anis_argument():
    from_list = Gauss(dim=2, len_scale=[10.0, 2.5])
    from_anis = Gauss(dim=2, len_scale=10.0, anis=0.25)
    # e_y = 2.5 / 10 = 0.25, so both describe the same model
    assert from_list.pykrige_anis == pytest.approx(from_anis.pykrige_anis)


def test_swapping_the_length_scales_inverts_the_ratio():
    first = Gauss(dim=2, len_scale=[8.0, 2.0])
    second = Gauss(dim=2, len_scale=[2.0, 8.0])
    # in either direction: (2 / 8) * (8 / 2) = 1
    assert first.pykrige_anis * second.pykrige_anis == pytest.approx(1.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"len_scale": 100.0},
        {"var": 7.0},
        {"nugget": 3.0},
        {"angles": 0.7},
        {"rescale": 5.0},
    ],
)
def test_ratio_does_not_depend_on_other_parameters(kwargs):
    reference = Gauss(dim=2, anis=0.5)
    changed = Gauss(dim=2, anis=0.5, **kwargs)
    # e_y = 0.5 in both; none of these parameters changes l_y / l_x
    assert changed.pykrige_anis == pytest.approx(reference.pykrige_anis)


def test_latlon_model_has_ratio_one():
    model = Gauss(latlon=True, anis=0.5)
    # latlon disables anisotropy, so e_y = 1 and the ratio is 1
    assert model.pykrige_anis == pytest.approx(1.0)


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", since `nugget_bounds` already covers the nugget.

# NOT SETTLED: "2D anisotropy ratio for pykrige" gives no formula, so should `pykrige_anis` return l_y / l_x (the class's `anis`) or l_x / l_y?
