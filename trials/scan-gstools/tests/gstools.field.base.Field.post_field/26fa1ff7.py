import numpy as np
import pytest

from gstools.field.base import Field
from gstools.normalizer import LogNormal

X = np.array([0.0, 1.0, 2.0])
Y = np.array([10.0, 20.0, 30.0])
RAW = np.array([1.0, -2.0, 0.5])


def make_field(**kwargs):
    fld = Field(dim=2, **kwargs)
    fld.set_pos([X, Y], "unstructured")
    return fld


def test_no_mean_normalizer_trend_leaves_values_unchanged():
    out = make_field().post_field(RAW.copy())
    # nothing to apply: [1, -2, 0.5]
    np.testing.assert_allclose(out, [1.0, -2.0, 0.5])


def test_constant_mean_is_added():
    out = make_field(mean=5.0).post_field(RAW.copy())
    # [1+5, -2+5, 0.5+5]
    np.testing.assert_allclose(out, [6.0, 3.0, 5.5])


def test_constant_trend_is_added():
    out = make_field(trend=-3.0).post_field(RAW.copy())
    # [1-3, -2-3, 0.5-3]
    np.testing.assert_allclose(out, [-2.0, -5.0, -2.5])


def test_mean_and_trend_both_added():
    out = make_field(mean=5.0, trend=2.0).post_field(RAW.copy())
    # [1+5+2, -2+5+2, 0.5+5+2]
    np.testing.assert_allclose(out, [8.0, 5.0, 7.5])


def test_callable_mean_evaluated_at_positions():
    fld = make_field(mean=lambda x, y: 2 * x + y)
    out = fld.post_field(RAW.copy())
    # mean = [0+10, 2+20, 4+30] = [10, 22, 34]; plus raw
    np.testing.assert_allclose(out, [11.0, 20.0, 34.5])


def test_callable_trend_evaluated_at_positions():
    fld = make_field(trend=lambda x, y: x * y)
    out = fld.post_field(RAW.copy())
    # trend = [0*10, 1*20, 2*30] = [0, 20, 60]; plus raw
    np.testing.assert_allclose(out, [1.0, 18.0, 60.5])


def test_normalizer_denormalizes_field():
    fld = make_field(normalizer=LogNormal())
    out = fld.post_field(np.array([0.0, np.log(2.0), np.log(5.0)]))
    # exp([0, ln2, ln5]) = [1, 2, 5]
    np.testing.assert_allclose(out, [1.0, 2.0, 5.0])


def test_mean_before_denormalization_trend_after():
    fld = make_field(mean=np.log(3.0), normalizer=LogNormal(), trend=10.0)
    out = fld.post_field(np.array([0.0, np.log(2.0), np.log(4.0)]))
    # exp(raw + ln3) + 10 = [3+10, 6+10, 12+10]
    np.testing.assert_allclose(out, [13.0, 16.0, 22.0])


def test_structured_mesh_with_callable_trend():
    fld = Field(dim=2)
    fld.set_pos([[0.0, 1.0], [10.0, 20.0, 30.0]], "structured")
    out = fld.post_field(np.zeros((2, 3)))
    assert np.shape(out) == (2, 3)
    fld_t = Field(dim=2, trend=lambda x, y: 100 * x + y)
    fld_t.set_pos([[0.0, 1.0], [10.0, 20.0, 30.0]], "structured")
    out_t = fld_t.post_field(np.ones((2, 3)))
    # 1 + 100*x_i + y_j
    # x=0: [11, 21, 31]; x=1: [111, 121, 131]
    np.testing.assert_allclose(out_t, [[11, 21, 31], [111, 121, 131]])


def test_process_false_returns_raw_values():
    fld = make_field(mean=5.0, normalizer=LogNormal(), trend=2.0)
    out = fld.post_field(RAW.copy(), process=False)
    # no processing: [1, -2, 0.5]
    np.testing.assert_allclose(out, [1.0, -2.0, 0.5])
    np.testing.assert_allclose(fld.field, [1.0, -2.0, 0.5])


def test_default_name_stores_processed_values():
    fld = make_field(mean=5.0)
    out = fld.post_field(RAW.copy())
    assert "field" in fld.field_names
    # raw + 5 = [6, 3, 5.5]
    np.testing.assert_allclose(fld.field, [6.0, 3.0, 5.5])
    np.testing.assert_allclose(out, [6.0, 3.0, 5.5])


def test_custom_name_stores_under_that_name():
    fld = make_field(trend=1.0)
    fld.post_field(RAW.copy(), name="other")
    assert "other" in fld.field_names
    assert "field" not in fld.field_names
    # raw + 1 = [2, -1, 1.5]
    np.testing.assert_allclose(fld.other, [2.0, -1.0, 1.5])


@pytest.mark.parametrize("process", [True, False])
def test_save_false_does_not_store(process):
    fld = make_field(mean=5.0)
    out = fld.post_field(RAW.copy(), name="temp", process=process, save=False)
    assert "temp" not in fld.field_names
    # processed: raw + 5; unprocessed: raw
    expected = [6.0, 3.0, 5.5] if process else [1.0, -2.0, 0.5]
    np.testing.assert_allclose(out, expected)


# NOT SETTLED: how a constant or callable mean/trend applies to a "vector" field, should it be added to every component, to one direction only, or be given per component?
