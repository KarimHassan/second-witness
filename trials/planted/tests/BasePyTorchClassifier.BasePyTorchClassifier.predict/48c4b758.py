import numpy as np
import pandas as pd
import pytest
import torch
from types import SimpleNamespace

from BasePyTorchClassifier import BasePyTorchClassifier


LABEL = "&s-up_or_down"
FEATURES = ["%-a", "%-b"]


class _Convertor:
    def convert_x(self, df, device=None):
        return torch.tensor(np.asarray(df, dtype=np.float32), device=device)


class _Classifier(BasePyTorchClassifier):
    @property
    def data_convertor(self):
        return _Convertor()

    def fit(self, data_dictionary, dk, **kwargs):
        raise NotImplementedError


class _Pipeline:
    """Passes features through and reports the given outlier flags (1 = keep)."""

    def __init__(self, flags):
        self.flags = flags

    def transform(self, X, y=None, sample_weight=None, outlier_check=False):
        flags = np.ones(len(X), dtype=int) if self.flags is None else np.array(self.flags)
        return X, flags, None

    def __getitem__(self, key):
        return None


class _Kitchen:
    """In-memory stand-in for FreqaiDataKitchen."""

    def __init__(self, flags=None):
        self.feature_pipeline = _Pipeline(flags)
        self.label_list = [LABEL]
        self.training_features_list = list(FEATURES)
        self.data_dictionary = {}
        self.data = {}
        self.do_predict = np.array([])
        self.DI_values = np.array([])

    def find_features(self, df):
        self.training_features_list = [c for c in df.columns if "%" in c]

    def filter_features(self, unfiltered_df, training_feature_list, label_list=None,
                        training_filter=True):
        # Prediction filtering keeps every row, zero-fills NaNs and flags those rows with 0.
        df = unfiltered_df[training_feature_list].copy()
        bad = df.isnull().any(axis=1)
        self.data["filter_drop_index_prediction"] = bad
        self.do_predict = (~bad).to_numpy().astype(int)
        return df.fillna(0), pd.DataFrame()


def _make_classifier(class_names):
    clf = object.__new__(_Classifier)  # skip __init__, which needs a full bot config
    clf.device = "cpu"
    clf.init_class_names_to_index_mapping(class_names)
    # The network returns its two input features as the two class logits.
    clf.model = SimpleNamespace(
        model=torch.nn.Identity(),
        model_meta_data={"class_names": class_names},
    )
    return clf


def _frame(a, b):
    return pd.DataFrame({"close": np.arange(len(a), dtype=float), "%-a": a, "%-b": b})


def test_predicts_class_with_largest_logit():
    clf = _make_classifier(["down", "up"])
    df = _frame([3.0, -1.0, 0.5], [1.0, 2.0, 4.0])

    pred_df, _ = clf.predict(df, _Kitchen())

    # row 0: 3 > 1    -> index 0 = down
    # row 1: -1 < 2   -> index 1 = up
    # row 2: 0.5 < 4  -> index 1 = up
    assert list(pred_df[LABEL]) == ["down", "up", "up"]


def test_class_index_follows_declared_order():
    clf = _make_classifier(["up", "down"])
    df = _frame([3.0, -1.0], [1.0, 2.0])

    pred_df, _ = clf.predict(df, _Kitchen())

    # 3 > 1 -> index 0 = up; -1 < 2 -> index 1 = down
    assert list(pred_df[LABEL]) == ["up", "down"]


def test_one_prediction_and_flag_per_input_row():
    clf = _make_classifier(["down", "up"])
    df = _frame([1.0, 2.0, 3.0, 4.0], [0.0, 5.0, 0.0, 5.0])

    pred_df, do_predict = clf.predict(df, _Kitchen())

    assert isinstance(pred_df, pd.DataFrame)
    assert isinstance(do_predict, np.ndarray)
    assert len(pred_df) == 4  # 4 input rows
    assert len(do_predict) == 4  # 4 input rows


def test_clean_rows_are_all_flagged_one():
    clf = _make_classifier(["down", "up"])
    df = _frame([1.0, 2.0, 3.0], [3.0, 2.5, 1.0])

    _, do_predict = clf.predict(df, _Kitchen())

    # no NaNs and no outliers -> 1, 1, 1
    np.testing.assert_array_equal(do_predict, [1, 1, 1])


def test_uncertain_rows_are_flagged_zero():
    clf = _make_classifier(["down", "up"])
    df = _frame([1.0, 2.0, 3.0], [3.0, 2.5, 1.0])

    _, do_predict = clf.predict(df, _Kitchen(flags=[1, 0, 1]))

    # pipeline rejects only row 1 -> 1, 0, 1
    np.testing.assert_array_equal(do_predict, [1, 0, 1])


def test_nan_rows_are_flagged_zero():
    clf = _make_classifier(["down", "up"])
    df = _frame([1.0, np.nan, 3.0], [3.0, 2.5, 1.0])

    pred_df, do_predict = clf.predict(df, _Kitchen())

    assert len(pred_df) == 3  # 3 input rows
    # NaN only in row 1 -> 1, 0, 1
    np.testing.assert_array_equal(do_predict, [1, 0, 1])


def test_nan_and_uncertain_rows_are_both_flagged_zero():
    clf = _make_classifier(["down", "up"])
    df = _frame([np.nan, 2.0, 3.0], [3.0, 2.5, 1.0])

    _, do_predict = clf.predict(df, _Kitchen(flags=[1, 0, 1]))

    # NaN flags (0, 1, 1) AND outlier flags (1, 0, 1) -> 0, 0, 1
    np.testing.assert_array_equal(do_predict, [0, 0, 1])


def test_missing_class_names_raises_value_error():
    clf = _make_classifier(["down", "up"])
    clf.model.model_meta_data = {}
    df = _frame([1.0], [2.0])

    with pytest.raises(ValueError):
        clf.predict(df, _Kitchen())


# NOT SETTLED: "dataframe containing the predictions" does not define its columns; should it hold only the predicted label, or also a probability column for each class?
