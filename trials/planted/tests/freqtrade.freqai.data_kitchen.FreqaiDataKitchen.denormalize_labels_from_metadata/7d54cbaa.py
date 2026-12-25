import contextlib
import logging
import warnings

import pandas as pd
import pytest

from freqtrade.freqai.data_kitchen import FreqaiDataKitchen


# The documentation says only "Deprecation warning, migration assistance".
# It gives no formula for the returned DataFrame and does not say what state
# the object needs, so the returned values are NOT verified here.


@pytest.fixture
def kitchen(tmp_path):
    config = {
        "user_data_dir": tmp_path,
        "timerange": "20220101-20220201",
        "freqai": {
            "identifier": "test-model",
            "train_period_days": 28,
            "backtest_period_days": 7,
            "feature_parameters": {},
            "data_split_parameters": {},
        },
    }
    return FreqaiDataKitchen(config, live=True)


@pytest.mark.parametrize(
    "values",
    [
        [0.0, 0.5, 1.0],
        [-1.0, 0.0, 1.0],
    ],
)
def test_denormalize_labels_from_metadata_emits_deprecation_warning(kitchen, caplog, values):
    df = pd.DataFrame({"&-target": values})

    with caplog.at_level(logging.WARNING), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Later work may need trained-model state that the documentation does not
        # describe. Only the documented warning is under test.
        with contextlib.suppress(Exception):
            kitchen.denormalize_labels_from_metadata(df)

    messages = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    messages += [str(w.message) for w in caught]

    # "Deprecation warning, migration assistance": at least one warning must
    # mention deprecation or migration.
    assert any("deprecat" in m.lower() or "migrat" in m.lower() for m in messages)


# NOT SETTLED: the docstring gives no definition of the returned DataFrame, so should it hold inverse-transformed labels (using which stored statistics and formula) or the input unchanged?
# NOT SETTLED: "Deprecation warning" does not say whether the call logs or warns and then completes, or stops with an error, so is a caller meant to receive a DataFrame?
