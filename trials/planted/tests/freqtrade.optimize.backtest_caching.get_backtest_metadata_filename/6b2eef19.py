from pathlib import Path

import pytest

from freqtrade.optimize.backtest_caching import get_backtest_metadata_filename


RESULT_FILES = [
    "backtest-result.json",
    "backtest-result-2024-01-31_12-00-00.json",
    "user_data/backtest_results/backtest-result.json",
    "/abs/user_data/backtest_results/backtest-result.zip",
]


@pytest.mark.parametrize("name", RESULT_FILES)
def test_returns_path_for_str_input(name):
    # Signature: a str input must yield a Path.
    assert isinstance(get_backtest_metadata_filename(name), Path)


@pytest.mark.parametrize("name", RESULT_FILES)
def test_returns_path_for_path_input(name):
    # Signature: a Path input must yield a Path.
    assert isinstance(get_backtest_metadata_filename(Path(name)), Path)


@pytest.mark.parametrize("name", RESULT_FILES)
def test_str_and_path_inputs_agree(name):
    # Both forms specify the same results file, so the metadata filename is the same.
    assert get_backtest_metadata_filename(name) == get_backtest_metadata_filename(Path(name))


@pytest.mark.parametrize("name", RESULT_FILES)
def test_metadata_file_is_not_the_results_file(name):
    # The metadata file is named "for" the results file, so it is a different file.
    assert get_backtest_metadata_filename(name).name != Path(name).name


def test_different_results_files_get_different_metadata_filenames():
    # Two distinct results files "run-a" and "run-b" each have their own metadata filename.
    first = get_backtest_metadata_filename("results/run-a.json")
    second = get_backtest_metadata_filename("results/run-b.json")
    assert first != second


# NOT SETTLED: The naming rule for the metadata file is not given, so no exact name is tested. How are its stem, marker and extension derived from the results filename?
# NOT SETTLED: The location of the returned Path is not given. Should it include the results file's parent directory, or be a bare filename?
