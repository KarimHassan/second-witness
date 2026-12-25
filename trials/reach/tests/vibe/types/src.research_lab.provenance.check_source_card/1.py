import pytest

from src.research_lab.provenance import check_source_card

# An arbitrary saved digest. No test depends on the digest algorithm,
# because every case below has no original backtest to match it.
SAVED_DIGEST = "0" * 64


def test_nonexistent_source_directory_raises_value_error(tmp_path):
    source = tmp_path / "does_not_exist"
    # No directory, so the original backtest is missing -> ValueError
    with pytest.raises(ValueError):
        check_source_card(source, SAVED_DIGEST)


def test_empty_source_directory_raises_value_error(tmp_path):
    # 0 files in the directory, so there is no card -> ValueError
    with pytest.raises(ValueError):
        check_source_card(tmp_path, SAVED_DIGEST)


def test_missing_backtest_does_not_create_files(tmp_path):
    with pytest.raises(ValueError):
        check_source_card(tmp_path, SAVED_DIGEST)
    # Verification of an empty directory: 0 entries before, 0 expected after
    assert list(tmp_path.iterdir()) == []


# NOT SETTLED: the card's filename, format and way of declaring files are not given, so the returned count and the changed or malformed cases are untested; what is the card's schema?
# NOT SETTLED: the card digest's algorithm and input (raw bytes or canonical content) are not given, so no matching digest can be built; how is `expected` computed?
