import pytest

from src.research_lab.provenance import check_source_card

# The documentation does not give the card's filename, its format, how it
# declares files, or the digest algorithm. A valid card therefore cannot be
# built without guessing, so the returned count is not tested here.
# These tests cover only the documented "missing original backtest" failure.

# An arbitrary, well-formed-looking digest. No card exists to match it.
SOME_DIGEST = "0" * 64


def test_nonexistent_source_directory_raises_value_error(tmp_path):
    source = tmp_path / "does_not_exist"

    with pytest.raises(ValueError):
        check_source_card(source, SOME_DIGEST)


def test_empty_source_directory_raises_value_error(tmp_path):
    # The directory holds no card, so the original backtest is missing.
    with pytest.raises(ValueError):
        check_source_card(tmp_path, SOME_DIGEST)


def test_directory_with_only_unrelated_file_raises_value_error(tmp_path):
    (tmp_path / "unrelated_notes_8f3a.tmp").write_bytes(b"not a backtest card\n")

    with pytest.raises(ValueError):
        check_source_card(tmp_path, SOME_DIGEST)


# NOT SETTLED: the card's filename, format and way of declaring files are not given, so no valid input can be built; what exact layout must `source` have, and does the returned count include repeated declarations?
# NOT SETTLED: the digest algorithm and the bytes it covers are not given; how is `expected` computed from the original card, and how are declared files checked for changes?
