import pytest

from src.research_lab.provenance import check_source_card

# The documentation does not give the card's file name, its format or the digest
# algorithm, so no valid card can be built from it. The success count (the card
# itself plus each declared file) is therefore not tested. These tests cover only
# the documented ValueError for a missing, changed or malformed original.

# A placeholder that is not taken from any saved study.
UNMATCHED_DIGEST = "0" * 64


def test_nonexistent_source_directory_raises_value_error(tmp_path):
    source = tmp_path / "does_not_exist"
    # The directory is absent, so the original is missing: ValueError, no count.
    with pytest.raises(ValueError):
        check_source_card(source, UNMATCHED_DIGEST)


def test_empty_source_directory_raises_value_error(tmp_path):
    # There are 0 files, so there is no card: ValueError, no count.
    with pytest.raises(ValueError):
        check_source_card(tmp_path, UNMATCHED_DIGEST)


def test_directory_with_only_unrelated_file_raises_value_error(tmp_path):
    (tmp_path / "unrelated_notes.txt").write_text("not a backtest card\n")
    # There is 1 unrelated file and 0 cards with the saved digest: ValueError.
    with pytest.raises(ValueError):
        check_source_card(tmp_path, UNMATCHED_DIGEST)


# NOT SETTLED: the card's file name, format and way of declaring files are not given; what exact layout must a valid source directory have?
# NOT SETTLED: the digest algorithm and the bytes it covers are not given; how is `expected` computed from the original card?
