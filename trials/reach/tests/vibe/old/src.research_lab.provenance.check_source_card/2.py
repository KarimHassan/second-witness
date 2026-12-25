import hashlib

import pytest

from src.research_lab.provenance import check_source_card

# The documentation does not give the card's file name, its format, how it
# declares files, or the digest algorithm. A valid source directory therefore
# cannot be built from it, and the success count is NOT tested here.
# These tests cover only rejection of a missing original backtest. They are
# not evidence that a valid card is verified or counted correctly.

# Arbitrary well-formed-looking digest that was not computed from any content.
UNMATCHED_DIGEST = "0" * 64


def test_nonexistent_source_directory_raises_value_error(tmp_path):
    with pytest.raises(ValueError):
        check_source_card(tmp_path / "does_not_exist", UNMATCHED_DIGEST)


def test_empty_source_directory_raises_value_error(tmp_path):
    with pytest.raises(ValueError):
        check_source_card(tmp_path, UNMATCHED_DIGEST)


def test_directory_with_only_unrelated_file_raises_value_error(tmp_path):
    (tmp_path / "unrelated_notes.txt").write_bytes(b"not a backtest card\n")

    with pytest.raises(ValueError):
        check_source_card(tmp_path, UNMATCHED_DIGEST)


def test_digest_of_unrelated_file_does_not_make_it_the_card(tmp_path):
    content = b"not a backtest card\n"
    (tmp_path / "unrelated_notes.txt").write_bytes(content)
    # SHA-256 is only a plausible choice of digest; rejection is expected under
    # any algorithm because this plain text is not a backtest card.
    digest = hashlib.sha256(content).hexdigest()

    with pytest.raises(ValueError):
        check_source_card(tmp_path, digest)


# NOT SETTLED: the card's file name, format and way of declaring files are not given, so what layout of the source directory counts as a valid original backtest?
# NOT SETTLED: the digest algorithm and encoding for the card and its declared files are not given, so how is `expected` computed and compared?
