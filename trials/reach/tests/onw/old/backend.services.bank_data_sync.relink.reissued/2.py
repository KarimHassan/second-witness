# Scope: these tests cover only the cases where nothing can be matched. They do NOT show that
# matching by amount, day, window or disappearance from the bank's list is correct.
# The documentation gives neither the row keys nor where existing bookings are stored,
# so a positive matching case cannot be built without guessing.

import pytest

from backend.services.bank_data_sync.relink import reissued


def test_no_rows_and_no_accounts_matches_nothing():
    # 0 rows listed, so 0 matches
    assert reissued("test-provider", [], {}, set()) == 0


def test_no_rows_for_an_account_read_whole_matches_nothing():
    # 1 account read, 0 rows listed under new ids, so 0 matches
    assert reissued("test-provider", [], {"account-1": "2026-01-01"}, set()) == 0


def test_no_rows_with_the_only_account_skipped_matches_nothing():
    # 1 account read - 1 skipped = 0 eligible accounts, and 0 rows, so 0 matches
    assert reissued("test-provider", [], {"account-1": "2026-01-01"}, {"account-1"}) == 0


# NOT SETTLED: the keys and value formats of each row (account, id, signed amount, day) are not given; what is the row schema?
# NOT SETTLED: the signature passes in no existing bookings; where are they read from, and how can a test set them up?
