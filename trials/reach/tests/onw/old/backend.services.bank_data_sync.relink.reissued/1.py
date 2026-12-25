# Only the zero-match cases with no rows are tested. The documentation does not give
# the row keys or where bookings are stored, so a positive match cannot be set up
# without guessing. These tests do not show that the matching itself is correct.
import pytest

from backend.services.bank_data_sync.relink import reissued


@pytest.mark.parametrize(
    "read, skip",
    [
        ({}, set()),
        ({"account-a": "2026-01-01"}, set()),
        ({"account-a": "2026-01-01"}, {"account-a"}),
        ({"account-a": "2026-01-01", "account-b": "2026-02-01"}, {"account-b"}),
    ],
)
def test_no_listed_rows_matches_nothing(read, skip):
    rows = []
    result = reissued("provider-x", rows, read, skip)
    # 0 listed rows, so 0 rows can be attached: matched = 0
    assert result == 0
    assert isinstance(result, int)
    assert rows == []


def test_inputs_selecting_accounts_are_not_modified():
    read = {"account-a": "2026-01-01"}
    skip = {"account-a"}
    # 0 listed rows: matched = 0
    assert reissued("provider-x", [], read, skip) == 0
    assert read == {"account-a": "2026-01-01"}
    assert skip == {"account-a"}


# NOT SETTLED: the row keys and the source of existing bookings are not given; which fields hold the account, new id, signed amount and day, and where are bookings read from and updated?
# NOT SETTLED: several rows or bookings can share an account, signed amount and day; are they paired one to one, or left unmatched as ambiguous, and in what order?
