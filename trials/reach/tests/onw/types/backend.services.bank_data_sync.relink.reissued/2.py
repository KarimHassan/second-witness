import pytest

from backend.services.bank_data_sync.relink import reissued

# Coverage is limited to calls with no listed rows. The documentation does not
# give the row keys or how existing bookings are stored and looked up, so these
# tests do NOT verify matching by amount, day, window, "no longer listed" or
# skipped accounts. Passing them is not evidence that matching is correct.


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
    result = reissued("example-provider", [], read, skip)

    # 0 listed rows, so 0 rows can be attached to a booking: expected 0
    assert result == 0
    assert isinstance(result, int)


# NOT SETTLED: the row and booking data are undefined, so which keys hold the id, account, signed amount and date, and where are existing bookings read from and updated?
# NOT SETTLED: when several new-id rows and unlisted bookings share an account, amount and day, are they paired one-to-one, or left unmatched as ambiguous?
