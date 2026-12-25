import pytest

from backend.services.bank_data_sync.relink import reissued


@pytest.mark.parametrize(
    "read, skip",
    [
        ({"acc-1": "2026-01-01"}, set()),
        ({"acc-1": "2026-01-01", "acc-2": "2026-02-01"}, set()),
        ({"acc-1": "2026-01-01"}, {"acc-1"}),
        ({}, set()),
    ],
)
def test_no_rows_means_nothing_is_matched(read, skip):
    result = reissued("test-provider", [], read, skip)

    # 0 rows listed under a new id, so 0 rows can be attached: matches = 0
    assert result == 0
    assert isinstance(result, int)


# NOT SETTLED: the documentation gives neither the keys of a row nor where existing bookings are held, so matching, window and skip behaviour with real rows is untested here; what are the row schema and booking store?
# NOT SETTLED: when several rows or vanished bookings share an account, signed amount and day, which pairs with which, and can one booking be matched only once?
