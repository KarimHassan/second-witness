import uuid

import pytest

from backend.services import ledger


def _unique(prefix):
    # A fresh random value that no stored row can carry.
    return f"{prefix}-{uuid.uuid4().hex}"


@pytest.fixture
def store_calls(monkeypatch):
    # Replace the destructive store sweep, so a broken guard cannot delete data.
    # The documentation names it `transactions.bulk_delete_where`.
    # If it cannot be patched, the test errors before the function is called.
    calls = []

    def tripwire(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("store sweep reached despite a guard")

    monkeypatch.setattr(ledger.transactions, "bulk_delete_where", tripwire)
    return calls


def _assert_refused(error_name, store_calls, **kwargs):
    with pytest.raises(Exception) as excinfo:
        ledger.delete_transactions_where(**kwargs)
    assert error_name in [cls.__name__ for cls in type(excinfo.value).__mro__]
    assert len(store_calls) == 0  # refused calls sweep 0 times


def test_no_filters_raises_missing_filter_error(store_calls):
    _assert_refused("MissingFilterError", store_calls)


def test_all_filters_explicitly_none_raises_missing_filter_error(store_calls):
    _assert_refused(
        "MissingFilterError",
        store_calls,
        date_from=None,
        date_to=None,
        account_id=None,
        kind=None,
        category=None,
        batch_id=None,
    )


def test_meta_out_is_not_a_filter(store_calls):
    _assert_refused("MissingFilterError", store_calls, meta_out={})


def test_unresolvable_category_raises_validation_error(store_calls):
    _assert_refused("ValidationError", store_calls, category=_unique("no-such-category"))


def test_unresolvable_category_is_refused_even_with_other_filters(store_calls):
    _assert_refused(
        "ValidationError",
        store_calls,
        category=_unique("no-such-category"),
        batch_id=_unique("no-such-batch"),
        account_id=_unique("no-such-account"),
    )


def test_unknown_batch_id_deletes_nothing():
    result = ledger.delete_transactions_where(batch_id=_unique("no-such-batch"))
    assert isinstance(result, int)
    assert result == 0  # 0 rows carry a fresh random batch id


def test_combined_filters_matching_no_row_return_zero():
    result = ledger.delete_transactions_where(
        date_from="1900-01-01",
        date_to="1900-01-02",
        account_id=_unique("no-such-account"),
        batch_id=_unique("no-such-batch"),
    )
    assert result == 0  # 0 rows satisfy the random batch id, so 0 satisfy all filters


def test_repeating_a_no_match_delete_still_returns_zero():
    batch_id = _unique("no-such-batch")
    first = ledger.delete_transactions_where(batch_id=batch_id)
    second = ledger.delete_transactions_where(batch_id=batch_id)
    assert (first, second) == (0, 0)  # 0 matching rows on each call


# NOT SETTLED: batch_id combined with other filters, such as a date range or category, could be a partial rollback or an ordinary rejection; should identities be remembered and links released then?
# NOT SETTLED: the content of meta_out["released_links"] is undefined; is it a count or a list, and is the key set when nothing is released?
