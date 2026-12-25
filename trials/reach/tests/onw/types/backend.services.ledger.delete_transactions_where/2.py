import uuid

import pytest

from backend.services.ledger import delete_transactions_where

# WARNING: this function is destructive. Run these tests only against a disposable
# ledger. If the missing-filter guard is broken, the no-filter tests would
# soft-delete transactions in whichever ledger is configured.
#
# The signature offers no way to create transactions, so these tests cover the
# refusals and the no-match cases. They do not verify positive delete counts,
# the Starting Balance exemption, rejected identities or link release.


def _unused_id():
    return f"test-nonexistent-{uuid.uuid4().hex}"


def test_no_filters_raises_missing_filter_error():
    with pytest.raises(Exception) as excinfo:
        delete_transactions_where()
    assert type(excinfo.value).__name__ == "MissingFilterError"


def test_explicit_none_filters_raise_missing_filter_error():
    with pytest.raises(Exception) as excinfo:
        delete_transactions_where(
            date_from=None,
            date_to=None,
            account_id=None,
            kind=None,
            category=None,
            batch_id=None,
        )
    assert type(excinfo.value).__name__ == "MissingFilterError"


def test_meta_out_is_not_a_filter():
    with pytest.raises(Exception) as excinfo:
        delete_transactions_where(meta_out={})
    assert type(excinfo.value).__name__ == "MissingFilterError"


def test_unresolvable_category_raises_validation_error():
    # The unused batch_id limits the damage if the category is wrongly ignored.
    with pytest.raises(Exception) as excinfo:
        delete_transactions_where(category=_unused_id(), batch_id=_unused_id())
    assert type(excinfo.value).__name__ == "ValidationError"


def test_unmatched_batch_id_returns_zero():
    result = delete_transactions_where(batch_id=_unused_id())
    assert isinstance(result, int)
    assert result == 0  # 0 matching rows - 0 spared rows = 0 deleted


def test_unmatched_account_id_returns_zero():
    result = delete_transactions_where(account_id=_unused_id())
    assert result == 0  # 0 rows in a nonexistent account = 0 deleted


def test_combined_filters_with_unmatched_batch_return_zero():
    result = delete_transactions_where(
        date_from="1900-01-01",
        date_to="2100-12-31",
        batch_id=_unused_id(),
    )
    assert result == 0  # any date matches AND 0 batch matches = 0 deleted


def test_no_match_reports_no_released_links():
    meta_out = {}
    result = delete_transactions_where(account_id=_unused_id(), meta_out=meta_out)
    assert result == 0  # 0 matching rows = 0 deleted
    assert not meta_out.get("released_links")  # 0 deleted rows = 0 released links


# LOOKS WRONG: "called with none, this would match (and wipe) every non-deleted transaction", I would expect "every non-deleted transaction except Starting Balance rows", because the guards say those rows are always spared.
# NOT SETTLED: The return type is int but the quantity is not defined. Is it the number of transactions newly soft-deleted, excluding spared Starting Balance rows and released links?
