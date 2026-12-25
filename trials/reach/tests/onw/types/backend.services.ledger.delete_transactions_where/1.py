# Run only against a disposable ledger: if a guard is broken, these calls could delete rows.
# The documentation names no way to create transactions, accounts or categories, so
# deleted-row counts above zero, Starting Balance protection, rejected identities
# and link release are NOT covered by these tests.
import uuid

import pytest

from backend.services.ledger import delete_transactions_where


def _missing_ref():
    return "no-such-ref-" + uuid.uuid4().hex


def _assert_raises_named(name, **kwargs):
    with pytest.raises(Exception) as excinfo:
        delete_transactions_where(**kwargs)
    assert type(excinfo.value).__name__ == name


def test_no_filters_raises_missing_filter_error():
    _assert_raises_named("MissingFilterError")


def test_explicit_none_filters_raise_missing_filter_error():
    _assert_raises_named(
        "MissingFilterError",
        date_from=None,
        date_to=None,
        account_id=None,
        kind=None,
        category=None,
        batch_id=None,
    )


def test_meta_out_is_not_a_filter():
    _assert_raises_named("MissingFilterError", meta_out={})


def test_unresolvable_category_raises_validation_error():
    _assert_raises_named("ValidationError", category=_missing_ref())


def test_unresolvable_category_refuses_even_with_other_filters():
    _assert_raises_named(
        "ValidationError", category=_missing_ref(), batch_id=_missing_ref()
    )


def test_filters_are_keyword_only():
    with pytest.raises(TypeError):
        delete_transactions_where("1800-01-01")


def test_unknown_batch_id_deletes_nothing():
    result = delete_transactions_where(batch_id=_missing_ref())
    assert isinstance(result, int)
    assert result == 0  # no row belongs to a fresh random batch: 0 deleted


def test_unknown_account_id_deletes_nothing():
    result = delete_transactions_where(account_id=_missing_ref())
    assert isinstance(result, int)
    assert result == 0  # no row belongs to a fresh random account: 0 deleted


def test_combined_unknown_filters_delete_nothing():
    result = delete_transactions_where(
        account_id=_missing_ref(), batch_id=_missing_ref(), meta_out={}
    )
    assert result == 0  # 0 matching rows, so 0 deleted

# NOT SETTLED: the documentation does not define meta_out["released_links"]; is it a count or a collection of links, and is the key set when nothing is released?
