import pytest

from freqtrade.exchange.exchange_utils import list_available_exchanges


def _entries(all_exchanges):
    result = list_available_exchanges(all_exchanges)
    # Guard so that the per-entry checks cannot pass without checking anything.
    assert len(result) > 0
    return result


@pytest.mark.parametrize("all_exchanges", [True, False])
def test_returns_a_list(all_exchanges):
    assert isinstance(list_available_exchanges(all_exchanges), list)


@pytest.mark.parametrize("all_exchanges", [True, False])
def test_each_entry_is_a_tuple(all_exchanges):
    for entry in _entries(all_exchanges):
        assert isinstance(entry, tuple)


@pytest.mark.parametrize("all_exchanges", [True, False])
def test_each_tuple_has_three_fields(all_exchanges):
    for entry in _entries(all_exchanges):
        # exchangename + valid + reason = 1 + 1 + 1 = 3
        assert len(entry) == 3


@pytest.mark.parametrize("all_exchanges", [True, False])
def test_first_field_is_an_exchange_name(all_exchanges):
    for entry in _entries(all_exchanges):
        assert isinstance(entry, tuple)
        # field 1 of (exchangename, valid, reason) is at index 0
        name = entry[0]
        assert isinstance(name, str)
        assert name != ""


@pytest.mark.parametrize("all_exchanges", [True, False])
def test_second_field_is_the_validity_flag(all_exchanges):
    for entry in _entries(all_exchanges):
        assert isinstance(entry, tuple)
        # field 2 of (exchangename, valid, reason) is at index 1
        assert isinstance(entry[1], bool)


# LOOKS WRONG: the docstring says each item is a tuple, but the annotation names `ValidExchangesType`, and I would expect the two to describe the same shape explicitly; that name may denote a dict-like record, which would make the docstring stale.
# NOT SETTLED: the meaning of `all_exchanges` is not described; which exchanges are included when it is True, and which when it is False?
# NOT SETTLED: the content of `reason` for a valid exchange is not described; should it be an empty string, None, or an explanatory note?
