import pytest

from freqtrade.plugins.pairlist.pairlist_helpers import expand_pairlist


AVAILABLE = ["ETH/BTC", "LTC/BTC", "ETH/USDT", "XRP/USDT", "NEO/ETH"]


def test_literal_pairs_that_are_available_are_returned():
    result = expand_pairlist(["ETH/BTC", "XRP/USDT"], AVAILABLE)
    # 2 requested, both available: 2 - 0 = 2 pairs
    assert sorted(result) == ["ETH/BTC", "XRP/USDT"]


def test_unavailable_literal_pair_is_filtered_by_default():
    result = expand_pairlist(["ETH/BTC", "DOGE/EUR"], AVAILABLE)
    # 2 requested - 1 unavailable (DOGE/EUR) = 1 pair
    assert result == ["ETH/BTC"]


def test_only_unavailable_pairs_gives_empty_list():
    result = expand_pairlist(["DOGE/EUR"], AVAILABLE)
    # 1 requested - 1 unavailable = 0 pairs
    assert result == []


def test_prefix_wildcard_matches_all_pairs_of_quote_currency():
    result = expand_pairlist([".*/BTC"], AVAILABLE)
    # BTC-quoted: ETH/BTC + LTC/BTC = 2 pairs
    assert sorted(result) == ["ETH/BTC", "LTC/BTC"]


def test_suffix_wildcard_matches_all_pairs_of_base_currency():
    result = expand_pairlist(["ETH/.*"], AVAILABLE)
    # ETH as base: ETH/BTC + ETH/USDT = 2 pairs (NEO/ETH has ETH as quote)
    assert sorted(result) == ["ETH/BTC", "ETH/USDT"]


def test_regex_alternation_is_applied():
    result = expand_pairlist(["(LTC|XRP)/.*"], AVAILABLE)
    # LTC/BTC (1) + XRP/USDT (1) = 2 pairs
    assert sorted(result) == ["LTC/BTC", "XRP/USDT"]


def test_multiple_disjoint_wildcards_are_combined():
    result = expand_pairlist([".*/BTC", ".*/USDT"], AVAILABLE)
    # 2 BTC-quoted + 2 USDT-quoted = 4 pairs
    assert sorted(result) == ["ETH/BTC", "ETH/USDT", "LTC/BTC", "XRP/USDT"]


def test_wildcard_and_literal_are_combined():
    result = expand_pairlist([".*/BTC", "NEO/ETH"], AVAILABLE)
    # 2 BTC-quoted + 1 literal = 3 pairs
    assert sorted(result) == ["ETH/BTC", "LTC/BTC", "NEO/ETH"]


def test_wildcard_without_matches_gives_empty_list():
    result = expand_pairlist([".*/EUR"], AVAILABLE)
    # EUR-quoted pairs available: 0
    assert result == []


def test_keep_invalid_true_still_returns_valid_matches():
    result = expand_pairlist([".*/BTC"], AVAILABLE, keep_invalid=True)
    # no invalid entry requested, so the 2 BTC-quoted pairs remain
    assert sorted(result) == ["ETH/BTC", "LTC/BTC"]


def test_invalid_wildcard_raises_value_error():
    # '*/BTC' is the documented example of an invalid wildcard
    with pytest.raises(ValueError):
        expand_pairlist(["*/BTC"], AVAILABLE)


# LOOKS WRONG: "keep_invalid: If sets to True, drops invalid pairs silently", I would expect True to keep invalid pairs (and False to drop them), because of the parameter's name and because the summary says unavailable pairs are implicitly filtered.

# NOT SETTLED: regex matching scope, should a pattern match the whole pair name or also part of it (e.g. does "BTC/USD" select "BTC/USDT")?
# NOT SETTLED: overlapping entries and ordering, should a pair matched by two entries appear once or twice, and in what order should results be returned?
