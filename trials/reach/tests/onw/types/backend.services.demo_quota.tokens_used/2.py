import uuid

import pytest

from backend.services.demo_quota import tokens_used


def _fresh_ipv6() -> str:
    # Random address in the 2001:db8::/32 documentation range, so no prior usage exists.
    h = uuid.uuid4().hex[:24]
    return "2001:db8:" + ":".join(h[i:i + 4] for i in range(0, 24, 4))


@pytest.mark.parametrize("make_ip", [_fresh_ipv6])
def test_unused_ip_has_consumed_zero_tokens(make_ip):
    # No consumption in the last 24h: sum of no usage = 0
    assert tokens_used(make_ip()) == 0


def test_result_is_an_int():
    result = tokens_used(_fresh_ipv6())
    # Signature states int; bool is not a token count
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_querying_usage_does_not_consume_tokens():
    ip = _fresh_ipv6()
    results = [tokens_used(ip) for _ in range(5)]
    # Reading consumption adds no consumption: 0 + 5 * 0 = 0
    assert results == [0, 0, 0, 0, 0]


def test_querying_one_ip_does_not_add_usage_to_another():
    first, second = _fresh_ipv6(), _fresh_ipv6()
    tokens_used(first)
    # second has consumed nothing: 0
    assert tokens_used(second) == 0
    # first has still consumed nothing: 0
    assert tokens_used(first) == 0


# NOT SETTLED: "tokens consumed" is not defined; do input, output, cached and reserved or failed-request tokens all count toward the total?
# NOT SETTLED: "this IP" is not defined for equivalent spellings; should compressed, expanded and IPv4-mapped IPv6 forms of one address share a total?
