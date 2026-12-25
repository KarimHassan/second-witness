import uuid

from backend.services.demo_quota import tokens_used


# The documentation names no way to record consumption, so these tests cover
# only addresses with no usage. Summing and 24h expiry are not exercised.


def _unused_ip() -> str:
    # Random address in the 2001:db8::/32 documentation range.
    h = uuid.uuid4().hex
    groups = ":".join(h[i:i + 4] for i in range(0, 24, 4))
    return f"2001:db8:{groups}"


def test_unused_ip_has_consumed_zero_tokens():
    # No consumption in the last 24h: empty sum = 0
    assert tokens_used(_unused_ip()) == 0


def test_return_value_is_int():
    result = tokens_used(_unused_ip())
    # Signature states int
    assert isinstance(result, int)


def test_querying_usage_does_not_consume_tokens():
    ip = _unused_ip()
    first = tokens_used(ip)
    second = tokens_used(ip)
    # Nothing consumed between calls: 0 + 0 = 0
    assert first == 0
    assert second == 0


def test_several_unused_ips_each_report_zero():
    results = [tokens_used(_unused_ip()) for _ in range(5)]
    # Five addresses, each with no usage: 0 each
    assert results == [0, 0, 0, 0, 0]


# NOT SETTLED: "Tokens consumed" does not define what is counted; should it include input tokens, output tokens or both, and do tokens reserved for unfinished or failed requests count?
