import uuid

import pytest

from backend.services.demo_quota import tokens_used

# Coverage limit: the documentation names no way to record consumption or to
# control the clock. These tests cover only IPs with no usage. They do not
# check the summing of tokens or the 24h window.


def _unused_ipv6():
    # 2001:db8::/32 is reserved for documentation; 96 random bits make reuse unlikely.
    h = uuid.uuid4().hex[:24]
    groups = [h[i:i + 4] for i in range(0, 24, 4)]
    return "2001:db8:" + ":".join(groups)


def test_unused_ip_has_consumed_no_tokens():
    # no consumption in the last 24h -> empty sum = 0
    assert tokens_used(_unused_ipv6()) == 0


def test_result_is_an_integer():
    result = tokens_used(_unused_ipv6())
    # signature declares int; value for no consumption = 0
    assert isinstance(result, int)
    assert result == 0


def test_querying_usage_does_not_consume_tokens():
    ip = _unused_ipv6()
    results = [tokens_used(ip) for _ in range(5)]
    # five reads, no consumption: 0 + 0 + 0 + 0 + 0 = 0 after each read
    assert results == [0, 0, 0, 0, 0]


@pytest.mark.parametrize("count", [3])
def test_distinct_unused_ips_each_report_zero(count):
    ips = [_unused_ipv6() for _ in range(count)]
    # each IP has no consumption -> 0 for each of the 3
    assert [tokens_used(ip) for ip in ips] == [0, 0, 0]


# NOT SETTLED: "tokens consumed" is not defined; should it count input and output tokens together (including cached ones), or only one kind?
