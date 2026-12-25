import uuid

import pytest

from backend.services.demo_quota import tokens_used


def _unused_ipv6():
    # Random address in the 2001:db8::/32 documentation range, so no prior usage is expected.
    h = uuid.uuid4().hex
    groups = [h[i:i + 4] for i in range(0, 24, 4)]
    return "2001:db8:" + ":".join(groups)


def test_unused_ip_has_consumed_no_tokens():
    # No consumption in the last 24h: sum of no usage = 0
    assert tokens_used(_unused_ipv6()) == 0


def test_result_is_an_int():
    # The signature states an int return; no usage = 0
    result = tokens_used(_unused_ipv6())
    assert isinstance(result, int)
    assert result == 0


@pytest.mark.parametrize("ip", ["192.0.2.17", "198.51.100.23", "203.0.113.41"])
def test_documentation_range_ipv4_has_no_usage(ip):
    # These reserved example addresses have made no requests here: 0 tokens
    assert tokens_used(ip) == 0


def test_querying_usage_does_not_consume_tokens():
    ip = _unused_ipv6()
    # Reading usage is not consumption: 0 + 0 + 0 = 0 on every call
    assert [tokens_used(ip) for _ in range(3)] == [0, 0, 0]


def test_querying_one_ip_does_not_add_usage_to_another():
    first = _unused_ipv6()
    second = _unused_ipv6()
    tokens_used(first)
    # The second IP has consumed nothing: 0
    assert tokens_used(second) == 0


# NOT SETTLED: "Tokens this IP has consumed" does not define which tokens count; are they input plus output, output only, or something else such as including cached or reserved tokens?
# NOT SETTLED: "this IP" does not define address identity; should different spellings of one IPv6 address, IPv4-mapped forms, or addresses in the same IPv6 /64 share one total?
