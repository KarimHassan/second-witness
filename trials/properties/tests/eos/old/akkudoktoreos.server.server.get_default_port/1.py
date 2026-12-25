import pytest

from akkudoktoreos.server.server import get_default_port


def test_get_default_port_returns_int():
    # Signature states the return type is int; bool is excluded as it is not a port number.
    port = get_default_port()
    assert isinstance(port, int)
    assert not isinstance(port, bool)


def test_get_default_port_is_usable_port_number():
    # A port is a 16-bit number: 2**16 - 1 = 65535. Port 0 is reserved, so the minimum is 1.
    port = get_default_port()
    assert 1 <= port <= 2**16 - 1


def test_get_default_port_is_consistent_between_calls():
    # A default, with no inputs and unchanged surroundings, should not vary between calls.
    assert get_default_port() == get_default_port()


# NOT SETTLED: the documentation does not give the default port's value, so no specific number is tested; which port should EOS use by default?
