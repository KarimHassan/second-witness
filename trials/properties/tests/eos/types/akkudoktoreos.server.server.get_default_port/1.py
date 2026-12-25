import pytest

from akkudoktoreos.server.server import get_default_port


def test_get_default_port_returns_int():
    port = get_default_port()
    # Signature states "-> int"; bool is excluded since it is not a port number.
    assert isinstance(port, int)
    assert not isinstance(port, bool)


def test_get_default_port_is_usable_port_number():
    port = get_default_port()
    # TCP/UDP ports are 16-bit: 2**16 - 1 = 65535. Port 0 is reserved, so the minimum is 1.
    assert 1 <= port <= 65535


def test_get_default_port_is_stable_between_calls():
    # A "default" is expected to be the same on repeated calls in an unchanged environment.
    first = get_default_port()
    second = get_default_port()
    assert first == second


# NOT SETTLED: The documentation gives no numeric value for the default port. Which port number should EOS use by default?
