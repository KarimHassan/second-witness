import pytest

from akkudoktoreos.server.server import get_default_port


def test_get_default_port_returns_int():
    port = get_default_port()
    # Signature states "-> int"; bool is excluded because it is not a port number.
    assert isinstance(port, int)
    assert not isinstance(port, bool)


def test_get_default_port_is_valid_port_number():
    port = get_default_port()
    # A port is a 16-bit number: 2**16 - 1 = 65535. Port 0 is reserved, so the minimum is 1.
    assert 1 <= port <= 65535


def test_get_default_port_is_stable_between_calls():
    # A default is one fixed value, so two calls under the same conditions must agree.
    assert get_default_port() == get_default_port()


# NOT SETTLED: the documentation gives no port number, so the exact return value is untested; which port is the EOS default?
