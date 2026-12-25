import numpy as np

from akkudoktoreos.server.server import get_default_port


def test_default_port_is_integer():
    # The signature declares an int return; bool is an int subclass but is not a port number.
    port = get_default_port()
    assert isinstance(port, (int, np.integer))
    assert not isinstance(port, bool)


def test_default_port_is_within_valid_range():
    # Holds for any choice of port: TCP ports are 16-bit, so the maximum is 2**16 - 1 = 65535.
    # Port 0 is reserved and does not name a fixed listening port, so the minimum is 1.
    port = get_default_port()
    assert 1 <= port <= 2**16 - 1


def test_default_port_is_stable_between_calls():
    # A "default" with no inputs should be the same on repeated calls in an unchanged process.
    assert get_default_port() == get_default_port()


# NOT SETTLED: the documentation gives no port number, so these tests cannot confirm the value itself; which port should EOS use by default?
