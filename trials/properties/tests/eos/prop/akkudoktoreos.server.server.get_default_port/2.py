from akkudoktoreos.server.server import get_default_port


def test_default_port_is_an_integer():
    # The signature declares an int. bool is excluded because it is not a port number.
    port = get_default_port()
    assert isinstance(port, int)
    assert not isinstance(port, bool)


def test_default_port_is_a_usable_port_number():
    # TCP/UDP port numbers are 16 bit: the highest is 2**16 - 1 = 65535.
    # Port 0 is reserved, so the lowest usable fixed port is 1.
    port = get_default_port()
    assert 1 <= port <= 65535


def test_default_port_is_stable_between_calls():
    # A default with no inputs should not change between calls in an unchanged environment.
    assert get_default_port() == get_default_port()


# NOT SETTLED: the documentation does not state the default port number, so its exact value is not tested; which port should EOS use by default, and can configuration or environment variables override it?
