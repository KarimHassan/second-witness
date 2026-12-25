# These tests check only the declared interface. They never call install_service,
# so they are NOT evidence that it installs a service or that the service matches
# the flags last typed. A call could change the real machine's autostart setup,
# and the documentation does not say what to isolate or inspect.
import inspect

from backend.cli.autostart import install_service


def test_install_service_is_callable():
    assert callable(install_service)


def test_auto_upgrade_is_the_only_parameter():
    # Signature: (auto_upgrade: bool=False), so exactly one name
    parameters = inspect.signature(install_service).parameters
    assert list(parameters) == ["auto_upgrade"]


def test_auto_upgrade_defaults_to_false():
    # Signature: auto_upgrade: bool=False
    parameter = inspect.signature(install_service).parameters["auto_upgrade"]
    assert parameter.default is False


def test_auto_upgrade_is_annotated_bool():
    # The annotation may be the type or its string form (postponed annotations)
    parameter = inspect.signature(install_service).parameters["auto_upgrade"]
    assert parameter.annotation in (bool, "bool")


def test_return_is_annotated_int():
    # Signature: -> int
    annotation = inspect.signature(install_service).return_annotation
    assert annotation in (int, "int")


# NOT SETTLED: the meaning of the returned int is not stated; which value signals success, and which values signal failure?
# NOT SETTLED: "the service then matches the flags last typed" names no observable result; where is the service definition written, which commands register it, and how does auto_upgrade appear in it?
