# These tests check only the function's interface. They do NOT show that it
# installs a service correctly, or that the service matches the flags last typed.
# The function is never called: a real call could install or replace a service on
# this machine, and the documentation names no safe way to isolate or observe it.

import inspect

from backend.cli.autostart import install_service


def test_install_service_is_callable():
    assert callable(install_service)


def test_install_service_takes_only_auto_upgrade():
    parameters = inspect.signature(install_service).parameters
    # Documented signature: one parameter, auto_upgrade.
    assert list(parameters) == ["auto_upgrade"]


def test_auto_upgrade_defaults_to_false():
    parameter = inspect.signature(install_service).parameters["auto_upgrade"]
    # Documented default: False, so omitting the flag does not request upgrades.
    assert parameter.default is False


def test_install_service_is_annotated_to_return_int():
    annotation = inspect.signature(install_service).return_annotation
    # Documented return type: int (a string if annotations are postponed).
    assert annotation in (int, "int")


# NOT SETTLED: the return value is only typed as int; which value means success, and which values report failure?
# NOT SETTLED: "the service then matches the flags last typed" names no observable result; where is the service recorded, and should a call with auto_upgrade=False turn off upgrades in an existing or running service?
