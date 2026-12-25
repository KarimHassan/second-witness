# These tests check only the declared interface. They never call install_service,
# so they are NOT evidence that it installs or updates a service correctly.
# A real call could register or replace an autostart service on this machine, and
# the documentation does not say what to isolate or what result to expect.

import inspect

from backend.cli.autostart import install_service


def test_install_service_takes_only_auto_upgrade():
    # Documented signature: exactly one parameter, auto_upgrade.
    parameters = inspect.signature(install_service).parameters
    assert list(parameters) == ["auto_upgrade"]


def test_auto_upgrade_defaults_to_false():
    # Documented default: auto_upgrade=False.
    parameter = inspect.signature(install_service).parameters["auto_upgrade"]
    assert parameter.default is False


def test_annotations_match_documented_signature():
    # Documented: auto_upgrade is a bool and the result is an int.
    # String forms cover postponed evaluation of annotations.
    signature = inspect.signature(install_service)
    assert signature.parameters["auto_upgrade"].annotation in (bool, "bool")
    assert signature.return_annotation in (int, "int")


# NOT SETTLED: the meaning of the returned int is not given; is it an exit status with 0 for success, and which values signal failure?
# NOT SETTLED: "matches the flags last typed" names no observable result; where are the flags recorded, and does a later call with auto_upgrade=False turn off a previously installed auto-upgrade?
