# Coverage is limited. The documentation states no exit code values, and it does not
# describe the Installer interface needed to reach an "upgrade installed" state.
# The terminal re-execution is therefore NOT tested here, and passing these tests
# does not show that exit_code is correct.
import os
import subprocess
from unittest.mock import MagicMock

import pytest

from backend.cli.self_update import AutoUpgrader


@pytest.fixture
def launches(monkeypatch):
    """Record and block any attempt to replace or start a process."""
    calls = []

    def recorder(name):
        def fake(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"unexpected process launch via {name}")

        return fake

    for name in dir(os):
        if name.startswith(("exec", "spawn", "posix_spawn")) and callable(getattr(os, name)):
            monkeypatch.setattr(os, name, recorder(f"os.{name}"))
    monkeypatch.setattr(os, "system", recorder("os.system"))
    monkeypatch.setattr(subprocess, "Popen", recorder("subprocess.Popen"))
    return calls


def make_service_upgrader():
    return AutoUpgrader(
        installer=MagicMock(),
        request_exit=MagicMock(),
        is_idle=lambda: True,
        service=True,
    )


def test_service_exit_code_is_an_int(launches):
    code = make_service_upgrader().exit_code()
    # Declared return type is int; no particular value is documented.
    assert isinstance(code, int)


def test_service_does_not_reexecute(launches):
    make_service_upgrader().exit_code()
    # Re-execution is documented for a terminal only: 0 launches as a service.
    assert launches == []


# NOT SETTLED: the returned code is not given for service or terminal mode, with or without an installed upgrade; which integer should each of these cases return?
# NOT SETTLED: "Re-executes in a terminal" does not say whether this also happens when no upgrade was installed; should an ordinary server stop in a terminal re-execute or just exit?
