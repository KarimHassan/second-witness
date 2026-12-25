import os
import subprocess
from unittest.mock import MagicMock

import pytest

from backend.cli.self_update import AutoUpgrader


class _ProcessLaunched(BaseException):
    """Raised instead of replacing or spawning a process during a test."""


@pytest.fixture
def launches(monkeypatch):
    calls = []

    def make_stub(name):
        def stub(*args, **kwargs):
            calls.append(name)
            raise _ProcessLaunched(name)

        return stub

    for name in dir(os):
        if name.startswith(("exec", "spawn", "posix_spawn")) or name in ("system", "_exit"):
            if callable(getattr(os, name)):
                monkeypatch.setattr(os, name, make_stub(name))
    monkeypatch.setattr(subprocess, "Popen", make_stub("Popen"))
    return calls


def _make_service_upgrader():
    return AutoUpgrader(
        installer=MagicMock(),
        request_exit=MagicMock(),
        is_idle=lambda: True,
        service=True,
    )


def test_exit_code_as_service_returns_an_int(launches):
    result = _make_service_upgrader().exit_code()

    # No arithmetic: the signature states that the result is an int.
    assert isinstance(result, int)


def test_exit_code_as_service_does_not_re_execute(launches):
    _make_service_upgrader().exit_code()

    # Re-execution is documented for a terminal, so a service launches 0 processes.
    assert launches == []


# NOT SETTLED: the exit status for a service is not given. Which integer should exit_code return after an installed upgrade, and which when nothing was installed?
# NOT SETTLED: "Re-executes in a terminal" states no precondition. Should a terminal run re-execute on every server stop or only after an installed upgrade, and what should be returned otherwise?
