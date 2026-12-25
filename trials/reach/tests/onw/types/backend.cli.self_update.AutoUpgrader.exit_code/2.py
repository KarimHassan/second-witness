import os
import subprocess
from pathlib import Path

import pytest

from backend.cli.self_update import AutoUpgrader, Installer


class ProcessReplaced(BaseException):
    """Raised in place of starting a new process, so the test run is never replaced."""


@pytest.fixture
def launches(monkeypatch):
    calls = []

    def fake_launch(*args, **kwargs):
        calls.append((args, kwargs))
        raise ProcessReplaced

    for name in (
        "execl", "execle", "execlp", "execlpe",
        "execv", "execve", "execvp", "execvpe",
    ):
        monkeypatch.setattr(os, name, fake_launch)
    monkeypatch.setattr(subprocess, "Popen", fake_launch)
    return calls


def make_upgrader(exit_requests):
    return AutoUpgrader(
        installer=Installer(uv="uv", directory=Path("nonexistent-install-dir")),
        request_exit=lambda: exit_requests.append(True),
        is_idle=lambda: True,
        service=True,
    )


def test_exit_code_as_service_returns_int_without_reexecuting(launches):
    result = make_upgrader([]).exit_code()

    assert isinstance(result, int)
    # A service is not a terminal, so there are 0 re-executions.
    assert len(launches) == 0


def test_exit_code_as_service_is_a_valid_process_status(launches):
    result = make_upgrader([]).exit_code()

    # A portable exit status is one unsigned byte: 0 to 2**8 - 1 = 255.
    assert 0 <= result <= 255


def test_exit_code_as_service_does_not_request_another_exit(launches):
    exit_requests = []

    make_upgrader(exit_requests).exit_code()

    # The server has already stopped, so there are 0 further exit requests.
    assert len(exit_requests) == 0


# NOT SETTLED: The exit status values are not given, nor whether a stop with no installed upgrade differs from one after an upgrade; which status should a service return in each case, and does a terminal re-execute only after an upgrade?
