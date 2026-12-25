import socket
import subprocess
from pathlib import Path

import pytest

from backend.cli.self_update import AutoUpgrader, Installer


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Block the network and child processes, so no upgrade can go through."""

    def refuse(*args, **kwargs):
        raise OSError("blocked by test")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)


def make_upgrader(exit_requests, service):
    installer = Installer(
        uv="/nonexistent/bin/uv",
        directory=Path("/nonexistent/install"),
    )
    return AutoUpgrader(
        installer=installer,
        request_exit=lambda: exit_requests.append(True),
        is_idle=lambda: True,
        service=service,
        first_check=0.01,
        interval=0.01,
        idle_poll=0.01,
    )


def run_attempt(upgrader, *args):
    # The documentation does not say whether a failed check returns or raises,
    # so None stands for "raised". Neither outcome may count as success.
    try:
        return upgrader.attempt(*args)
    except Exception:
        return None


@pytest.mark.parametrize("service", [False, True])
def test_impossible_upgrade_is_not_reported_as_success(service):
    exit_requests = []
    result = run_attempt(make_upgrader(exit_requests, service))
    assert result is False or result is None  # no upgrade went through, so never True


@pytest.mark.parametrize("service", [False, True])
def test_impossible_upgrade_does_not_request_exit(service):
    exit_requests = []
    run_attempt(make_upgrader(exit_requests, service))
    assert len(exit_requests) == 0  # 0 successful upgrades -> 0 exit requests


def test_repeated_failed_checks_never_request_exit():
    exit_requests = []
    upgrader = make_upgrader(exit_requests, service=False)
    results = [run_attempt(upgrader) for _ in range(3)]
    assert all(result is not True for result in results)  # 3 checks x 0 upgrades = 0 True
    assert len(exit_requests) == 0  # 3 checks x 0 exit requests = 0


def test_stage_callback_does_not_turn_failure_into_success():
    exit_requests = []
    stages = []
    result = run_attempt(make_upgrader(exit_requests, service=False), stages.append)
    assert result is not True  # no upgrade went through
    assert len(exit_requests) == 0  # 0 upgrades -> 0 exit requests
    assert all(isinstance(stage, str) for stage in stages)  # Callable[[str], None]


# Coverage limit: these tests check only the case where no upgrade can go through.
# The documented True result and its exit request are NOT tested, because the outline
# does not say how a release is found or installed. Passing these tests is therefore
# not evidence that a successful upgrade works.

# NOT SETTLED: a check that fails (no network, uv cannot run) could return False or raise; should attempt() always return False then?
# NOT SETTLED: if an upgrade installs while is_idle() is False, should attempt() wait for idle, request exit at once, or return False and defer the request?
