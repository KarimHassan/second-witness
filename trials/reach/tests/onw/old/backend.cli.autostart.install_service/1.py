import builtins
import importlib
import io
import os
import shutil
import subprocess
from pathlib import Path

import pytest

import backend.cli.autostart as autostart_module
from backend.cli.autostart import install_service


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Redirect the home directory, stub external commands, refuse outside writes."""
    root = os.path.realpath(str(tmp_path))
    home = Path(root) / "home"
    home.mkdir()
    commands = []

    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local" / "share"))
    monkeypatch.setenv("APPDATA", str(home / "AppData" / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(home / "AppData" / "Local"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(home)

    def check(path):
        if isinstance(path, int):
            return
        full = os.path.realpath(os.fsdecode(path))
        if full != os.devnull and full != root and not full.startswith(root + os.sep):
            raise PermissionError("test sandbox refused a write to " + full)

    real_open = io.open
    real_os_open = os.open

    def safe_open(file, mode="r", *args, **kwargs):
        if set(mode) & set("wax+") and kwargs.get("opener") is None:
            check(file)
        return real_open(file, mode, *args, **kwargs)

    def safe_os_open(path, flags, *args, **kwargs):
        writing = flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
        if writing and kwargs.get("dir_fd") is None:
            check(path)
        return real_os_open(path, flags, *args, **kwargs)

    def guard(name, path_count):
        real = getattr(os, name)

        def wrapper(*args, **kwargs):
            if all(kwargs.get(k) is None for k in ("dir_fd", "src_dir_fd", "dst_dir_fd")):
                for path in args[:path_count]:
                    check(path)
            return real(*args, **kwargs)

        monkeypatch.setattr(os, name, wrapper)

    monkeypatch.setattr(builtins, "open", safe_open)
    monkeypatch.setattr(io, "open", safe_open)
    monkeypatch.setattr(os, "open", safe_os_open)
    for name in ("remove", "unlink", "mkdir", "rmdir", "chmod"):
        guard(name, 1)
    for name in ("rename", "replace"):
        guard(name, 2)

    def output(kwargs):
        text = any(kwargs.get(k) for k in ("text", "encoding", "universal_newlines"))
        return "" if text else b""

    def fake_run(args, *a, **kwargs):
        commands.append(str(args))
        return subprocess.CompletedProcess(args, 0, output(kwargs), output(kwargs))

    def fake_call(args, *a, **kwargs):
        commands.append(str(args))
        return 0

    def fake_check_output(args, *a, **kwargs):
        commands.append(str(args))
        return output(kwargs)

    class FakePopen:
        def __init__(self, args, *a, **kwargs):
            commands.append(str(args))
            self.args = args
            self.returncode = 0
            self.pid = 12345
            self._output = output(kwargs)
            self.stdin = None
            self.stdout = None
            self.stderr = None

        def communicate(self, *a, **k):
            return self._output, self._output

        def wait(self, *a, **k):
            return 0

        def poll(self):
            return 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_system(command):
        commands.append(command)
        return 0

    def fake_popen(command, *a, **k):
        commands.append(command)
        return io.StringIO("")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "call", fake_call)
    monkeypatch.setattr(subprocess, "check_call", fake_call)
    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setattr(os, "system", fake_system)
    monkeypatch.setattr(os, "popen", fake_popen)

    # Reload so that paths computed at import time point into the sandbox.
    module = importlib.reload(autostart_module)

    def scenario(*flags):
        """Install once per flag on a clean home; return (files, last commands, code)."""
        shutil.rmtree(home)
        home.mkdir()
        os.chdir(home)
        code = None
        for flag in flags:
            commands.clear()
            code = module.install_service(auto_upgrade=flag)
        files = {
            str(p.relative_to(home)): p.read_bytes()
            for p in home.rglob("*")
            if p.is_file() and p.suffix not in (".log", ".bak")
        }
        return files, list(commands), code

    return scenario


def test_install_service_is_callable():
    assert callable(install_service)


@pytest.mark.parametrize("flag", [False, True])
def test_returns_int(sandbox, flag):
    _, _, code = sandbox(flag)
    # Signature: -> int
    assert isinstance(code, int)


def test_default_is_auto_upgrade_false(sandbox):
    module = autostart_module
    explicit_files, explicit_commands, _ = sandbox(False)
    # Reuse the same clean home for the call without an argument.
    for relative in explicit_files:
        (Path.home() / relative).unlink()
    module.install_service()
    for relative, content in explicit_files.items():
        # Signature: auto_upgrade=False, so the default writes the same content.
        assert (Path.home() / relative).read_bytes() == content


def test_flag_changes_the_service(sandbox):
    off_files, off_commands, _ = sandbox(False)
    on_files, on_commands, _ = sandbox(True)
    # The service matches the flags, so different flags give a different service.
    assert (on_files, on_commands) != (off_files, off_commands)


@pytest.mark.parametrize("first,last", [(False, True), (True, False)])
def test_reinstall_matches_last_flags(sandbox, first, last):
    fresh_files, _, _ = sandbox(last)
    changed_files, _, _ = sandbox(first, last)
    if not fresh_files:
        pytest.skip("no service definition file observable on this platform")
    # Only the last flags count: (first, last) leaves the same files as (last).
    assert changed_files == fresh_files


@pytest.mark.parametrize("flag", [False, True])
def test_repeating_same_flags_keeps_same_service(sandbox, flag):
    once_files, _, _ = sandbox(flag)
    twice_files, _, _ = sandbox(flag, flag)
    if not once_files:
        pytest.skip("no service definition file observable on this platform")
    # Same last flags, so the same service.
    assert twice_files == once_files


# NOT SETTLED: the meaning of the returned int is not given; which value means success, and which values mean failure?
# NOT SETTLED: "the service then matches" could cover only the installed definition or also a running process; must an already running service be restarted?
