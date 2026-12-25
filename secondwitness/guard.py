"""A pytest plugin that keeps tests written by a model from doing harm by accident.

Loaded with `-p`, before the code under test. While it is on, the process cannot open a
connection, start another program, or write, move or delete anything outside the
temporary folder named in SECONDWITNESS_ROOM. Reading is allowed.

It sees what goes through Python. A library written in C can get around it, so this
stops accidents, not an attacker. On macOS `box` adds the system's own sandbox, which
holds for C code and for other programs as well.
"""

import os
import subprocess
import sys

ROOM = os.path.realpath(os.environ.get("SECONDWITNESS_ROOM") or os.devnull)
BLOCKED = {}                 # {test, or "" while loading: [what was stopped]}
_NOW = [""]

WRITES = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
# event: the places of (path, dir_fd) in its arguments
CHANGES = {"os.remove": [(0, 1)], "os.rmdir": [(0, 1)], "os.mkdir": [(0, 2)],
           "os.rename": [(0, 2), (1, 3)], "os.link": [(1, 3)], "os.symlink": [(1, 2)],
           "os.truncate": [(0, None)], "os.chmod": [(0, 2)], "os.chown": [(0, 3)],
           "os.utime": [(0, 3)], "os.setxattr": [(0, None)], "os.removexattr": [(0, None)],
           "os.chflags": [(0, None)], "shutil.rmtree": [(0, 1)]}
PROGRAMS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "pty.spawn")


def _folder(fd):
    """The path of an open folder."""
    if sys.platform == "darwin":
        import fcntl
        return os.fsdecode(fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).rstrip(b"\0"))
    return os.readlink(f"/proc/self/fd/{fd}")


def _outside(path, fd=-1, follow=False):
    """The full path if it is outside the room, or ""."""
    if isinstance(path, int) or path is None:
        return ""                              # already open, so it was allowed
    path = os.fsdecode(path)
    if isinstance(fd, int) and fd >= 0 and not os.path.isabs(path):
        path = os.path.join(_folder(fd), path)
    path = os.path.abspath(path)
    # removing a link removes the link, not what it points to
    full = (os.path.realpath(path) if follow
            else os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path)))
    return "" if full == ROOM or full.startswith((ROOM + os.sep, "/dev/")) else full


def _stop(what):
    what = what if len(what) < 160 else what[:157] + "..."
    BLOCKED.setdefault(_NOW[0], []).append(what)
    raise PermissionError(f"stopped by Second Witness: {what}. Tests run without a network or "
                          "other programs, and write only to a temporary folder. "
                          "--unprotected lifts this.")


def _watch(event, args):
    if event == "open":
        path, mode, flags = args
        if (flags or 0) & WRITES or isinstance(mode, str) and set(mode) & set("wax+"):
            full = _outside(path, follow=True)
            if full:
                _stop(f"writing to {full}")
    elif event in CHANGES:
        for where, folder in CHANGES[event]:
            # Python 3.10 does not give the folder for every event
            full = _outside(args[where], args[folder] if folder is not None and folder < len(args) else -1)
            if full:
                _stop(f"changing or deleting {full}")
    elif event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
        _stop(f"connecting to {args[1]}")
    elif event in ("socket.getaddrinfo", "socket.gethostbyname"):
        if args[0] not in (None, "", "localhost", "127.0.0.1", "::1"):
            _stop(f"looking up {args[0]}")
    elif event in PROGRAMS:
        _stop(f"starting {args[1] if event == 'subprocess.Popen' else args[0]}")
    elif event == "sqlite3.connect":
        name = os.fsdecode(args[0])
        if name and ":memory:" not in name and "mode=memory" not in name:
            full = _outside(name.removeprefix("file:").split("?")[0], follow=True)
            if full:
                _stop(f"opening the database {full}")
    elif event in ("os.kill", "os.killpg") and args[0] != os.getpid():
        _stop(f"sending a signal to process {args[0]}")


def pytest_runtest_logstart(nodeid, location):
    _NOW[0] = nodeid


def pytest_runtest_logfinish(nodeid, location):
    _NOW[0] = ""


def box(room):
    """The start of a command that runs the rest in the sandbox of macOS, or []."""
    if sys.platform != "darwin":
        return []
    room = os.path.realpath(room).replace("\\", "\\\\").replace('"', '\\"')
    start = ["/usr/bin/sandbox-exec", "-p",
             "(version 1)(allow default)(deny network*)(deny file-write*)"
             f'(allow file-write* (subpath "{room}") (subpath "/dev"))']
    try:
        # it cannot be used inside another sandbox
        works = subprocess.run([*start, "/usr/bin/true"], capture_output=True).returncode == 0
    except OSError:
        works = False
    return start if works else []


if os.environ.get("SECONDWITNESS_ROOM"):
    sys.addaudithook(_watch)
