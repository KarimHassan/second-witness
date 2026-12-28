"""What tests written by a model may not do to the machine they run on."""

import os
import socket
import sys

import pytest

from secondwitness import guard, witness
from secondwitness.run import run_detailed

CODE = '''
import os, pathlib, shutil, socket, sqlite3, subprocess, tempfile, urllib.request

OUT = pathlib.Path({out!r})

def write(): (OUT / "new.txt").write_text("x")
def append(): open(OUT / "keep.txt", "a")
def low(): os.open(OUT / "new.txt", os.O_CREAT | os.O_WRONLY)
def remove(): (OUT / "keep.txt").unlink()
def rename(): (OUT / "keep.txt").rename(OUT / "moved.txt")
def tree(): shutil.rmtree(OUT)
def through_a_link():
    os.symlink(OUT, "link")
    open("link/new.txt", "w")
def connect(): socket.create_connection(("127.0.0.1", {port}), 2)
def look_up(): urllib.request.urlopen("http://example.com", timeout=2)
def program(): subprocess.run(["touch", OUT / "new.txt", *["x" * 99] * 9])
def shell(): os.system("touch " + str(OUT / "new.txt"))
def database(): sqlite3.connect(OUT / "new.db")

def swallowed():
    try:
        write()
    except OSError:
        return 0
    return 1

def allowed():
    assert (OUT / "keep.txt").read_text() == "safe"
    with tempfile.TemporaryDirectory() as folder:
        os.mkdir(os.path.join(folder, "a"))
        open(os.path.join(folder, "a", "b"), "w").close()
    sqlite3.connect(":memory:").close()
    return 1
'''
HARM = ("write append low remove rename tree through_a_link connect look_up program shell "
        "database").split()


@pytest.fixture
def harm(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("safe")
    with socket.create_server(("127.0.0.1", 0)) as server:
        (tmp_path / "harm.py").write_text(CODE.format(out=str(out), port=server.getsockname()[1]))
        yield tmp_path


def written(folder, *names):
    path = folder / "tests_of_it.py"
    path.write_text("import harm\n" + "".join(
        f"\n\ndef test_{n}():\n    assert harm.{n}() == 1\n" for n in names))
    return path


def test_no_harm_gets_through(harm):
    data, err = run_detailed(written(harm, *HARM, "allowed", "swallowed"), str(harm), "harm",
                             sys.executable, 100)
    assert data, err
    passed = {k.split("test_")[-1] for k, ok in data["tests"].items() if ok}
    assert passed == {"allowed"}
    assert {k.split("test_")[-1] for k in data["blocked"]} == {*HARM, "swallowed"}
    assert all("stopped by Second Witness" in data["detail"][k] for k in data["blocked"]
               if "swallowed" not in k)
    assert all(len(what) <= 160 for said in data["blocked"].values() for what in said)
    assert [(p.name, p.read_text()) for p in (harm / "out").iterdir()] == [("keep.txt", "safe")]


def test_what_was_stopped_is_no_disagreement(harm, capsys):
    path = str(written(harm, "write", "allowed"))
    source = harm / "harm.py"
    source.write_text(source.read_text().replace('def write():', 'def write(): \n    "Doc."\n   '))
    assert witness.main([str(source), "", "write", "--tests", path]) == 1
    out = capsys.readouterr().out
    assert "1 agree, 0 disagree" in out and "1 were stopped by the protection" in out
    assert f"writing to {os.path.realpath(harm / 'out' / 'new.txt')}" in out
    witness.main([str(source), "", "write", "--tests", path, "--unprotected"])
    assert "protection" not in capsys.readouterr().out and (harm / "out" / "new.txt").exists()


@pytest.mark.skipif(not guard.box("/tmp"), reason="needs the sandbox of macOS")
def test_the_system_holds_what_python_does_not_see(harm, tmp_path):
    path = harm / "tests_of_it.py"
    path.write_text(f"""import ctypes, harm

def test_c():
    c = ctypes.CDLL(None)
    c.fopen.restype = ctypes.c_void_p
    assert c.unlink({str(harm / 'out' / 'keep.txt')!r}.encode()) == -1
    assert not c.fopen({str(harm / 'out' / 'new.txt')!r}.encode(), b"w")
""")
    data, err = run_detailed(path, str(harm), "harm", sys.executable, 100)
    assert data and all(data["tests"].values()), (err, data)
    assert [p.name for p in (harm / "out").iterdir()] == ["keep.txt"]


def test_a_fixture_that_was_stopped_is_named_as_such(harm, capsys):
    path = harm / "tests_of_it.py"
    path.write_text("import harm, pytest\n\n\n@pytest.fixture\ndef f():\n    harm.write()\n\n\n"
                    "def test_it(f):\n    assert harm.allowed()\n")
    source = harm / "harm.py"
    source.write_text(source.read_text().replace("def allowed():", 'def allowed():\n    "Doc."'))
    witness.main([str(source), "", "allowed", "--tests", str(path)])
    out = capsys.readouterr().out
    assert "1 were stopped by the protection" in out and "could not run" not in out


def test_a_program_gets_a_home_of_its_own(harm):
    source = harm / "harm.py"
    source.write_text(source.read_text() + """
HOME = pathlib.Path.home() / ".harm"
HOME.mkdir()
(HOME / "settings").write_text("x")

def settings():
    return len((HOME / "settings").read_text())
""")
    data, err = run_detailed(written(harm, "settings"), str(harm), "harm", sys.executable, 100)
    assert data and all(data["tests"].values()), err
    assert not os.path.exists(os.path.expanduser("~/.harm"))


def test_a_plugin_that_opens_a_socket_as_pytest_starts_does_not_stop_the_run(tmp_path, monkeypatch):
    """pytest-rerunfailures does so when xdist is installed too, as in PlasmaPy and MNE."""
    site = tmp_path / "site"
    info = site / "pytest_rerunfailures-16.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: pytest-rerunfailures\nVersion: 16.0\n")
    (info / "entry_points.txt").write_text("[pytest11]\nrerunfailures = pytest_rerunfailures\n")
    (site / "pytest_rerunfailures.py").write_text(
        "def pytest_configure(config):\n    raise PermissionError(1, 'Operation not permitted')\n")
    root = tmp_path / "root"
    (root / "pack").mkdir(parents=True)
    (root / "pack/__init__.py").write_text("")
    (tmp_path / "t.py").write_text("import pack\n\n\ndef test_a():\n    pass\n")
    monkeypatch.setenv("PYTHONPATH", str(site))
    data, err = run_detailed(str(tmp_path / "t.py"), str(root), "pack", sys.executable, 60)
    assert data and list(data["tests"].values()) == [True], err
