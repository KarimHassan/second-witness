"""A pytest plugin that records one line per test outcome.

Loaded with `-p secondwitness.collect`; writes to the path in the environment
variable SECONDWITNESS_OUT. Kept here so the harness needs no plugin
dependency of its own.
"""

import json
import os
import re
import sys

_RESULTS = {}
_DETAIL = {}
_UNMADE = {}                 # {test: [for each error, the object that could not be made, or None]}
_FAILURES = {}
_RAISED = {}                 # {test: True if only a missing database or connection stopped it}
_FILES = {}                  # the files the error passed through
_SKIPPED = []
_STOPPED = []                # why the file could not be read
_ERRORS = []                 # failed in setup or teardown, not in the test


def pytest_runtest_logreport(report):
    if report.outcome == "skipped":
        _SKIPPED.append(report.nodeid)         # a skipped test says nothing
        return
    if report.outcome == "failed":
        if report.when != "call" and _RESULTS.get(report.nodeid) is not False:
            _ERRORS.append(report.nodeid)
        _RESULTS[report.nodeid] = False
        _FAILURES[report.nodeid] = _FAILURES.get(report.nodeid, 0) + 1
        # a test can fail again in a subtest or while it is taken down
        _DETAIL[report.nodeid] = "\n".join(
            x for x in (_DETAIL.get(report.nodeid), str(report.longrepr)) if x)
    elif report.when == "call":
        _RESULTS.setdefault(report.nodeid, True)


def pytest_collectreport(report):
    if report.failed:
        _STOPPED.append(str(report.longrepr))


def pytest_exception_interact(node, call, report):
    trace = list(call.excinfo.traceback)
    _FILES.setdefault(report.nodeid, []).extend(
        [str(entry.path), entry.frame.code.name] for entry in trace)
    error = call.excinfo.value
    _RAISED[report.nodeid] = _RAISED.get(report.nodeid, True) and any(
        # sqlite3, SQLAlchemy and the drivers of other databases share the first name
        c.__name__ in ("OperationalError", "ConnectionError") for c in type(error).__mro__)
    if hasattr(node, "path"):
        _UNMADE.setdefault(report.nodeid, []).append(
            _unmade(trace, str(node.path), call.excinfo.value) if report.when == "call" else None)


def _unmade(trace, testfile, error):
    try:
        return _making(trace, testfile, error)
    except Exception:                          # an odd object of the package; the test stays as it is
        return None


def _making(trace, testfile, error):
    """What the test was making, an object of the package, when the error came; or None."""
    package = os.environ.get("SECONDWITNESS_PACKAGE", "")
    ours = [i for i, entry in enumerate(trace) if str(entry.path) == testfile]
    if not ours or isinstance(error, AssertionError) or not isinstance(error, Exception):
        return None
    if ours[-1] + 1 < len(trace):
        frame = trace[ours[-1] + 1].frame      # what the test itself called
        if frame.code.name not in ("__init__", "__new__", "__post_init__"):
            return None
        made = frame.f_locals.get("self", frame.f_locals.get("cls"))
        made = made if isinstance(made, type) else type(made)
        if (getattr(made, "__module__", "") or "").split(".")[0] != package:
            return None
        name = made.__name__
    else:
        # the arguments did not fit, so Python never came to the code
        said = re.match(r"([\w.<>]+)\.__(?:init|new)__\(\) (?:got|missing|takes) ", str(error))
        if not said or not isinstance(error, TypeError):
            return None
        name = said[1].split(".")[-1]
    return {"class": name, "error": f"{type(error).__name__}: {error}",
            "trace": [(trace[i].frame.code.name, trace[i].lineno + 1) for i in ours]}


def pytest_sessionfinish(session, exitstatus):
    path, reach = os.environ.get("SECONDWITNESS_OUT"), sys.modules.get("_secondwitness_reach")
    if path:
        with open(path, "w") as fh:
            json.dump({"tests": _RESULTS, "detail": _DETAIL, "files": _FILES,
                       "skipped": _SKIPPED, "errors": _ERRORS, "stopped": _STOPPED,
                       "blocked": getattr(sys.modules.get("_secondwitness_guard"), "BLOCKED", {}),
                       "unmade": _UNMADE, "called": sorted(getattr(reach, "HERE", ())), "failures": _FAILURES, "raised": _RAISED, "uncalled": sorted(
                           getattr(reach, "WATCHED", set()) - getattr(reach, "CALLED", set())),
                       "exit": int(exitstatus),
                       "loaded": getattr(sys.modules.get(
                           os.environ.get("SECONDWITNESS_PACKAGE")),
                           "__file__", None)}, fh)
