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
_UNMADE = {}                 # {test: the class of the package that could not be made}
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
    _FILES.setdefault(report.nodeid, []).extend(str(entry.path) for entry in trace)
    if getattr(report, "when", "") == "call":
        name = _unmade(trace, str(getattr(node, "path", "")), call.excinfo.value)
        if name:
            _UNMADE[report.nodeid] = name


def _unmade(trace, testfile, error):
    """The class of the package whose making stopped the test, or None."""
    package = os.environ.get("SECONDWITNESS_PACKAGE", "")
    last = max((i for i, entry in enumerate(trace) if str(entry.path) == testfile), default=None)
    if last is None or isinstance(error, AssertionError) or not isinstance(error, Exception):
        return None
    if last + 1 < len(trace):
        frame = trace[last + 1].frame          # what the test itself called
        if frame.code.name not in ("__init__", "__new__", "__post_init__"):
            return None
        made = frame.f_locals.get("self", frame.f_locals.get("cls"))
        made = made if isinstance(made, type) else type(made)
        home = getattr(made, "__module__", "") or ""
        return made.__name__ if home.split(".")[0] == package else None
    # the arguments did not fit, so Python never came to the code
    said = re.match(r"([\w.<>]+)\.__(?:init|new)__\(\) (?:got|missing|takes) ", str(error))
    return said[1].split(".")[-1] if said and isinstance(error, TypeError) else None


def pytest_sessionfinish(session, exitstatus):
    path, reach = os.environ.get("SECONDWITNESS_OUT"), sys.modules.get("_secondwitness_reach")
    if path:
        with open(path, "w") as fh:
            json.dump({"tests": _RESULTS, "detail": _DETAIL, "files": _FILES,
                       "skipped": _SKIPPED, "errors": _ERRORS, "stopped": _STOPPED,
                       "blocked": getattr(sys.modules.get("_secondwitness_guard"), "BLOCKED", {}),
                       "unmade": _UNMADE, "uncalled": sorted(
                           getattr(reach, "WATCHED", set()) - getattr(reach, "CALLED", set())),
                       "exit": int(exitstatus),
                       "loaded": getattr(sys.modules.get(
                           os.environ.get("SECONDWITNESS_PACKAGE")),
                           "__file__", None)}, fh)
