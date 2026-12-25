"""A pytest plugin that records one line per test outcome.

Loaded with `-p secondwitness.collect`; writes to the path in the environment
variable SECONDWITNESS_OUT. Kept here so the harness needs no plugin
dependency of its own.
"""

import json
import os
import sys

_RESULTS = {}
_DETAIL = {}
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
        _DETAIL[report.nodeid] = str(report.longrepr)
    elif report.when == "call":
        _RESULTS[report.nodeid] = True


def pytest_collectreport(report):
    if report.failed:
        _STOPPED.append(str(report.longrepr))


def pytest_exception_interact(node, call, report):
    _FILES[report.nodeid] = [str(entry.path) for entry in call.excinfo.traceback]


def pytest_sessionfinish(session, exitstatus):
    path = os.environ.get("SECONDWITNESS_OUT")
    if path:
        with open(path, "w") as fh:
            json.dump({"tests": _RESULTS, "detail": _DETAIL, "files": _FILES,
                       "skipped": _SKIPPED, "errors": _ERRORS, "stopped": _STOPPED,
                       "blocked": getattr(sys.modules.get("_secondwitness_guard"), "BLOCKED", {}),
                       "exit": int(exitstatus),
                       "loaded": getattr(sys.modules.get(
                           os.environ.get("SECONDWITNESS_PACKAGE")),
                           "__file__", None)}, fh)
