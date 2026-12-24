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


def pytest_runtest_logreport(report):
    if report.outcome == "skipped":
        return                                 # a skipped test says nothing
    if report.outcome == "failed":
        _RESULTS[report.nodeid] = False
        _DETAIL[report.nodeid] = str(report.longrepr)
    elif report.when == "call":
        _RESULTS[report.nodeid] = True


def pytest_sessionfinish(session, exitstatus):
    path = os.environ.get("SECONDWITNESS_OUT")
    if path:
        with open(path, "w") as fh:
            json.dump({"tests": _RESULTS, "detail": _DETAIL,
                       "exit": int(exitstatus),
                       "loaded": getattr(sys.modules.get(
                           os.environ.get("SECONDWITNESS_PACKAGE")),
                           "__file__", None)}, fh)
