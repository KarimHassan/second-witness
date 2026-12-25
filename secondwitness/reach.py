"""A pytest plugin that records which tests called the function they are meant to check.

It is one of several conditions in unmade.py. The function is named in SECONDWITNESS_TARGET
as module:name or module:Class.method. Any code of that name counts as a call, which errs
on the safe side. Nothing is imported here: that would come before what a test file prepares.
Python 3.12 or later is needed; before that nothing is recorded as watched.
"""

import os
import sys

CALLED = set()               # tests that called the function, or may use what an earlier call gave
WATCHED = set()
HERE = set()                 # tests during which it was called
_STATE = {"test": None, "phase": "", "shared": False, "called": False, "on": False}


def _start(name):
    last, events = name.rpartition(".")[2], sys.monitoring.events.PY_START

    def seen(code, offset):                    # no call to other Python code in here
        if code.co_name != last:
            return sys.monitoring.DISABLE
        if _STATE["test"] is None:             # while loading, much other code may have this name
            if code.co_qualname == name:
                _STATE["shared"] = True
        else:
            _STATE["called"] = True
            if _STATE["phase"] != "call":      # in a fixture, which later tests may share
                _STATE["shared"] = True
        return sys.monitoring.DISABLE          # until the next test

    for tool in (4, 3):                        # the numbers no standard tool uses
        if sys.monitoring.get_tool(tool) is None:
            sys.monitoring.use_tool_id(tool, "secondwitness")
            sys.monitoring.register_callback(tool, events, seen)
            sys.monitoring.set_events(tool, events)
            _STATE["on"] = True
            return


def pytest_runtest_logstart(nodeid, location):
    _STATE.update(test=nodeid, phase="setup", called=False)
    if _STATE["on"]:
        sys.monitoring.restart_events()


def pytest_runtest_call(item):
    _STATE["phase"] = "call"


def pytest_runtest_teardown(item):
    _STATE["phase"] = "teardown"


def pytest_runtest_logfinish(nodeid, location):
    if _STATE["on"]:
        WATCHED.add(nodeid)
        if _STATE["called"]:
            HERE.add(nodeid)
        if _STATE["called"] or _STATE["shared"]:
            CALLED.add(nodeid)


_name = os.environ.get("SECONDWITNESS_TARGET", "").partition(":")[2]
if _name and hasattr(sys, "monitoring"):
    _start(_name)
