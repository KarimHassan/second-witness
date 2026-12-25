"""A pytest plugin that records which tests called the function they are meant to check.

It is used for one question only: a test stopped because an object of the package could
not be made; had the function been called by then? The function is named in
SECONDWITNESS_TARGET as module:name or module:Class.method.

Calls are recognised by the name and the folder of the code, so that a method overridden
in a subclass, a setter, or a module loaded twice is seen as well. Nothing is imported
here: that would come before what a test file prepares. Python 3.12 or later is needed;
before that no test is watched, and nothing is put apart.
"""

import os
import sys

CALLED = set()               # tests that called the function, or may use what an earlier call gave
WATCHED = set()
_STATE = {"test": None, "shared": False, "called": False, "on": False}


def _start(package, module, name):
    last, file = name.rpartition(".")[2], module.replace(".", os.sep) + ".py"
    # the package is one folder or one file on the path
    roots = tuple(os.path.join(p, package) + end for p in map(os.path.realpath, sys.path)
                  for end in (os.sep, ".py"))

    def seen(code, offset):
        if code.co_name != last or not os.path.realpath(code.co_filename).startswith(roots):
            return sys.monitoring.DISABLE
        if _STATE["test"] is None:             # while loading, other code may have this name
            if code.co_qualname == name and code.co_filename.endswith(file):
                _STATE["shared"] = True
        else:
            _STATE["called"] = True

    for tool in (4, 3):                        # the numbers no standard tool uses
        if sys.monitoring.get_tool(tool) is None:
            sys.monitoring.use_tool_id(tool, "secondwitness")
            sys.monitoring.register_callback(tool, sys.monitoring.events.PY_START, seen)
            sys.monitoring.set_events(tool, sys.monitoring.events.PY_START)
            _STATE["on"] = True
            return


def pytest_runtest_logstart(nodeid, location):
    _STATE.update(test=nodeid, called=False)


def pytest_runtest_call(item):
    if _STATE["called"]:                       # in a fixture, which later tests may share
        _STATE["shared"] = True


def pytest_runtest_teardown(item):
    if _STATE["on"]:
        WATCHED.add(item.nodeid)
        if _STATE["called"] or _STATE["shared"]:
            CALLED.add(item.nodeid)


_module, _, _name = os.environ.get("SECONDWITNESS_TARGET", "").partition(":")
if _name and hasattr(sys, "monitoring"):
    _start(_module.split(".")[0], _module, _name)
