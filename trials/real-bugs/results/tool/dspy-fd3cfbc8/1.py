import threading
import time

import numpy as np
import pytest

import dspy
from dspy.utils.callback import ACTIVE_CALL_ID
from dspy.utils.parallelizer import ParallelExecutor

THREADS = [1, 4]


def make(num_threads, **kwargs):
    kwargs.setdefault("max_errors", 100)
    kwargs.setdefault("disable_progress_bar", True)
    return ParallelExecutor(num_threads=num_threads, **kwargs)


@pytest.mark.parametrize("num_threads", THREADS)
def test_returns_results_in_input_order(num_threads):
    result = make(num_threads).execute(lambda x: x * x, [3, 1, 4, 1, 5])
    # 3*3=9, 1*1=1, 4*4=16, 1*1=1, 5*5=25
    assert result == [9, 1, 16, 1, 25]


def test_order_follows_input_when_completion_order_differs():
    def work(x):
        time.sleep(0.05 * (3 - x))  # item 0 sleeps longest, item 3 not at all
        return x + 10

    result = make(4).execute(work, [0, 1, 2, 3])
    # 0+10, 1+10, 2+10, 3+10
    assert result == [10, 11, 12, 13]


@pytest.mark.parametrize("num_threads", THREADS)
def test_accepts_tuple_collection(num_threads):
    result = make(num_threads).execute(str.upper, ("a", "b", "c"))
    # upper of each, in order
    assert result == ["A", "B", "C"]


@pytest.mark.parametrize("num_threads", THREADS)
def test_failed_items_are_none_and_identified(num_threads):
    errors = {2: ValueError("two"), 4: KeyError("four")}

    def work(x):
        if x in errors:
            raise errors[x]
        return x * 10

    executor = make(num_threads)
    result = executor.execute(work, [1, 2, 3, 4, 5])
    # 1*10=10, fail, 3*10=30, fail, 5*10=50
    assert result == [10, None, 30, None, 50]
    # values 2 and 4 are at zero-based positions 1 and 3
    assert sorted(executor.failed_indices) == [1, 3]
    recorded = list(executor.exceptions_map.values())
    assert len(recorded) == 2  # one per failed task
    assert any(e is errors[2] for e in recorded)
    assert any(e is errors[4] for e in recorded)


@pytest.mark.parametrize("num_threads", THREADS)
def test_successful_none_is_not_reported_as_failure(num_threads):
    executor = make(num_threads)
    result = executor.execute(lambda x: None if x == 2 else x, [1, 2, 3])
    # item 2 succeeds with None; others return themselves
    assert result == [1, None, 3]
    assert len(executor.failed_indices) == 0
    assert len(executor.exceptions_map) == 0


@pytest.mark.parametrize("num_threads", THREADS)
def test_compare_results_keeps_results_in_order(num_threads):
    def work(x):
        return (x, np.float64(x) / 4)

    result = make(num_threads, compare_results=True).execute(work, [1, 2, 4])
    # scores: 1/4=0.25, 2/4=0.5, 4/4=1.0
    assert result == [(1, 0.25), (2, 0.5), (4, 1.0)]


@pytest.mark.parametrize("num_threads", THREADS)
def test_compare_results_with_failure_and_none(num_threads):
    def work(x):
        if x == 1:
            raise RuntimeError("boom")
        if x == 2:
            return None
        return (x, 1.0)

    executor = make(num_threads, compare_results=True)
    result = executor.execute(work, [0, 1, 2, 3])
    # 0 -> (0, 1.0), 1 fails, 2 -> None, 3 -> (3, 1.0)
    assert result == [(0, 1.0), None, None, (3, 1.0)]
    assert list(executor.failed_indices) == [1]  # only position 1 raised


@pytest.mark.parametrize("num_threads", THREADS)
def test_settings_propagate_into_tasks(num_threads):
    with dspy.context(executor_marker="parent"):
        result = make(num_threads).execute(
            lambda _: dspy.settings.executor_marker, [0, 1, 2]
        )
    # all 3 tasks see the caller's setting
    assert result == ["parent", "parent", "parent"]


@pytest.mark.parametrize("num_threads", THREADS)
def test_task_local_settings_are_isolated(num_threads):
    barrier = threading.Barrier(num_threads)

    def work(x):
        before = dspy.settings.executor_marker
        with dspy.context(executor_marker=x):
            barrier.wait(timeout=10)
            inside = dspy.settings.executor_marker
        return (before, inside)

    with dspy.context(executor_marker="parent"):
        result = make(num_threads).execute(work, [0, 1, 2, 3])
        after = dspy.settings.executor_marker

    # each task starts with the parent value and sees only its own override
    assert result == [("parent", 0), ("parent", 1), ("parent", 2), ("parent", 3)]
    assert after == "parent"


@pytest.mark.parametrize("num_threads", THREADS)
def test_callback_ancestry_propagates_and_is_isolated(num_threads):
    def work(x):
        before = ACTIVE_CALL_ID.get()
        ACTIVE_CALL_ID.set(f"child-{x}")
        return before

    token = ACTIVE_CALL_ID.set("parent-call")
    try:
        result = make(num_threads).execute(work, [0, 1, 2, 3, 4])
        after = ACTIVE_CALL_ID.get()
    finally:
        ACTIVE_CALL_ID.reset(token)

    # 5 tasks, each inherits the caller's id despite other tasks changing theirs
    assert result == ["parent-call"] * 5
    assert after == "parent-call"


# NOT SETTLED: the docs do not say what exceptions_map is keyed by; are the keys zero-based input positions, the input items, or something else?
# NOT SETTLED: the docs do not say what execute does once task errors reach max_errors; should it raise, or return a list with None for the unfinished items?
