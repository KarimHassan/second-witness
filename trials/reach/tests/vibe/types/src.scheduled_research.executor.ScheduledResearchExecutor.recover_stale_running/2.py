# Coverage is limited to an empty store. The outline gives no way to add or read jobs,
# so these tests do NOT verify that RUNNING jobs are reset, how many are counted,
# or that jobs becoming RUNNING after recovery are left alone.
# A passing run is not evidence that stale-job recovery is correct.

import pytest

from src.scheduled_research.executor import ScheduledResearchExecutor
from src.scheduled_research.store import ScheduledResearchJobStore


def _make_executor(store, calls, **kwargs):
    async def dispatch(*args, **kw):
        calls.append((args, kw))

    return ScheduledResearchExecutor(store, dispatch, **kwargs)


@pytest.fixture
def store(tmp_path):
    # A temporary path keeps the test away from any real job database.
    return ScheduledResearchJobStore(tmp_path / "jobs.json")


def test_empty_store_recovers_nothing(store):
    executor = _make_executor(store, [])

    result = executor.recover_stale_running()

    assert isinstance(result, int)
    assert result == 0  # 0 stored jobs, so 0 RUNNING jobs to reset


def test_repeated_calls_on_empty_store_recover_nothing(store):
    executor = _make_executor(store, [])

    results = [executor.recover_stale_running() for _ in range(3)]

    assert results == [0, 0, 0]  # 0 jobs on each of the 3 calls


def test_recovery_does_not_dispatch_or_start_loop(store):
    calls = []
    executor = _make_executor(store, calls)

    executor.recover_stale_running()

    assert calls == []  # recovery resets state; there are 0 jobs to run
    assert executor.is_running is False  # start() was never called


def test_each_instance_on_empty_store_recovers_nothing(store):
    first = _make_executor(store, [])
    second = _make_executor(store, [])

    assert first.recover_stale_running() == 0  # 0 jobs stored
    assert second.recover_stale_running() == 0  # still 0 jobs stored


# NOT SETTLED: the returned int is not defined; is it the number of RUNNING jobs reset by this call, and does a later call return 0?
# NOT SETTLED: "reset" names no target state or effect on retry and failure counts; which status and counters should a recovered job have?
