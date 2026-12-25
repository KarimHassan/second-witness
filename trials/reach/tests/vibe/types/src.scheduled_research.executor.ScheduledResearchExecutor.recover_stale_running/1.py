# COVERAGE GAP: these tests do NOT show that recover_stale_running is correct.
# Its main behaviour (resetting RUNNING jobs, counting them, and leaving jobs that
# become RUNNING later untouched) is untested. The job class and the store's
# methods for adding and reading jobs were not provided, so no RUNNING job can be
# set up without guessing names. Only the nothing-to-recover case is covered.

from src.scheduled_research.executor import ScheduledResearchExecutor
from src.scheduled_research.store import ScheduledResearchJobStore


async def _dispatch(*args, **kwargs):
    raise AssertionError("recovery must not dispatch jobs")


def _make_executor(tmp_path):
    # An explicit temporary path keeps the test away from any real job database.
    store = ScheduledResearchJobStore(tmp_path / "jobs.json")
    return ScheduledResearchExecutor(store, _dispatch)


def test_recover_stale_running_with_no_jobs_returns_zero(tmp_path):
    executor = _make_executor(tmp_path)

    result = executor.recover_stale_running()

    # 0 stored jobs, so 0 RUNNING jobs to reset = 0
    assert result == 0
    assert isinstance(result, int)


def test_recover_stale_running_repeated_calls_return_zero(tmp_path):
    executor = _make_executor(tmp_path)

    first = executor.recover_stale_running()
    second = executor.recover_stale_running()
    third = executor.recover_stale_running()

    # first: 0 stored jobs = 0 reset
    assert first == 0
    # later calls: recovery runs at most once per instance = 0 reset
    assert second == 0
    assert third == 0


def test_recover_stale_running_does_not_start_background_loop(tmp_path):
    executor = _make_executor(tmp_path)

    executor.recover_stale_running()

    # Recovery is documented as a reset step only; start() is what starts the loop.
    assert executor.is_running is False


# NOT SETTLED: the return type is int but its meaning is not stated; does it count the jobs reset by this call, or something else?
# NOT SETTLED: "reset" names no target state; which status, retry time and failure count should a recovered job have?
