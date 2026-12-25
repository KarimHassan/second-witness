import asyncio
import copy
import enum
import inspect
import typing

import pytest

from src.scheduled_research import executor as executor_module
from src.scheduled_research.executor import ScheduledResearchExecutor

Job = executor_module.ScheduledResearchJob
Status = next(
    obj
    for obj in vars(executor_module).values()
    if isinstance(obj, type)
    and issubclass(obj, enum.Enum)
    and "RUNNING" in obj.__members__
)
OTHER_STATUSES = [s for s in Status if s is not Status.RUNNING]


def _placeholder(name, annotation):
    """Return a harmless value for a required job field."""
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return next(iter(annotation))
    text = str(annotation).lower()
    if "dict" in text or "mapping" in text:
        return {}
    if "list" in text:
        return []
    if "bool" in text:
        return False
    if "int" in text or "float" in text or name.endswith(("_at", "_ms")):
        return 0
    if "schedule" in name:
        return "60000"
    return "placeholder"


def _make_job(job_id, status):
    params = inspect.signature(Job).parameters
    hints = typing.get_type_hints(Job)
    kwargs = {}
    for name, param in params.items():
        if name in ("id", "job_id"):
            kwargs[name] = job_id
        elif name == "status":
            kwargs[name] = status
        elif param.default is inspect.Parameter.empty:
            kwargs[name] = _placeholder(name, hints.get(name, param.annotation))
    return Job(**kwargs)


def _job_id(job):
    return getattr(job, "id", None) or getattr(job, "job_id")


class MemoryStore:
    """In-memory store. Reads return copies, so only saved changes persist."""

    def __init__(self, *jobs):
        self.jobs = {_job_id(j): copy.deepcopy(j) for j in jobs}

    def add(self, job):
        self.jobs[_job_id(job)] = copy.deepcopy(job)

    def status(self, job_id):
        return self.jobs[job_id].status

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def method(*args, **kwargs):
            values = list(args) + list(kwargs.values())
            ids = [v for v in values if isinstance(v, str) and v in self.jobs]
            written = []
            for value in values:
                items = value if isinstance(value, (list, tuple)) else [value]
                written += [i for i in items if isinstance(i, Job)]
            if name.startswith(("delete", "remove")):
                for job_id in ids:
                    del self.jobs[job_id]
                return None
            if written:
                for job in written:
                    self.add(job)
                return written[0]
            new_status = [v for v in values if isinstance(v, Status)]
            reading = name.startswith(("list", "load", "get", "all", "iter", "read", "find"))
            if ids and not reading:
                job = self.jobs[ids[0]]
                for key, value in kwargs.items():
                    if key not in ("id", "job_id") and hasattr(job, key):
                        setattr(job, key, value)
                if new_status:
                    job.status = new_status[-1]
                return copy.deepcopy(job)
            if ids:
                return copy.deepcopy(self.jobs[ids[0]])
            found = list(self.jobs.values())
            if new_status:
                found = [j for j in found if j.status in new_status]
            return copy.deepcopy(found)

        return method


async def _dispatch(*args, **kwargs):
    return None


def _make_executor(store):
    return ScheduledResearchExecutor(
        store,
        _dispatch,
        now_fn=lambda: 1_000_000,
        max_consecutive_failures=3,
        retry_base_delay_ms=1_000,
        retry_max_delay_ms=10_000,
    )


def test_single_running_job_is_reset():
    store = MemoryStore(_make_job("job-1", Status.RUNNING))
    result = _make_executor(store).recover_stale_running()
    assert result == 1  # one RUNNING job -> 1 reset
    assert store.status("job-1") != Status.RUNNING


def test_every_running_job_is_reset():
    ids = ["job-1", "job-2", "job-3"]
    store = MemoryStore(*[_make_job(i, Status.RUNNING) for i in ids])
    result = _make_executor(store).recover_stale_running()
    assert result == 3  # 1 + 1 + 1
    assert all(store.status(i) != Status.RUNNING for i in ids)


@pytest.mark.parametrize("status", OTHER_STATUSES)
def test_non_running_job_is_left_alone(status):
    store = MemoryStore(_make_job("job-1", status))
    result = _make_executor(store).recover_stale_running()
    assert result == 0  # no RUNNING jobs
    assert store.status("job-1") == status


def test_mixed_store_resets_only_running_jobs():
    other = OTHER_STATUSES[0]
    store = MemoryStore(
        _make_job("run-1", Status.RUNNING),
        _make_job("idle", other),
        _make_job("run-2", Status.RUNNING),
    )
    result = _make_executor(store).recover_stale_running()
    assert result == 2  # run-1 + run-2; idle excluded
    assert store.status("run-1") != Status.RUNNING
    assert store.status("run-2") != Status.RUNNING
    assert store.status("idle") == other


def test_job_running_after_recovery_is_treated_as_live():
    store = MemoryStore(_make_job("old", Status.RUNNING))
    executor = _make_executor(store)
    assert executor.recover_stale_running() == 1  # only "old"
    store.add(_make_job("live", Status.RUNNING))
    assert executor.recover_stale_running() == 0  # already ran once
    assert store.status("live") == Status.RUNNING


def test_first_call_with_nothing_stale_still_counts_as_the_one_run():
    store = MemoryStore()
    executor = _make_executor(store)
    executor.recover_stale_running()
    store.add(_make_job("live", Status.RUNNING))
    assert executor.recover_stale_running() == 0  # already ran once
    assert store.status("live") == Status.RUNNING


def test_new_executor_instance_recovers_again():
    store = MemoryStore()
    _make_executor(store).recover_stale_running()
    store.add(_make_job("left-behind", Status.RUNNING))
    result = _make_executor(store).recover_stale_running()
    assert result == 1  # the limit is per instance, so 1 reset
    assert store.status("left-behind") != Status.RUNNING


def test_tick_does_not_rerun_recovery_after_explicit_call():
    store = MemoryStore()
    executor = _make_executor(store)
    executor.recover_stale_running()
    store.add(_make_job("live", Status.RUNNING))
    asyncio.run(executor.tick(now_ms=1_000_000))
    assert store.status("live") == Status.RUNNING

# NOT SETTLED: the documentation says stale jobs are "reset" but names no target status or says what happens to their retry count and next run time; which values should a recovered job have?
