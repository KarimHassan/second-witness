# ASSUMPTIONS (the outline does not give these APIs, and these tests have not been run):
#   - JobStatus and ScheduledResearchJob live in src.scheduled_research.models.
#   - A job is built from id, prompt, schedule, next_run_at and status.
#   - The store is read and written through the method names on FakeStore.
# An import, constructor or AttributeError failure means one of these is wrong,
# not that recover_stale_running is wrong.
import copy

import pytest

from src.scheduled_research.executor import ScheduledResearchExecutor
from src.scheduled_research.models import JobStatus, ScheduledResearchJob

NOT_RUNNING = [status for status in JobStatus if status != JobStatus.RUNNING]


class FakeStore:
    """In-memory store. Reads return copies, so a reset must be written back."""

    def __init__(self, *jobs):
        self.jobs = {job.id: copy.deepcopy(job) for job in jobs}

    def list_jobs(self, *args, **kwargs):
        wanted = [v for v in (*args, *kwargs.values()) if isinstance(v, JobStatus)]
        return [
            copy.deepcopy(job)
            for job in self.jobs.values()
            if not wanted or job.status in wanted
        ]

    list = load_all = all = list_jobs

    def get(self, job_id):
        return copy.deepcopy(self.jobs.get(job_id))

    get_job = get

    def upsert(self, job_or_id, *args, **changes):
        if isinstance(job_or_id, str):
            job = self.jobs[job_or_id]
            for name, value in changes.items():
                setattr(job, name, value)
        else:
            job = job_or_id
            self.jobs[job.id] = copy.deepcopy(job)
        return copy.deepcopy(job)

    save = update = put = add = save_job = update_job = upsert


def make_job(job_id, status):
    return ScheduledResearchJob(
        id=job_id,
        prompt="research prompt",
        schedule="60000",
        next_run_at=1_000,
        status=status,
    )


async def dispatch(job):
    return None


def make_executor(store):
    return ScheduledResearchExecutor(store, dispatch, now_fn=lambda: 10_000)


def test_stale_running_job_is_reset_and_persisted():
    store = FakeStore(make_job("stale", JobStatus.RUNNING))
    make_executor(store).recover_stale_running()
    # 1 RUNNING job before - 1 reset = 0 RUNNING jobs after
    assert store.jobs["stale"].status != JobStatus.RUNNING


def test_every_stale_running_job_is_reset():
    ids = ["a", "b", "c"]
    store = FakeStore(*(make_job(i, JobStatus.RUNNING) for i in ids))
    make_executor(store).recover_stale_running()
    # 3 RUNNING jobs before - 3 reset = 0 RUNNING jobs after
    assert sum(j.status == JobStatus.RUNNING for j in store.jobs.values()) == 0
    # recovery resets jobs and keeps all 3 of them
    assert set(store.jobs) == set(ids)


@pytest.mark.parametrize("status", NOT_RUNNING)
def test_non_running_job_keeps_its_status(status):
    store = FakeStore(make_job("other", status), make_job("stale", JobStatus.RUNNING))
    make_executor(store).recover_stale_running()
    # only RUNNING jobs are reset, so this status is unchanged
    assert store.jobs["other"].status == status
    assert store.jobs["stale"].status != JobStatus.RUNNING


def test_returns_an_integer():
    store = FakeStore(make_job("stale", JobStatus.RUNNING))
    result = make_executor(store).recover_stale_running()
    # declared return type: int
    assert isinstance(result, int)


def test_job_that_becomes_running_after_recovery_is_left_alone():
    store = FakeStore(make_job("stale", JobStatus.RUNNING))
    executor = make_executor(store)
    executor.recover_stale_running()
    store.upsert(make_job("live", JobStatus.RUNNING))
    executor.recover_stale_running()
    # second call on the same instance does no recovery: "live" stays RUNNING
    assert store.jobs["live"].status == JobStatus.RUNNING


def test_runs_at_most_once_even_if_first_call_found_nothing():
    store = FakeStore()
    executor = make_executor(store)
    executor.recover_stale_running()
    store.upsert(make_job("live", JobStatus.RUNNING))
    executor.recover_stale_running()
    # the one recovery pass was used by the first call
    assert store.jobs["live"].status == JobStatus.RUNNING


def test_new_executor_instance_recovers_again():
    store = FakeStore()
    make_executor(store).recover_stale_running()
    store.upsert(make_job("left_over", JobStatus.RUNNING))
    make_executor(store).recover_stale_running()
    # the once-only limit is per instance, so the new instance resets the job
    assert store.jobs["left_over"].status != JobStatus.RUNNING


# NOT SETTLED: the meaning of the returned int is not stated; is it the number of jobs reset by this call, and 0 on later calls?
# NOT SETTLED: "reset" names no target state; which status should a recovered job get, and should its next_run_at or failure count change?
