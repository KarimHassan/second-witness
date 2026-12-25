import os
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.live.daily_count import increment_daily_count

# The documentation gives no way to redirect storage, so these tests write to
# the function's configured store. Unique broker names keep real brokers'
# counts untouched. A run that crosses the day boundary may fail spuriously.


@pytest.fixture
def broker():
    return f"pytest-{uuid.uuid4().hex}"


def test_first_increment_returns_one(broker):
    result = increment_daily_count(broker)
    assert isinstance(result, int)
    assert result == 1  # no prior count: 0 + 1 = 1


def test_successive_increments_count_up_by_one(broker):
    results = [increment_daily_count(broker) for _ in range(5)]
    assert results == [1, 2, 3, 4, 5]  # 0+1, 1+1, 2+1, 3+1, 4+1


def test_brokers_are_counted_separately(broker):
    other = f"pytest-{uuid.uuid4().hex}"
    assert increment_daily_count(broker) == 1  # broker: 0 + 1
    assert increment_daily_count(broker) == 2  # broker: 1 + 1
    assert increment_daily_count(other) == 1  # other: 0 + 1
    assert increment_daily_count(broker) == 3  # broker: 2 + 1
    assert increment_daily_count(other) == 2  # other: 1 + 1


def test_explicit_none_action_id_increments(broker):
    assert increment_daily_count(broker, None) == 1  # 0 + 1
    assert increment_daily_count(broker, action_id=None) == 2  # 1 + 1


def test_distinct_action_ids_each_increment(broker):
    first = increment_daily_count(broker, action_id=uuid.uuid4().hex)
    second = increment_daily_count(broker, action_id=uuid.uuid4().hex)
    assert first == 1  # 0 + 1
    assert second == 2  # 1 + 1


def test_count_persists_into_a_new_process(broker):
    assert increment_daily_count(broker) == 1  # 0 + 1
    code = (
        "import sys\n"
        "from src.live.daily_count import increment_daily_count\n"
        "print(increment_daily_count(sys.argv[1]))\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p or os.getcwd() for p in sys.path))
    completed = subprocess.run(
        [sys.executable, "-c", code, broker],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert int(completed.stdout.strip().splitlines()[-1]) == 2  # persisted 1 + 1


def test_concurrent_increments_are_atomic(broker):
    n = 40
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: increment_daily_count(broker), range(n)))
    assert sorted(results) == list(range(1, n + 1))  # each of 1..40 exactly once
    assert increment_daily_count(broker) == 41  # 40 + 1


# NOT SETTLED: repeated `action_id` values are undocumented; should a second call with the same id leave the count unchanged, or increment it again?
# NOT SETTLED: "today" has no stated time zone or cutoff; does the day roll over in UTC, local time, or the broker's or exchange's trading day?
