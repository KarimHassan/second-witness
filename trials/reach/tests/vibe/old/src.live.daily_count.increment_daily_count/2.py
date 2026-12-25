import os
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.live.daily_count import increment_daily_count

# The storage location is not documented, so it cannot be redirected here.
# These tests write to whatever store the function uses. Random broker names
# keep them away from real brokers' counts, but the test entries may remain.
# A run that crosses the change of day may fail, since the count is per day.


def _new_broker():
    return f"pytest-{uuid.uuid4().hex}"


def test_first_increment_returns_one():
    broker = _new_broker()
    # no earlier count: 0 + 1 = 1
    assert increment_daily_count(broker) == 1


def test_successive_increments_count_up_by_one():
    broker = _new_broker()
    results = [increment_daily_count(broker) for _ in range(5)]
    # 0+1=1, 1+1=2, 2+1=3, 3+1=4, 4+1=5
    assert results == [1, 2, 3, 4, 5]


def test_return_value_is_int():
    result = increment_daily_count(_new_broker())
    assert isinstance(result, int)
    # 0 + 1 = 1
    assert result == 1


def test_brokers_are_counted_separately():
    first, second = _new_broker(), _new_broker()
    # first: 0 + 1 = 1
    assert increment_daily_count(first) == 1
    # first: 1 + 1 = 2
    assert increment_daily_count(first) == 2
    # second has its own count: 0 + 1 = 1
    assert increment_daily_count(second) == 1
    # first is unaffected by second: 2 + 1 = 3
    assert increment_daily_count(first) == 3


def test_distinct_action_ids_each_increment():
    broker = _new_broker()
    # 0 + 1 = 1
    assert increment_daily_count(broker, action_id=uuid.uuid4().hex) == 1
    # 1 + 1 = 2
    assert increment_daily_count(broker, action_id=uuid.uuid4().hex) == 2


def test_count_persists_across_processes():
    broker = _new_broker()
    # 0 + 1 = 1
    assert increment_daily_count(broker) == 1

    code = (
        "import sys\n"
        "from src.live.daily_count import increment_daily_count\n"
        "print(increment_daily_count(sys.argv[1]))\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p or os.getcwd() for p in sys.path))
    child = subprocess.run(
        [sys.executable, "-c", code, broker],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    # the child sees the persisted 1: 1 + 1 = 2
    assert int(child.stdout.strip().splitlines()[-1]) == 2
    # the parent sees the child's update: 2 + 1 = 3
    assert increment_daily_count(broker) == 3


@pytest.mark.parametrize("n_calls", [20, 100])
def test_concurrent_increments_are_atomic(n_calls):
    broker = _new_broker()
    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(lambda _: increment_daily_count(broker), range(n_calls)))
    # no lost or duplicated updates: the returns are exactly 1..n_calls
    assert sorted(results) == list(range(1, n_calls + 1))
    # one more call: n_calls + 1
    assert increment_daily_count(broker) == n_calls + 1


# NOT SETTLED: the meaning of `action_id` is undocumented; should a repeated `action_id` for the same broker and day count once (idempotent) or increment again?
# NOT SETTLED: "today" has no stated time zone or day boundary; does the count reset at UTC midnight, local midnight, or the broker's or exchange's trading-day boundary?
