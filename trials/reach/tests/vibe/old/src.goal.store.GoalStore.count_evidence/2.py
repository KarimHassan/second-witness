import dataclasses
import enum
import inspect
import typing
from pathlib import Path

import pytest

import src.goal.store as store_module
from src.goal.store import GoalStore


# The constructors of FileRoots and EvidenceInput are not part of the outline,
# so only their required parameters are filled in, chosen by annotated type.
def _build(cls, root: Path, label: str):
    try:
        hints = typing.get_type_hints(cls)
    except Exception:
        hints = {}
    kwargs = {}
    for name, param in inspect.signature(cls).parameters.items():
        if param.default is not inspect.Parameter.empty:
            continue
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        hint = hints.get(name, param.annotation)
        text = str(hint)
        if isinstance(hint, type) and issubclass(hint, enum.Enum):
            value = next(iter(hint))
        elif "Path" in text:
            if "tuple" in text:
                value = (root,)
            elif "list" in text or "Sequence" in text:
                value = [root]
            else:
                value = root
        elif hint is int or text == "int":
            value = 1
        elif hint is float or text == "float":
            value = 1.0
        elif hint is bool or text == "bool":
            value = False
        else:
            value = label
        kwargs[name] = value
    return cls(**kwargs)


def _new_goal(store: GoalStore, session_id: str = "session-a"):
    return store.replace_goal(
        session_id=session_id,
        objective="Review the investment thesis",
        criteria=["Check revenue growth"],
    )


def _append(store: GoalStore, root: Path, goal, label: str, session_id: str = "session-a", expected=None):
    return store.append_evidence(
        roots=_build(store_module.FileRoots, root, str(root)),
        session_id=session_id,
        goal_id=goal.goal_id,
        expected_goal_id=goal.goal_id if expected is None else expected,
        evidence=_build(store_module.EvidenceInput, root, label),
    )


@pytest.fixture
def store(tmp_path):
    return GoalStore(tmp_path / "goals.db")


def test_new_goal_has_zero_evidence(store):
    goal = _new_goal(store)
    count = store.count_evidence(goal.goal_id)
    assert isinstance(count, int)
    assert count == 0  # no appends


def test_unknown_goal_has_zero_evidence(store):
    assert store.count_evidence("no-such-goal") == 0  # no rows for this id


def test_count_increases_with_each_append(store, tmp_path):
    goal = _new_goal(store)
    for i in range(3):
        _append(store, tmp_path, goal, f"observation {i}")
        assert store.count_evidence(goal.goal_id) == i + 1  # i earlier rows + 1


def test_total_is_not_capped_at_snapshot_limit(store, tmp_path):
    goal = _new_goal(store)
    for i in range(55):
        _append(store, tmp_path, goal, f"observation {i}")
    assert store.count_evidence(goal.goal_id) == 55  # 55 appends, above the default limit of 50


def test_count_matches_unlimited_listing(store, tmp_path):
    goal = _new_goal(store)
    for i in range(4):
        _append(store, tmp_path, goal, f"observation {i}")
    assert len(store.list_evidence(goal.goal_id, limit=2)) == 2  # limited to 2 of 4
    assert store.count_evidence(goal.goal_id) == 4  # 4 appends
    assert len(store.list_evidence(goal.goal_id)) == 4  # 4 appends


def test_counts_are_separate_per_goal(store, tmp_path):
    first = _new_goal(store, "session-a")
    second = _new_goal(store, "session-b")
    for i in range(2):
        _append(store, tmp_path, first, f"first {i}", "session-a")
    for i in range(3):
        _append(store, tmp_path, second, f"second {i}", "session-b")
    assert store.count_evidence(first.goal_id) == 2  # 2 appends to first
    assert store.count_evidence(second.goal_id) == 3  # 3 appends to second


def test_superseded_goal_keeps_its_own_count(store, tmp_path):
    old = _new_goal(store)
    _append(store, tmp_path, old, "old observation")
    new = _new_goal(store)
    assert store.count_evidence(old.goal_id) == 1  # 1 append before superseding
    assert store.count_evidence(new.goal_id) == 0  # nothing appended to new goal


def test_rejected_stale_append_is_not_counted(store, tmp_path):
    goal = _new_goal(store)
    _append(store, tmp_path, goal, "accepted")
    with pytest.raises(Exception):
        _append(store, tmp_path, goal, "rejected", expected="stale-goal-id")
    assert store.count_evidence(goal.goal_id) == 1  # 1 accepted + 0 rejected


def test_deleting_session_removes_only_its_evidence(store, tmp_path):
    first = _new_goal(store, "session-a")
    second = _new_goal(store, "session-b")
    _append(store, tmp_path, first, "first", "session-a")
    _append(store, tmp_path, second, "second", "session-b")
    store.delete_session_goals("session-a")
    assert store.count_evidence(first.goal_id) == 0  # 1 row - 1 deleted
    assert store.count_evidence(second.goal_id) == 1  # other session untouched


def test_count_persists_across_store_instances(tmp_path):
    path = tmp_path / "goals.db"
    writer = GoalStore(path)
    goal = _new_goal(writer)
    for i in range(2):
        _append(writer, tmp_path, goal, f"observation {i}")
    assert GoalStore(path).count_evidence(goal.goal_id) == 2  # 2 stored rows
