import dataclasses
import enum
import inspect
import types
import typing
from pathlib import Path

import pytest

from src.goal.store import GoalStore

# The constructors of FileRoots and EvidenceInput are not part of the outline,
# so they are built from the type hints of append_evidence and their signatures.


def _value(hint, name, root, label):
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin is typing.Annotated:
        return _value(args[0], name, root, label)
    if origin is typing.Union or origin is getattr(types, "UnionType", None):
        if type(None) in args:
            return None
        return _value(args[0], name, root, label)
    if origin is typing.Literal:
        return args[0]
    if origin is not None:
        if isinstance(origin, type) and issubclass(origin, dict):
            return {}
        item = args[0] if args else str
        items = [root] if item is Path else []
        if origin in (tuple, set, frozenset, list):
            return origin(items)
        return items
    if isinstance(hint, type):
        if issubclass(hint, enum.Enum):
            return next(iter(hint))
        if issubclass(hint, Path):
            return root
        if issubclass(hint, str):
            return label
        if issubclass(hint, (bool, int, float, list, tuple, dict, set, frozenset)):
            return hint()
        if dataclasses.is_dataclass(hint) or hasattr(hint, "model_fields"):
            return _build(hint, root, label)
    return label


def _build(cls, root, label):
    try:
        hints = typing.get_type_hints(cls)
    except (NameError, TypeError):
        hints = {}
    kwargs = {}
    for name, param in inspect.signature(cls).parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        if name in ("text", "summary", "content"):
            kwargs[name] = label
        elif param.default is param.empty:
            kwargs[name] = _value(hints.get(name, param.annotation), name, root, label)
    return cls(**kwargs)


def _new_goal(store, session_id):
    return store.replace_goal(
        session_id=session_id,
        objective="Assess the thesis",
        criteria=["Revenue growth is supported"],
    )


def _append(store, root, session_id, goal_id, count):
    hints = typing.get_type_hints(GoalStore.append_evidence)
    for index in range(count):
        store.append_evidence(
            roots=_build(hints["roots"], root, "root"),
            session_id=session_id,
            goal_id=goal_id,
            expected_goal_id=goal_id,
            evidence=_build(hints["evidence"], root, f"evidence {index}"),
        )


@pytest.fixture
def store(tmp_path):
    return GoalStore(db_path=tmp_path / "goals.db")


def test_new_goal_has_zero_evidence(store):
    goal = _new_goal(store, "s1")
    # No rows appended: 0
    assert store.count_evidence(goal.goal_id) == 0


def test_unknown_goal_has_zero_evidence(store):
    # A goal that was never created has no rows: 0
    assert store.count_evidence("no-such-goal") == 0


@pytest.mark.parametrize("number", [1, 2, 7])
def test_count_equals_number_of_appended_rows(store, tmp_path, number):
    goal = _new_goal(store, "s1")
    _append(store, tmp_path, "s1", goal.goal_id, number)
    # number appends x 1 row each = number
    assert store.count_evidence(goal.goal_id) == number


def test_count_is_total_beyond_default_snapshot_limit(store, tmp_path):
    goal = _new_goal(store, "s1")
    _append(store, tmp_path, "s1", goal.goal_id, 55)
    # Total is 55, not capped at the snapshot's default evidence_limit of 50
    assert store.count_evidence(goal.goal_id) == 55


def test_count_is_scoped_to_the_goal(store, tmp_path):
    first = _new_goal(store, "s1")
    second = _new_goal(store, "s2")
    _append(store, tmp_path, "s1", first.goal_id, 3)
    _append(store, tmp_path, "s2", second.goal_id, 5)
    # Goal 1 has 3 rows and goal 2 has 5 rows; they are not summed to 8
    assert store.count_evidence(first.goal_id) == 3
    assert store.count_evidence(second.goal_id) == 5


def test_replacement_goal_starts_at_zero(store, tmp_path):
    old = _new_goal(store, "s1")
    _append(store, tmp_path, "s1", old.goal_id, 2)
    new = _new_goal(store, "s1")
    # The new goal has had no appends: 0
    assert store.count_evidence(new.goal_id) == 0


def test_count_is_zero_after_session_goals_deleted(store, tmp_path):
    goal = _new_goal(store, "s1")
    _append(store, tmp_path, "s1", goal.goal_id, 4)
    store.delete_session_goals("s1")
    # 4 rows appended - 4 rows deleted = 0
    assert store.count_evidence(goal.goal_id) == 0


def test_count_persists_across_store_instances(store, tmp_path):
    goal = _new_goal(store, "s1")
    _append(store, tmp_path, "s1", goal.goal_id, 3)
    reopened = GoalStore(db_path=tmp_path / "goals.db")
    # Same database, 3 rows: 3
    assert reopened.count_evidence(goal.goal_id) == 3
