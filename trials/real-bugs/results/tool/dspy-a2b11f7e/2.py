import copy
import dataclasses
import json

import dspy
import pytest

from dspy.adapters.types.history import History


class QA(dspy.Signature):
    question: str = dspy.InputField()
    history: History = dspy.InputField()
    answer: str = dspy.OutputField()


def _get(message, key):
    return message[key] if isinstance(message, dict) else getattr(message, key)


def _role(message):
    role = _get(message, "role")
    return str(getattr(role, "value", role))


def _text(obj):
    """Collect the textual content of a message without assuming its concrete type."""
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (list, tuple)):
        return "".join(_text(item) for item in obj)
    if isinstance(obj, dict):
        for key in ("content", "parts", "text"):
            if key in obj:
                return _text(obj[key])
        return ""
    for key in ("content", "parts", "text"):
        value = getattr(obj, key, None)
        if value is not None and not callable(value):
            return _text(value)
    if dataclasses.is_dataclass(obj):
        return _text(dataclasses.asdict(obj))
    return ""


def _render(messages, adapter=None):
    adapter = adapter or dspy.ChatAdapter()
    return History(messages=messages).format(adapter, QA)


TWO_TURNS = [
    {"question": "What is the capital of France?", "answer": "Paris"},
    {"question": "What is the capital of Germany?", "answer": "Berlin"},
]


def test_empty_history_renders_no_messages():
    # 0 recorded events -> 0 messages
    assert _render([]) == []


def test_single_turn_is_user_then_assistant():
    result = _render(TWO_TURNS[:1])
    assert isinstance(result, list)
    # 1 turn = 1 input side (user) + 1 output side (assistant)
    assert [_role(m) for m in result] == ["user", "assistant"]


def test_inputs_and_outputs_go_to_their_own_messages():
    user, assistant = _render(TWO_TURNS[:1])
    assert "What is the capital of France?" in _text(user)
    assert "Paris" not in _text(user)
    assert "Paris" in _text(assistant)
    assert "What is the capital of France?" not in _text(assistant)


def test_turns_keep_conversation_order():
    result = _render(TWO_TURNS)
    # 2 turns * 2 messages per turn = 4 messages
    assert [_role(m) for m in result] == ["user", "assistant", "user", "assistant"]
    expected = [
        "What is the capital of France?",
        "Paris",
        "What is the capital of Germany?",
        "Berlin",
    ]
    for message, value in zip(result, expected):
        assert value in _text(message)


def test_reversed_history_renders_reversed():
    result = _render(TWO_TURNS[::-1])
    # turn order is Germany, then France
    assert "Germany" in _text(result[0])
    assert "Berlin" in _text(result[1])
    assert "France" in _text(result[2])
    assert "Paris" in _text(result[3])


@pytest.mark.parametrize("count", [1, 3, 10])
def test_every_turn_is_rendered(count):
    turns = [{"question": f"question-{i}-end", "answer": f"answer-{i}-end"} for i in range(count)]
    result = _render(turns)
    # count turns * 2 messages per turn
    assert len(result) == 2 * count
    for i in range(count):
        # turn i occupies positions 2i (user) and 2i + 1 (assistant)
        assert f"question-{i}-end" in _text(result[2 * i])
        assert f"answer-{i}-end" in _text(result[2 * i + 1])


def test_repeated_turns_are_not_deduplicated():
    result = _render([TWO_TURNS[0], TWO_TURNS[0]])
    # 2 recorded turns * 2 = 4, even though the turns are identical
    assert len(result) == 4
    assert _text(result[0]) == _text(result[2])
    assert _text(result[1]) == _text(result[3])


def test_chat_adapter_field_syntax_is_used():
    user, assistant = _render(TWO_TURNS[:1], dspy.ChatAdapter())
    assert "[[ ## question ## ]]" in _text(user)
    assert "[[ ## answer ## ]]" in _text(assistant)


def test_json_adapter_field_syntax_is_used():
    _, assistant = _render(TWO_TURNS[:1], dspy.JSONAdapter())
    # JSONAdapter writes outputs as a JSON object keyed by output field name
    assert json.loads(_text(assistant)) == {"answer": "Paris"}


def test_format_does_not_mutate_history():
    history = History(messages=copy.deepcopy(TWO_TURNS))
    history.format(dspy.ChatAdapter(), QA)
    assert history.messages == TWO_TURNS


def test_format_is_repeatable():
    history = History(messages=copy.deepcopy(TWO_TURNS))
    adapter = dspy.ChatAdapter()
    first = history.format(adapter, QA)
    second = history.format(adapter, QA)
    assert [(_role(m), _text(m)) for m in first] == [(_role(m), _text(m)) for m in second]


# LOOKS WRONG: the class says every message entry should have keys from the signature, I would expect it to also allow recorded events such as REPL events, because `format` says those own their own action/observation representation.

# NOT SETTLED: a turn lacking some signature fields or carrying extra keys has no stated rendering; should those be omitted, filled with a placeholder, shown as they are, or rejected?
