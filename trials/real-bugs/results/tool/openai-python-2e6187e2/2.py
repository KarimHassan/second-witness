import collections.abc
import contextlib
import inspect
import json

import httpx2
from openai._client import OpenAI
from openai.lib.responses_tool_runner import ResponsesToolRunner

MODEL = "test-model"
PROMPT = "hello"

MCP_TOOL = {
    "type": "mcp",
    "server_label": "docs",
    "server_url": "https://mcp.invalid/sse",
    "require_approval": "always",
}

APPROVAL_REQUEST = {
    "type": "mcp_approval_request",
    "id": "mcpr_1",
    "arguments": "{}",
    "name": "lookup",
    "server_label": "docs",
}

FINAL_MESSAGE = {
    "type": "message",
    "id": "msg_1",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "done", "annotations": []}],
}


def _response(index, output, tools):
    return {
        "id": f"resp_{index}",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": MODEL,
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": tools,
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "temperature": 1.0,
        "top_p": 1.0,
    }


def _client(outputs, tools=()):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        index = len(requests)
        assert index <= len(outputs), "more model requests than expected"
        return httpx2.Response(200, json=_response(index, outputs[index - 1], list(tools)))

    client = OpenAI(
        api_key="test-key",
        base_url="http://test.invalid/v1",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    return client, requests


def _mcp_setup():
    client, requests = _client([[APPROVAL_REQUEST], [FINAL_MESSAGE]], tools=[MCP_TOOL])
    params = {"model": MODEL, "input": PROMPT, "tools": [MCP_TOOL]}
    approvals = []

    def approve(request):
        approvals.append(request.id)
        return True

    return client, requests, params, approve, approvals


def test_iterate_returns_generator_without_requesting():
    client, requests = _client([[FINAL_MESSAGE]])
    turns = ResponsesToolRunner().iterate(client, {"model": MODEL, "input": PROMPT})

    assert isinstance(turns, collections.abc.Generator)
    # A generator that has not been advanced has done no turns: 0 requests
    assert len(requests) == 0
    turns.close()


def test_iterate_final_answer_is_one_turn():
    client, requests = _client([[FINAL_MESSAGE]])
    turns = list(ResponsesToolRunner().iterate(client, {"model": MODEL, "input": PROMPT}))

    # 1 model response with no tool calls = 1 complete turn
    assert len(turns) == 1
    # 1 turn = 1 request
    assert len(requests) == 1
    assert requests[0]["model"] == MODEL


def test_iterate_yields_before_acting_on_the_turn():
    client, requests, params, approve, _ = _mcp_setup()
    turns = ResponsesToolRunner().iterate(client, params, approve_mcp=approve)
    try:
        next(turns)
        # Only the request that produced this turn; nothing sent to run the tool
        assert len(requests) == 1
    finally:
        turns.close()


def test_iterate_advancing_processes_the_approved_call():
    client, requests, params, approve, approvals = _mcp_setup()
    with contextlib.closing(
        ResponsesToolRunner().iterate(client, params, approve_mcp=approve)
    ) as turns:
        next(turns)
        next(turns)

    # One approval request in turn 1, so one decision
    assert approvals == ["mcpr_1"]
    # turn 1 request + turn 2 request = 2
    assert len(requests) == 2
    replies = [
        item
        for item in requests[1]["input"]
        if isinstance(item, dict) and item.get("type") == "mcp_approval_response"
    ]
    assert len(replies) == 1
    assert replies[0]["approval_request_id"] == "mcpr_1"
    assert replies[0]["approve"] is True


def test_iterate_explicit_close_stops_further_work():
    client, requests, params, approve, _ = _mcp_setup()
    turns = ResponsesToolRunner().iterate(client, params, approve_mcp=approve)
    next(turns)
    turns.close()

    assert inspect.getgeneratorstate(turns) == inspect.GEN_CLOSED
    assert next(turns, None) is None
    # 1 request before close + 0 after = 1
    assert len(requests) == 1


def test_iterate_bare_break_leaves_retained_generator_open():
    client, requests, params, approve, _ = _mcp_setup()
    turns = ResponsesToolRunner().iterate(client, params, approve_mcp=approve)
    for _turn in turns:
        break
    try:
        assert inspect.getgeneratorstate(turns) == inspect.GEN_SUSPENDED
        # break does not advance: still 1 request
        assert len(requests) == 1
    finally:
        turns.close()


def test_iterate_contextlib_closing_closes_on_early_exit():
    client, requests, params, approve, _ = _mcp_setup()
    with contextlib.closing(
        ResponsesToolRunner().iterate(client, params, approve_mcp=approve)
    ) as turns:
        for _turn in turns:
            break

    assert inspect.getgeneratorstate(turns) == inspect.GEN_CLOSED
    # exit after the first turn: 1 request
    assert len(requests) == 1


# LOOKS WRONG: the docs for the synchronous `iterate` mention `aclose/aclosing`, but it returns a plain `Generator`, which has only `close` and works with `contextlib.closing`; the async names presumably belong to an async counterpart.

# NOT SETTLED: `max_steps` has no stated unit or limit behaviour; does it count model requests or tool-execution rounds, and does reaching it raise or just end the generator?
# NOT SETTLED: `supply_outputs` replaces the supplied-result set; on advancing, are calls with no supplied result executed locally or left unanswered?
