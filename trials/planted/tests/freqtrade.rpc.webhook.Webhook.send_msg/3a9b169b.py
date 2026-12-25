from unittest.mock import MagicMock

import pytest
import requests

from freqtrade.enums import RPCMessageType
from freqtrade.rpc.webhook import Webhook


URL = "https://webhook.invalid/hook"


@pytest.fixture
def http(monkeypatch):
    # Every requests call goes through Session.request, so nothing reaches the network.
    mock = MagicMock()
    mock.return_value.status_code = 200
    mock.return_value.ok = True
    monkeypatch.setattr(requests.sessions.Session, "request", mock)
    return mock


def make_webhook():
    config = {
        "webhook": {
            "enabled": True,
            "url": URL,
            "entry": {"value1": "Buying {pair}", "value2": "limit {limit}"},
        }
    }
    return Webhook(MagicMock(), config)


def entry_msg(pair, limit):
    return {"type": RPCMessageType.ENTRY, "pair": pair, "limit": limit}


def sent_url(sent):
    return sent.kwargs["url"] if "url" in sent.kwargs else sent.args[1]


def sent_payload(sent):
    return sent.kwargs.get("data") or sent.kwargs.get("json")


def test_send_msg_sends_one_request_to_configured_url(http):
    make_webhook().send_msg(entry_msg("ETH/BTC", 0.005))

    assert http.call_count == 1  # 1 message -> 1 send
    assert sent_url(http.call_args) == URL  # configured webhook URL


def test_send_msg_formats_template_with_message_values(http):
    make_webhook().send_msg(entry_msg("ETH/BTC", 0.005))

    assert sent_payload(http.call_args) == {
        "value1": "Buying ETH/BTC",  # "Buying {pair}", pair = ETH/BTC
        "value2": "limit 0.005",  # "limit {limit}", limit = 0.005
    }


def test_send_msg_formats_each_message_independently(http):
    webhook = make_webhook()
    webhook.send_msg(entry_msg("ETH/BTC", 0.005))
    webhook.send_msg(entry_msg("XRP/USDT", 1.25))

    assert http.call_count == 2  # 1 + 1
    assert sent_payload(http.call_args_list[0]) == {
        "value1": "Buying ETH/BTC",  # pair of first message
        "value2": "limit 0.005",  # limit of first message
    }
    assert sent_payload(http.call_args_list[1]) == {
        "value1": "Buying XRP/USDT",  # pair of second message
        "value2": "limit 1.25",  # limit of second message
    }


def test_send_msg_returns_none(http):
    result = make_webhook().send_msg(entry_msg("ETH/BTC", 0.005))

    assert result is None  # signature says -> None


# LOOKS WRONG: send_msg is documented as "Send a message to telegram channel", I would expect "Send a message to the configured webhook", because the class is Webhook and "handles all webhook communication".

# NOT SETTLED: the documentation does not define the delivery behaviour; should a message type with no configured template, or a failed delivery, be skipped, logged, retried or raised to the caller?
