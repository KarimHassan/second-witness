import asyncio

import numpy as np
import pytest

from src.channels.bus.queue import MessageBus


# The bus is documented to carry messages between channels and the agent.
# Counting them does not depend on their contents, so opaque objects are used.

def test_outbound_size_counts_each_published_message():
    async def scenario():
        bus = MessageBus()
        sizes = []
        for _ in range(5):
            await bus.publish_outbound(object())
            sizes.append(bus.outbound_size)
        return sizes

    sizes = asyncio.run(scenario())
    # After the k-th publish, k messages are pending: 1, 2, 3, 4, 5
    np.testing.assert_array_equal(sizes, [1, 2, 3, 4, 5])


def test_outbound_size_decreases_as_messages_are_consumed():
    async def scenario():
        bus = MessageBus()
        for _ in range(4):
            await bus.publish_outbound(object())
        sizes = []
        for _ in range(4):
            await bus.consume_outbound()
            sizes.append(bus.outbound_size)
        return sizes

    sizes = asyncio.run(scenario())
    # 4-1=3, 4-2=2, 4-3=1, 4-4=0
    np.testing.assert_array_equal(sizes, [3, 2, 1, 0])


def test_outbound_size_with_interleaved_publish_and_consume():
    async def scenario():
        bus = MessageBus()
        await bus.publish_outbound(object())
        await bus.publish_outbound(object())
        await bus.consume_outbound()
        await bus.publish_outbound(object())
        await bus.publish_outbound(object())
        await bus.consume_outbound()
        return bus.outbound_size

    # 2 - 1 + 2 - 1 = 2
    assert asyncio.run(scenario()) == 2


def test_outbound_size_is_zero_on_new_bus():
    async def scenario():
        return MessageBus().outbound_size

    # Nothing published, so nothing pending: 0
    assert asyncio.run(scenario()) == 0


def test_outbound_size_ignores_inbound_publishes():
    async def scenario():
        bus = MessageBus()
        await bus.publish_outbound(object())
        for _ in range(3):
            await bus.publish_inbound(object())
        return bus.outbound_size

    # 1 outbound; the 3 inbound messages are not outbound: 1
    assert asyncio.run(scenario()) == 1


def test_outbound_size_ignores_inbound_consumption():
    async def scenario():
        bus = MessageBus()
        await bus.publish_outbound(object())
        await bus.publish_outbound(object())
        await bus.publish_inbound(object())
        await bus.consume_inbound()
        return bus.outbound_size

    # 2 outbound, none of them consumed: 2
    assert asyncio.run(scenario()) == 2


def test_reading_outbound_size_does_not_remove_messages():
    async def scenario():
        bus = MessageBus()
        message = object()
        await bus.publish_outbound(message)
        first = bus.outbound_size
        second = bus.outbound_size
        received = await bus.consume_outbound()
        return first, second, received is message

    # 1 pending on both reads, and the message is still available afterwards
    assert asyncio.run(scenario()) == (1, 1, True)


def test_outbound_size_counts_repeated_message_each_time():
    async def scenario():
        bus = MessageBus()
        message = object()
        for _ in range(3):
            await bus.publish_outbound(message)
        return bus.outbound_size

    # Published 3 times, never consumed: 3 pending
    assert asyncio.run(scenario()) == 3


@pytest.mark.parametrize("published, consumed", [(1, 0), (10, 7), (1000, 1)])
def test_outbound_size_equals_published_minus_consumed(published, consumed):
    async def scenario():
        bus = MessageBus()
        for _ in range(published):
            await bus.publish_outbound(object())
        for _ in range(consumed):
            await bus.consume_outbound()
        return bus.outbound_size

    # 1-0=1, 10-7=3, 1000-1=999
    assert asyncio.run(scenario()) == published - consumed
