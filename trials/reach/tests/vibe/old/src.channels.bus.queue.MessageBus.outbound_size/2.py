import asyncio

import numpy as np
import pytest

from src.channels.bus.queue import MessageBus


# The bus is documented only to carry messages from producer to consumer,
# so opaque placeholder objects stand in for the message instances.


def test_outbound_size_new_bus_is_zero():
    async def scenario():
        bus = MessageBus()
        return bus.outbound_size

    assert asyncio.run(scenario()) == 0  # 0 published - 0 consumed = 0


@pytest.mark.parametrize("count", [1, 2, 7, 100])
def test_outbound_size_counts_each_published_message(count):
    async def scenario():
        bus = MessageBus()
        sizes = []
        for _ in range(count):
            await bus.publish_outbound(object())
            sizes.append(bus.outbound_size)
        return sizes

    # after the k-th publish: k - 0 = k pending
    np.testing.assert_array_equal(asyncio.run(scenario()), np.arange(1, count + 1))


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

    # 4-1=3, 4-2=2, 4-3=1, 4-4=0
    assert asyncio.run(scenario()) == [3, 2, 1, 0]


def test_outbound_size_tracks_interleaved_publish_and_consume():
    async def scenario():
        bus = MessageBus()
        await bus.publish_outbound(object())
        await bus.publish_outbound(object())
        first = bus.outbound_size
        await bus.consume_outbound()
        second = bus.outbound_size
        await bus.publish_outbound(object())
        await bus.publish_outbound(object())
        third = bus.outbound_size
        return first, second, third

    # 2; 2-1=1; 1+2=3
    assert asyncio.run(scenario()) == (2, 1, 3)


def test_outbound_size_ignores_inbound_messages():
    async def scenario():
        bus = MessageBus()
        for _ in range(3):
            await bus.publish_inbound(object())
        before = bus.outbound_size
        await bus.publish_outbound(object())
        await bus.consume_inbound()
        after = bus.outbound_size
        return before, after

    # outbound only: 0; then 1 (inbound publish and consume do not count)
    assert asyncio.run(scenario()) == (0, 1)


def test_outbound_size_reading_does_not_remove_messages():
    async def scenario():
        bus = MessageBus()
        message = object()
        await bus.publish_outbound(message)
        readings = (bus.outbound_size, bus.outbound_size)
        received = await bus.consume_outbound()
        return readings, received is message, bus.outbound_size

    # 1 pending on both reads; the same message is received; 1-1=0
    assert asyncio.run(scenario()) == ((1, 1), True, 0)


def test_outbound_size_is_independent_between_buses():
    async def scenario():
        first = MessageBus()
        second = MessageBus()
        await first.publish_outbound(object())
        return first.outbound_size, second.outbound_size

    # first: 1 published; second: 0 published
    assert asyncio.run(scenario()) == (1, 0)


def test_outbound_size_unchanged_while_consumer_waits_then_receives():
    async def scenario():
        bus = MessageBus()
        consumer = asyncio.create_task(bus.consume_outbound())
        await asyncio.sleep(0)
        waiting = bus.outbound_size
        message = object()
        await bus.publish_outbound(message)
        received = await asyncio.wait_for(consumer, timeout=1)
        return waiting, received is message, bus.outbound_size

    # nothing published: 0; after delivery: 1-1=0
    assert asyncio.run(scenario()) == (0, True, 0)
