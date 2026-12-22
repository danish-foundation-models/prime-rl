import asyncio
from collections.abc import Sequence
from pathlib import Path

import zmq
import zmq.asyncio

from prime_rl.configs.shared import ZMQTransportConfig
from prime_rl.transports.batch.base import BatchReceiver, BatchSender
from prime_rl.transports.batch.types import MicroBatch


class ZMQBatchSender(BatchSender):
    def __init__(self, output_dir: Path, data_world_size: int, current_step: int, transport: ZMQTransportConfig):
        """ZMQ micro batch sender that publishes per-rank micro batches to the trainers.
        There is one sender (in the orchestrator process) for the entire data world.

        Each CP peer subscribes to the same data rank. Count subscriptions
        on the data channel itself so a separate ready message cannot race
        ahead of a slow subscriber.
        """
        super().__init__(output_dir, data_world_size)
        # Async context so ``send`` yields instead of blocking the orchestrator event loop
        self.context = zmq.asyncio.Context.instance()

        self.socket: zmq.asyncio.Socket = self.context.socket(zmq.XPUB)
        # Report duplicate subscriptions and unsubscriptions from CP peers.
        self.socket.setsockopt(zmq.XPUB_VERBOSER, 1)
        # Backpressure at the high-water mark. Dropping one step would
        # either hang the trainer or silently train on a different batch.
        self.socket.setsockopt(zmq.XPUB_NODROP, 1)
        self.socket.setsockopt(zmq.SNDHWM, transport.hwm)
        self.socket.bind(f"tcp://{transport.host}:{transport.port}")

        self._subscribers = {f"data_rank|{rank}|".encode(): 0 for rank in range(data_world_size)}
        self._expected = transport.subscribers_per_rank
        self.logger.debug(
            f"Initialized ZMQ micro batch sender (endpoint=tcp://{transport.host}:{transport.port} "
            f"subscribers_per_rank={self._expected} hwm={transport.hwm})"
        )
        self._current_step = current_step

    async def _wait_for_ready(self) -> None:
        while min(self._subscribers.values()) < self._expected or self.socket.getsockopt(zmq.EVENTS) & zmq.POLLIN:
            msg = await self.socket.recv()
            topic = msg[1:]
            if topic not in self._subscribers:
                raise ValueError(f"Unexpected trainer subscription {topic!r}")
            self._subscribers[topic] += 1 if msg[0] else -1
            if not 0 <= self._subscribers[topic] <= self._expected:
                raise RuntimeError(f"Unexpected subscriber count for {topic!r}, expected {self._expected} per rank")

    async def send(self, micro_batch_grid: list[list[MicroBatch]]) -> None:
        """Send grid of micro batches to the trainers."""
        assert len(micro_batch_grid) == self.data_world_size, "Number of micro batch lists must match data world size"
        for micro_batch_list in micro_batch_grid:
            assert len(micro_batch_list) == len(micro_batch_grid[0]), "All micro batch lists must have the same length"

        self.logger.debug(f"Sending micro batch grid for step {self._current_step}")
        await self.send_encoded([self.encoder.encode(micro_batch_list) for micro_batch_list in micro_batch_grid])

    async def _send_frame(self, frame: bytes | memoryview, flags: int = 0) -> None:
        # XPUB may be writable for another topic while this topic is full.
        # Retry only the pending frame, never replay a multipart prefix.
        while True:
            try:
                await self.socket.send(frame, flags=flags | zmq.DONTWAIT, copy=False)
                return
            except zmq.Again:
                await asyncio.sleep(0.01)

    async def send_encoded(self, buffers: Sequence[bytes | memoryview]) -> None:
        assert len(buffers) == self.data_world_size, "Number of buffers must match data world size"
        await self._wait_for_ready()
        step = str(self._current_step).encode()
        for topic, buffer in zip(self._subscribers, buffers, strict=True):
            await self._send_frame(topic + step, zmq.SNDMORE)
            await self._send_frame(buffer)
        self._current_step += 1

    def close(self) -> None:
        try:
            self.socket.close(linger=0)
        finally:
            self.logger.debug("Closed ZMQ micro batch sender")


class ZMQBatchReceiver(BatchReceiver):
    def __init__(self, output_dir: Path, data_rank: int, current_step: int, transport: ZMQTransportConfig):
        """One subscriber per trainer process, including each CP peer."""
        super().__init__(output_dir, data_rank)
        self.context = zmq.Context.instance()

        self.socket: zmq.Socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.RCVHWM, transport.hwm)
        self.socket.connect(f"tcp://{transport.host}:{transport.port}")

        self._topic = b"data_rank|" + str(data_rank).encode("utf-8") + b"|"
        self.socket.setsockopt(zmq.SUBSCRIBE, self._topic)

        self.poller = zmq.Poller()
        self.poller.register(self.socket, zmq.POLLIN)

        self.logger.debug(
            f"Initialized ZMQ micro batch receiver (endpoint=tcp://{transport.host}:{transport.port} hwm={transport.hwm})"
        )

        self._current_step = current_step

    def wait(self) -> None:
        self.poller.poll(timeout=None)

    def can_receive(self) -> bool:
        events = dict(self.poller.poll(timeout=0))
        return self.socket in events

    def receive(self) -> list[MicroBatch]:
        """Receive a micro batch from the orchestrator."""
        topic, payload = self.socket.recv_multipart(copy=False)
        expected = self._topic + str(self._current_step).encode()
        if topic.bytes != expected:
            raise RuntimeError(f"Out-of-order trainer batch {topic.bytes!r}, expected {expected!r}")
        micro_batches: list[MicroBatch] = self.decoder.decode(payload)
        self.logger.debug(f"Received {len(micro_batches)} micro batches for step {self._current_step}")
        self._current_step += 1
        return micro_batches

    def close(self) -> None:
        try:
            self.socket.close(linger=0)
        finally:
            self.logger.debug("Closed ZMQ micro batch receiver")
