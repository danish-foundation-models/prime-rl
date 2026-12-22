import asyncio
import os
import random
from types import SimpleNamespace

import msgspec
import numpy as np
import pytest

from prime_rl.configs.shared import ZMQTransportConfig
from prime_rl.orchestrator.packing import BatchPacker
from prime_rl.transports.batch.types import EncodedTensor, MicroBatch, TrainingSample
from prime_rl.transports.batch.zmq import ZMQBatchReceiver, ZMQBatchSender


def _sample(length: int, rng: random.Random) -> TrainingSample:
    topk_ids = np.arange(length * 4, dtype=np.int32).reshape(length, 4)
    topk_logprobs = np.full((length, 4), -1.5, dtype=np.float32)
    return TrainingSample(
        token_ids=[rng.randrange(1000) for _ in range(length)],
        mask=[i % 3 == 0 for i in range(length)],
        logprobs=[-0.1] * length,
        temperatures=[1.0] * length,
        advantages=[0.5] * length,
        env_name="test-env",
        trace_id=f"t{length}",
        branch_index=0,
        sampler_topk_ids=EncodedTensor(dtype="int32", shape=[length, 4], data=topk_ids.tobytes()),
        sampler_topk_logprobs=EncodedTensor(dtype="float32", shape=[length, 4], data=topk_logprobs.tobytes()),
    )


@pytest.mark.parametrize("memfd", [False, True] if hasattr(os, "memfd_create") else [False])
def test_process_packing_matches_in_process_packing(monkeypatch, memfd):
    monkeypatch.setenv("PRIME_RL_PACK_MEMFD", str(int(memfd)))
    config = SimpleNamespace(
        seq_len=512,
        num_train_workers=2,
        pad_to_multiple_of=8,
        model=SimpleNamespace(name="/nonexistent/model"),  # falls back to token-count bin costs
        tokenizer=SimpleNamespace(trust_remote_code=False),
    )
    packer = BatchPacker(config)
    rng = random.Random(0)
    samples = [_sample(rng.randint(20, 400), rng) for _ in range(12)]
    for sample in samples[::2]:
        indices = np.flatnonzero(sample.mask).astype(np.int32)
        sample.sampler_topk_positions = indices.tobytes()
        for tensor in (sample.sampler_topk_ids, sample.sampler_topk_logprobs):
            array = np.frombuffer(tensor.data, dtype=tensor.dtype).reshape(tensor.shape)
            tensor.data = array[indices].tobytes()
            tensor.shape[0] = len(indices)
    try:
        buffers = asyncio.run(packer.pack_encoded(samples))
        if memfd:
            assert all(isinstance(buffer, memoryview) and buffer.readonly for buffer in buffers)
            # A second step must not overwrite live buffers from an asynchronous send.
            asyncio.run(packer.pack_encoded(samples[:3]))
    finally:
        packer.close()
    expected = packer.pack(samples)
    encoder = msgspec.msgpack.Encoder()
    assert buffers == [encoder.encode(micro_batches) for micro_batches in expected]
    decoded = msgspec.msgpack.Decoder(type=list[MicroBatch]).decode(buffers[0])
    assert decoded and all(len(mb.input_ids) % 8 == 0 for mb in decoded)


@pytest.mark.asyncio
async def test_zmq_waits_for_all_cp_subscriptions_and_checks_step(tmp_path, unused_tcp_port):
    transport = ZMQTransportConfig(host="127.0.0.1", port=unused_tcp_port, subscribers_per_rank=2, hwm=1)
    sender = ZMQBatchSender(tmp_path, 2, 10, transport)
    readers = []
    try:
        for rank in [0, 1, 0]:
            readers.append(ZMQBatchReceiver(tmp_path, rank, 10, transport))
        # A separate READY per data rank would release the first batch early.
        payload = memoryview(msgspec.msgpack.encode([]))
        first = asyncio.create_task(sender.send_encoded([payload, payload]))
        async with asyncio.timeout(10):
            while sum(sender._subscribers.values()) < 3 and not first.done():
                await asyncio.sleep(0.01)
            assert not first.done()
            readers.append(ZMQBatchReceiver(tmp_path, 1, 10, transport))
            await first
            for step in range(10, 14):
                if step != 10:
                    await sender.send_encoded([payload, payload])
                while not all(reader.can_receive() for reader in readers):
                    await asyncio.sleep(0.01)
                assert all(reader.receive() == [] for reader in readers)
            await sender.socket.send_multipart([b"data_rank|1|15", payload])
            while not readers[1].can_receive():
                await asyncio.sleep(0.01)
            with pytest.raises(RuntimeError, match="Out-of-order"):
                readers[1].receive()
    finally:
        for reader in readers:
            reader.close()
        sender.close()
