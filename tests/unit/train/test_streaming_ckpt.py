import weakref
from pathlib import Path

import torch
from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
from torch.distributed.checkpoint.state_dict_loader import load as dcp_load
from torch.distributed.checkpoint.state_dict_saver import save as dcp_save

from prime_rl.trainer.streaming_dcp import SequentialFileSystemReader, StreamingFileSystemWriter
from prime_rl.trainer.utils import trim_process_memory


def test_streaming_writer_round_trips_tensors_and_bytes(tmp_path: Path):
    expected = {
        "w0": torch.arange(1024, dtype=torch.float32).reshape(32, 32),
        "w1": torch.linspace(-1.0, 1.0, 512, dtype=torch.bfloat16),
        "meta": {"step": 6, "tag": "munin-2.1"},
    }
    ckpt_dir = tmp_path / "step_6"
    dcp_save(expected, storage_writer=StreamingFileSystemWriter(ckpt_dir), no_dist=True)

    loaded = {
        "w0": torch.empty_like(expected["w0"]),
        "w1": torch.empty_like(expected["w1"]),
        "meta": {"step": 0, "tag": ""},
    }
    dcp_load(loaded, checkpoint_id=ckpt_dir, no_dist=True)

    assert torch.equal(loaded["w0"], expected["w0"])
    assert torch.equal(loaded["w1"], expected["w1"])
    assert loaded["meta"] == expected["meta"]

    # Force both the in-memory and large-record paths on the same checkpoint.
    reader = SequentialFileSystemReader(ckpt_dir)
    reader.max_record_bytes = 3000
    loaded["w0"].zero_()
    loaded["w1"].zero_()
    loaded["meta"] = {"step": 0, "tag": ""}
    dcp_load(loaded, storage_reader=reader, no_dist=True)
    assert torch.equal(loaded["w0"], expected["w0"])
    assert torch.equal(loaded["w1"], expected["w1"])
    assert loaded["meta"] == expected["meta"]


def test_streaming_writer_does_not_retain_staged_tensors_during_save(tmp_path: Path):
    """Regression test for PyTorch 2.13's FileSystemWriter._write_files_from_queue bug
    where tensor_dict retains every staged CPU tensor until the entire .distcp file closes."""
    refs: list[weakref.ref] = []

    class TrackingPlanner(DefaultSavePlanner):
        def resolve_data(self, write_item):
            data = super().resolve_data(write_item)
            if isinstance(data, torch.Tensor):
                # Return a fresh staging tensor (mimicking GPU->CPU copy) so we can verify
                # the writer drops it before resolving the next tensor.
                staged = data.clone()
                if refs:
                    # Previous staged tensors must already be collectible (not pinned in tensor_dict).
                    assert all(r() is None for r in refs), "previous staged tensor still retained in writer!"
                refs.append(weakref.ref(staged))
                return staged
            return data

    state = {f"layer_{i}": torch.ones(256, dtype=torch.float32) * i for i in range(6)}
    ckpt_dir = tmp_path / "stream_check"
    dcp_save(
        state,
        storage_writer=StreamingFileSystemWriter(ckpt_dir),
        planner=TrackingPlanner(),
        no_dist=True,
    )
    assert len(refs) == 6
    assert all(r() is None for r in refs)


def test_trim_process_memory_runs_cleanly():
    trim_process_memory()
