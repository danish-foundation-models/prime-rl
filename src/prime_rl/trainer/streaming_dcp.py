"""Bounded-memory PyTorch DCP I/O for large, sharded training checkpoints.

Upstream PyTorch 2.13's ``filesystem._write_files_from_queue`` unconditionally
appends every staged CPU tensor into ``tensor_dict[write_item.index.fqn] = tensor``
even when ``serialization_format == SerializationFormat.TORCH_SAVE`` (where
``tensor_dict`` is never used). That defeats ``_OverlappingCpuLoader``'s
streaming threshold and holds the entire rank checkpoint (~180 GiB/node on 8t)
simultaneously in host RAM during ``dcp_save``.
"""

from __future__ import annotations

import os
import queue
import threading
from dataclasses import replace
from io import BytesIO, UnsupportedOperation

import torch
from torch.distributed.checkpoint import filesystem as dcp_filesystem
from torch.distributed.checkpoint.filesystem import FileSystemReader, FileSystemWriter, SerializationFormat
from torch.distributed.checkpoint.planner import LoadPlan, LoadPlanner, SavePlanner, WriteItemType
from torch.distributed.checkpoint.storage import WriteResult
from torch.futures import Future


class SequentialFileSystemReader(FileSystemReader):
    """Read DCP records in file order and keep torch.load's zip seeks off Lustre."""

    max_record_bytes = 128 * 1024**2

    def read_data(self, plan: LoadPlan, planner: LoadPlanner) -> Future[None]:
        # PyTorch groups by file but otherwise follows the state dict order.
        # The streaming writer stores tensors by size, so those orders differ.
        def location(item):
            info = self.storage_data[item.storage_index]
            return info.relative_path, info.offset

        return super().read_data(replace(plan, items=sorted(plan.items, key=location)), planner)

    def _slice_file(self, file, sinfo):
        if sinfo.length > self.max_record_bytes:
            return super()._slice_file(file, sinfo)
        file.seek(sinfo.offset)
        data = file.read(sinfo.length)
        if len(data) != sinfo.length:
            raise EOFError(f"Short DCP read from {sinfo.relative_path} at offset {sinfo.offset}")
        return BytesIO(data)


def _streaming_write_files_from_queue(
    create_stream,
    file_queue: queue.Queue,
    result_queue: queue.Queue,
    planner: SavePlanner,
    transforms,
    inflight_threshhold: int,
    use_fsync: bool,
    thread_count: int,
    serialization_format: SerializationFormat,
) -> None:
    if serialization_format == SerializationFormat.SAFETENSORS:
        dcp_filesystem._write_files_from_queue(
            create_stream=create_stream,
            file_queue=file_queue,
            result_queue=result_queue,
            planner=planner,
            transforms=transforms,
            inflight_threshhold=inflight_threshhold,
            use_fsync=use_fsync,
            thread_count=thread_count,
            serialization_format=serialization_format,
        )
        return

    try:
        while True:
            file_name, storage_key, write_items = file_queue.get_nowait()
            custom_backend_name = torch._C._get_privateuse1_backend_name()
            custom_device_mod = getattr(torch, custom_backend_name, None)
            if (
                thread_count == 1
                and (torch.cuda.is_available() or (custom_device_mod and custom_device_mod.is_available()))
                and inflight_threshhold > 0
            ):
                loader = dcp_filesystem._OverlappingCpuLoader(
                    planner.resolve_data,
                    inflight_threshhold=inflight_threshhold,
                )
            else:
                loader = dcp_filesystem._SerialCpuLoader(planner.resolve_data)

            tensor_w = [wi for wi in write_items if wi.type != WriteItemType.BYTE_IO]
            for write_item in tensor_w:
                loader.add(dcp_filesystem._item_size(write_item), write_item)
            loader.start_loading()

            bytes_w = [wi for wi in write_items if wi.type == WriteItemType.BYTE_IO]
            write_results: list[WriteResult] = []

            with create_stream(file_name, "wb") as stream:
                for write_item in bytes_w:
                    data = planner.resolve_data(write_item)
                    write_results.append(
                        dcp_filesystem._write_item(
                            transforms,
                            stream,
                            data,
                            write_item,
                            storage_key,
                            serialization_format,
                        )
                    )

                for tensor, write_item in loader.values():
                    if not tensor.is_cpu:
                        raise AssertionError("Tensor must be on CPU")
                    write_results.append(
                        dcp_filesystem._write_item(
                            transforms,
                            stream,
                            tensor,
                            write_item,  # type: ignore[arg-type]
                            storage_key,
                            serialization_format,
                        )
                    )
                    del tensor

                if use_fsync:
                    try:
                        os.fsync(stream.fileno())
                    except (AttributeError, UnsupportedOperation):
                        os.sync()
                stream.close()
            result_queue.put(write_results)
    except queue.Empty:
        pass


class StreamingFileSystemWriter(FileSystemWriter):
    """``FileSystemWriter`` that streams ``TORCH_SAVE`` tensors without retaining
    them in host RAM."""

    def _write_data(
        self,
        planner: SavePlanner,
        file_queue: queue.Queue,
    ) -> Future[list[WriteResult]]:
        result_queue: queue.Queue = queue.Queue()
        threads = []
        for _ in range(1, self.thread_count):
            t = threading.Thread(
                target=_streaming_write_files_from_queue,
                args=(
                    self.fs.create_stream,
                    file_queue,
                    result_queue,
                    planner,
                    self.transforms,
                    self.per_thread_copy_ahead,
                    self.sync_files,
                    self.thread_count,
                    self.serialization_format,
                ),
            )
            t.start()
            threads.append(t)

        _streaming_write_files_from_queue(
            create_stream=self.fs.create_stream,
            file_queue=file_queue,
            result_queue=result_queue,
            planner=planner,
            transforms=self.transforms,
            inflight_threshhold=self.per_thread_copy_ahead,
            use_fsync=self.sync_files,
            thread_count=self.thread_count,
            serialization_format=self.serialization_format,
        )

        for t in threads:
            t.join()

        res: list[WriteResult] = []
        try:
            while True:
                res += result_queue.get_nowait()
        except queue.Empty:
            fut: Future[list[WriteResult]] = Future()
            fut.set_result(res)
            return fut
