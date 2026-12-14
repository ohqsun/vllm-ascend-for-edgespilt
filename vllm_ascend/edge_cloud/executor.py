# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Launch an opt-in segment worker through vLLM's native uni/MP executors."""

import logging
import time

import msgspec

from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type, vllm_version_is
from vllm.v1.executor.abstract import Executor

from .protocol import Layout


class SegmentExecutor:
    def __init__(self, model: str, layout: Layout, entries: tuple[int, ...] | None,
                 tp: int = 1, dtype: str = "bfloat16", revision: str | None = None,
                 memory: float = 0.9):
        if current_platform.device_type != "npu" or not vllm_version_is("0.23.0"):
            raise ValueError("use vLLM 0.23.0 with the vLLM-Ascend plugin")
        if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3) or layout.block_size != 128:
            raise ValueError("the paged FIA partition uses A2/A3 and 128-token blocks")
        args = EngineArgs(
            model=model, revision=revision, dtype=dtype, tensor_parallel_size=tp,
            max_model_len=layout.max_model_len, block_size=layout.block_size,
            max_num_batched_tokens=layout.tokens[-1],
            max_num_seqs=min(layout.sequences[-1], layout.tokens[-1]),
            enable_prefix_caching=False, enforce_eager=True, enable_chunked_prefill=True,
            async_scheduling=False, gpu_memory_utilization=memory,
            worker_cls="vllm_ascend.edge_cloud.worker.SegmentWorker",
            distributed_executor_backend="mp" if entries is None or tp > 1 else "uni",
            additional_config={"edge_cloud": {
                "layout": msgspec.to_builtins(layout), "entries": entries,
            }},
        )
        self.config = args.create_engine_config()
        self.engine = Executor.get_class(self.config)(self.config)
        self.layout = layout
        self.tp = tp
        self.graph_keys = set()
        self.cycle_capture_seconds = None
        self.command_notify_hwm = None
        if entries is None and layout.frozen_cycle_graph:
            try:
                if layout.buffer_rpc_notices:
                    from .reader_wait import buffer_command_notices

                    self.command_notify_hwm = buffer_command_notices(self.engine.rpc_broadcast_mq, tp)
                started = time.monotonic()
                self.engine.collective_rpc("capture_cycles", timeout=300)
                self.cycle_capture_seconds = time.monotonic() - started
            except BaseException:
                self.close()
                raise
        if entries is None and layout.graph_shapes:
            supported = self.rpc("graph_candidates")
            common = set.intersection(*(set(keys) for keys in supported))
            for key in sorted(common):
                if not all(self.rpc("graph_room", key)):
                    continue
                try:
                    self.engine.collective_rpc("capture_graphs", args=([key],), timeout=180)
                except (RuntimeError, TimeoutError) as exc:
                    # A failed capture may invalidate a stream or HCCL communicator.
                    # Recreate all ranks before admitting any client requests.
                    logging.getLogger(__name__).warning("ACL graph %s failed; restarting eager ranks: %s", key, exc)
                    self.close()
                    self.graph_keys.clear()
                    self.engine = Executor.get_class(self.config)(self.config)
                    break
                self.graph_keys.add(key)

    def rpc(self, method, *args):
        return self.engine.collective_rpc(method, args=args)

    def submit(self, method, *args):
        # The native MP executor orders these commands with all subsequent RPCs.
        return self.engine.collective_rpc(method, args=args, non_block=True)

    def close(self):
        self.engine.shutdown()
