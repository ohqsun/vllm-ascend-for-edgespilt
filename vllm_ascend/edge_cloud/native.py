# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Timing-only worker for the stock vllm serve scheduler, forward and sampler.

Select --worker-cls vllm_ascend.edge_cloud.native.TimedWorker and provide
--additional-config '{"edge_cloud_native_events":"/path/to/run"}'.
The directory receives one JSONL file per rank of a dedicated baseline run.
"""

import queue
import threading
from collections import deque
from pathlib import Path
from unittest.mock import patch

import msgspec
import torch

from vllm_ascend.worker.worker import NPUWorker

from .timing import EventClock
from .transport import checkpoint_digest


class NativeMeter:
    def __init__(self, worker, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self.stream = (path / f"rank-{worker.rank}.jsonl").open("xb")
        cfg = worker.vllm_config
        self.rank, self.device = worker.rank, worker.device
        self.write({"kind": "native_config", "rank": self.rank,
                    "tp": cfg.parallel_config.tensor_parallel_size,
                    "model": cfg.additional_config.get("edge_cloud_model_id", cfg.model_config.model),
                    "revision": cfg.model_config.revision,
                    "dtype": str(cfg.model_config.dtype), "max_model_len": cfg.model_config.max_model_len,
                    "platform": "ascend", "npu": torch.npu.get_device_name(self.device),
                    "checkpoint": checkpoint_digest(cfg.model_config),
                    "memory_fraction": cfg.cache_config.gpu_memory_utilization,
                    "prefix_caching": cfg.cache_config.enable_prefix_caching,
                    "token_limit": cfg.scheduler_config.max_num_batched_tokens,
                    "sequence_limit": cfg.scheduler_config.max_num_seqs,
                    "graphs": str(cfg.compilation_config.cudagraph_mode)})
        self.clock = EventClock(torch.npu.current_stream(self.device))
        self.replays = 0
        original_replay = torch.npu.NPUGraph.replay

        def observed_replay(graph, *args, **kwargs):
            result = original_replay(graph, *args, **kwargs)
            self.replays += 1
            return result

        # Only the dedicated benchmark worker installs this process-local probe.
        self.replay_probe = patch.object(torch.npu.NPUGraph, "replay", observed_replay)
        self.replay_probe.start()
        self.number = 0
        self.active = deque()
        self.queue = queue.Queue()
        self.writer = threading.Thread(target=self.collect, daemon=True)
        self.writer.start()

    def write(self, row):
        self.stream.write(msgspec.json.encode(row) + b"\n")
        self.stream.flush()

    def begin(self, scheduled):
        self.number += 1
        self.clock = self.clock.refresh_if_idle(torch.npu.current_stream(self.device))
        self.active.append((self.number, dict(scheduled.num_scheduled_tokens), {"initial_replays": self.replays}, self.clock))
        self.mark("forward_start")

    def mark(self, key):
        stamp = torch.npu.Event(enable_timing=True)
        stamp.record()
        # A queued forward belongs to the newest action, sampling retires the oldest.
        current = self.active[-1] if key.startswith("forward") else self.active[0]
        current[2][key] = stamp
        if key == "forward_end":
            current[2]["acl_replays"] = self.replays - current[2]["initial_replays"]

    def finish(self):
        self.mark("sample_end")
        self.queue.put(self.active.popleft())

    def collect(self):
        torch.npu.set_device(self.device)
        while (item := self.queue.get()) is not None:
            batch, tokens, stamps, clock = item
            stamps["sample_end"].synchronize()
            times = {}
            for region in ("forward", "sample"):
                start, end = stamps[region + "_start"], stamps[region + "_end"]
                times[region + "_start"] = clock.time_ns(start)
                times[region + "_end"] = times[region + "_start"] + round(start.elapsed_time(end) * 1e6)
            self.write({"kind": "native_batch", "batch": batch, "members": list(tokens),
                        "scheduled_tokens": tokens, "acl_replays": stamps["acl_replays"],
                        "rank": self.rank, "clock_error_ns": clock.error_ns, **times})

    def close(self):
        self.replay_probe.stop()
        self.queue.put(None)
        self.writer.join()
        self.stream.close()


class TimedWorker(NPUWorker):
    def load_model(self):
        super().load_model()
        cfg = self.vllm_config
        if (cfg.parallel_config.pipeline_parallel_size != 1
                or cfg.parallel_config.data_parallel_size != 1 or cfg.speculative_config is not None):
            raise ValueError("the baseline uses a single executor with fixed TP")
        if self.use_v2_model_runner or self.model_runner.ascend_config.enable_async_exponential:
            raise ValueError("the timed baseline requires the Ascend V1 runner with inline sampling")
        directory = cfg.additional_config.get("edge_cloud_native_events")
        if not directory:
            raise ValueError("set additional_config.edge_cloud_native_events to a fresh run directory")
        self.edge_cloud_meter = NativeMeter(self, directory)
        self.model_runner.edge_cloud_timing = self.edge_cloud_meter

    def shutdown(self):
        if (meter := getattr(self, "edge_cloud_meter", None)) is not None:
            meter.close()
            self.edge_cloud_meter = None
        super().shutdown()
