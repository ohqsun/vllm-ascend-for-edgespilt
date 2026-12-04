# SPDX-License-Identifier: Apache-2.0
"""Profile a warmed four-stage graph separately from performance measurements."""
import argparse
import json
from pathlib import Path

import torch
import torch_npu

from vllm_ascend.edge_cloud.executor import SegmentExecutor
from vllm_ascend.edge_cloud.protocol import Action, Layout, Work


@torch.inference_mode()
def profile_replay(worker, destination):
    """One real row joins at each entrance, with holes at each reserved boundary."""
    cap = worker.cycles[0]
    with torch.npu.stream(worker.compute):
        units, commands = [], []
        for stage in range(4):
            u = Work(str(stage), 1, stage, 3 + stage, 1, "decode", True)
            units.append(u)
            pair = tuple(torch.full((1, worker.width), 0.01 * (stage + 1), device=worker.device,
                                    dtype=worker.dtype) for _ in range(2))
            ready = torch.npu.Event()
            ready.record()
            worker.inputs[u.request] = pair, ready
            commands.append((Action(1, stage, tuple(units), stage), tuple((1 + k,) for k in range(stage + 1))))
        refs = cap.stage(worker, commands)
        if cap.boundary == "reserved":
            assert cap.output_rows == [0, 4, 8, 12]
        cap.graph.replay()
        torch.npu.synchronize()
        timings = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(50)]
        for start, stop in timings:
            start.record()
            cap.graph.replay()
            stop.record()
        torch.npu.synchronize()
        samples = [start.elapsed_time(stop) for start,stop in timings]
        profiler = torch_npu.profiler
        # Only replay is inside the capture window. Input staging and D2H are outside.
        with profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            on_trace_ready=profiler.tensorboard_trace_handler(str(Path(destination)/f"rank{worker.rank}"),
                                                             analyse_flag=False),
            experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1),
        ):
            cap.graph.replay()
            torch.npu.synchronize()
        assert refs
        return {"rank":worker.rank, "device_ms":samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("destination")
    parser.add_argument("--boundary", choices=("masked", "reserved"), required=True)
    args = parser.parse_args()
    layout = Layout((2,4,6,8), (16,32,48,64), (4,8,12,16), blocks=65, max_model_len=256,
                    frozen_cycle_graph=True, cycle_boundary=args.boundary)
    engine = SegmentExecutor(args.model, layout, None, 4, dtype="float16")
    try:
        ranks = engine.engine.collective_rpc(profile_replay, args=(args.destination,), timeout=300)
        (Path(args.destination)/"replay-times.json").write_text(json.dumps(ranks))
    finally:
        engine.close()
