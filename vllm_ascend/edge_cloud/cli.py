# SPDX-License-Identifier: Apache-2.0
"""Command-line entry for split inference, target calibration and trace replay."""

import argparse
import asyncio
import time


def build_parser():
    parser = argparse.ArgumentParser(prog="vllm-ascend-edge-cloud")
    roles = parser.add_subparsers(dest="role", required=True)
    cloud = roles.add_parser("cloud", help="Launch the shared multi-entry executor")
    edge = roles.add_parser("edge", help="Serve generations on one Ascend edge")
    profile = roles.add_parser("profile", help="Calibrate segment costs on the target TP group")
    replay = roles.add_parser("replay", help="Replay a token-ID trace or join saved results with NPU events")
    source = replay.add_mutually_exclusive_group(required=True)
    source.add_argument("--trace", help="Input JSONL of arrivals, prompts, cuts and SLOs")
    source.add_argument("--from-result", help="Previously saved client result for offline accounting")
    replay.add_argument("--backend", choices=["fixed-ab", "native"], default="fixed-ab")
    replay.add_argument("--edge", action="append", default=[], metavar="NAME=TCP_ENDPOINT")
    replay.add_argument("--native-url", default="http://127.0.0.1:8000/v1")
    replay.add_argument("--model", default="Qwen/Qwen3-0.6B")
    replay.add_argument("--output", required=True)
    replay.add_argument("--device-events", nargs="+", help="Cloud JSONL or all native rank JSONL files")
    replay.add_argument("--compare", help="Result for the other backend with matching workload")
    for role in (cloud, edge, profile):
        role.add_argument("--layout", required=True, help="Path to the Layout JSON configuration")
        role.add_argument("--model", default="Qwen/Qwen3-0.6B")
        role.add_argument("--revision")
        role.add_argument("--model-id", help="Shared checkpoint identity for local model paths")
        role.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16"])
        role.add_argument("--kv-resident-sessions", type=int, metavar="N",
                          help="Provision KV for at least N full contexts on this executor")
        role.add_argument("--device-memory-utilization", "--gpu-memory-utilization", dest="memory", type=float, default=0.9)
    for role in (edge, cloud):
        role.add_argument("--bind", required=True, help="ZeroMQ TCP bind endpoint")
        role.add_argument("--events", help="Write per-unit and device events as JSONL")
    for role in (cloud, edge, profile):
        role.add_argument("--tensor-parallel-size", type=int, default=1)
    cloud.add_argument("--cost-profile", help="Measured costs from the profile command")
    profile.add_argument("--output", required=True, help="Destination cost-table JSON")
    profile.add_argument("--shapes", help="JSONL of {stage, members: [{phase, count, start}]} or plan events")
    profile.add_argument("--warmup", type=int, default=2)
    profile.add_argument("--repeat", type=int, default=5)
    edge.add_argument("--cloud", required=True, help="Cloud TCP endpoint")
    edge.add_argument("--cuts", type=int, nargs="+", required=True,
                      help="Supported prefix depths (counts of completed layers)")
    edge.add_argument("--prefill-chunk", type=int, help="Additional per-chunk token limit")
    edge.add_argument("--edge-batching", action="store_true",
                      help="Batch ready same-cut prefixes and returned final-layer requests (up to 16 each)")
    edge.add_argument("--edge-prefix-batch", type=int, help="Override maximum requests per same-cut prefix call")
    edge.add_argument("--edge-tail-batch", type=int, help="Override maximum ready requests per final-layer call")
    cloud.add_argument("--lease-seconds", type=float, default=120)
    cloud.add_argument("--ingress-batch", type=int, default=1,
                       help="Maximum immediately available messages consumed before scheduling (default: 1)")
    edge.add_argument("--heartbeat-seconds", type=float, default=10)
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.role == "edge":
        default_limit = 16 if args.edge_batching else 1
        if args.edge_prefix_batch is None:
            args.edge_prefix_batch = default_limit
        if args.edge_tail_batch is None:
            args.edge_tail_batch = default_limit
        if min(args.edge_prefix_batch, args.edge_tail_batch) < 1:
            parser.error("edge batch limits must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.role == "replay":
        from vllm_ascend.edge_cloud.replay import replay
        asyncio.run(replay(args))
        return
    from vllm.entrypoints.serve.utils.api_utils import cli_env_setup
    cli_env_setup()
    from vllm_ascend.edge_cloud.executor import SegmentExecutor
    from vllm_ascend.edge_cloud.metrics import ControllerEventLog, EventLog, serving_heap
    from vllm_ascend.edge_cloud.profile import Costs, calibrate
    from vllm_ascend.edge_cloud.protocol import Layout
    from vllm_ascend.edge_cloud.transport import checkpoint_digest, checkpoint_key

    layout = Layout.load(args.layout)
    if args.kv_resident_sessions is not None:
        layout = layout.with_resident_sessions(args.kv_resident_sessions)
    entries = tuple(layout.cuts.index(c) for c in args.cuts) if args.role == "edge" else None
    engine = SegmentExecutor(args.model, layout, entries,
                             getattr(args, "tensor_parallel_size", 1),
                             args.dtype, args.revision, args.memory)
    try:
        digest = checkpoint_digest(engine.config.model_config)
        key = checkpoint_key(engine, digest)
        if args.role == "profile":
            calibrate(engine, key, args)
            return
        logger = ControllerEventLog if args.role == "cloud" and layout.trace_controller_pauses else EventLog
        with logger(args.events, async_writer=args.role == "cloud" and layout.async_event_writer) as observe:
            observe("configuration", role=args.role, platform="ascend", checkpoint=digest, model=args.model_id or args.model,
                    revision=args.revision, hardware=engine.rpc("hardware"),
                    max_model_len=layout.max_model_len, dtype=str(engine.config.model_config.dtype),
                    tp=engine.tp, layout=layout, memory_fraction=args.memory,
                    key=key, graph_keys=sorted(engine.graph_keys),
                    cycle_capture_seconds=engine.cycle_capture_seconds,
                    kv_full_context_capacity=(layout.blocks - 1) // layout.pages_per_full_context,
                    kv_cache_bytes_by_rank=engine.rpc("kv_cache_bytes") if args.events else None,
                    **({"ingress_batch": args.ingress_batch, "command_notify_hwm": engine.command_notify_hwm}
                       if args.role == "cloud" else
                       {"prefill_chunk": args.prefill_chunk, "edge_prefix_batch": args.edge_prefix_batch,
                        "edge_tail_batch": args.edge_tail_batch}))
            if args.role == "cloud":
                from vllm_ascend.edge_cloud.cloud import Cloud
                if layout.async_event_writer:
                    observe.flush()
                if layout.warm_cloud_mixed:
                    started = time.monotonic_ns()
                    reports = engine.rpc("warm_cloud_mixed")
                    observe("cloud_mixed_warmup", reports=reports, start_ns=started, end_ns=time.monotonic_ns())
                estimate = Costs.load(args.cost_profile, engine, key) if args.cost_profile else None
                cloud = Cloud(engine, key, estimate, observe, args.lease_seconds, args.ingress_batch)
                with serving_heap(layout.freeze_controller_gc, observe):
                    cloud.serve(args.bind)
            else:
                from vllm_ascend.edge_cloud.edge import Edge
                edge = Edge(engine, key, entries, args.cloud, args.prefill_chunk, observe, args.heartbeat_seconds,
                            args.edge_prefix_batch, args.edge_tail_batch)
                asyncio.run(edge.serve(args.bind))
    finally:
        engine.close()
