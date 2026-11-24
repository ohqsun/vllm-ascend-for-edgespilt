# SPDX-License-Identifier: Apache-2.0
"""Paired TP experiment with an independent, bidirectional edge-to-cloud delay."""

import asyncio
import gc
import json
import math
import re
import time
from argparse import Namespace
from contextlib import ExitStack
from urllib.error import URLError
from urllib.request import urlopen

import pytest

from examples.disaggregated.edge_cloud.network_link import DelayLink
from examples.disaggregated.edge_cloud.network_workload import OUTPUT_TOKENS, write_traces
from vllm_ascend.edge_cloud.replay import device_accounting, run_trace

from .test_tcp_baseline import CLI, EXAMPLE, ports, service, wait_until


ARRIVAL_TOLERANCE_MS = {"p95": 10, "max": 50}


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def account_trial(paths, offsets, result, directory):
    # Keep just this trial's events and the original rank configuration. A
    # native timing writer may still be flushing when the HTTP stream ends.
    deadline = time.monotonic() + 30
    while True:
        snapshots = []
        for path, offset in zip(paths, offsets, strict=True):
            with path.open("rb") as stream:
                header = stream.readline()
                stream.seek(offset)
                content = stream.read()
            dest = directory / path.name
            dest.write_bytes(header + content)
            snapshots.append(dest)
        try:
            return device_accounting(snapshots, result)
        except ValueError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(.1)


def replay_in_thread(args):
    # The client and the link have separate event loops. A stalled service
    # cannot leave the benchmark waiting forever for a final token.
    return asyncio.run(asyncio.wait_for(run_trace(args), timeout=300))


async def measure(backend, target_port, link_port, edge_addr, event_paths, root,
                  traces, expected, tokenizer, delay, repeats):
    conditions = [("4rps", 0.0), ("40rps", delay), ("4rps", delay), ("40rps", 0.0)]
    for repeat in range(repeats + 1):
        offset = repeat % len(conditions)
        for rate, one_way in conditions[offset:] + conditions[:offset]:
            name = f"{rate}-d{one_way:g}-r{repeat}"
            directory = root / "trials" / backend / name
            directory.mkdir(parents=True)
            offsets = [p.stat().st_size for p in event_paths]
            args = Namespace(backend=backend, trace=traces[rate], model="qwen-network",
                             edge=[f"edge{i}={edge_addr}" for i in range(1, 5)],
                             native_url=f"http://127.0.0.1:{link_port}/v1")
            link = DelayLink(target_port, one_way, link_port)
            print(f"START {backend} {name}", flush=True)
            # Large vLLM/PyTorch object graphs live in the test process. A
            # cyclic collection holds the GIL for both the client and relay.
            gc.collect()
            was_enabled = gc.isenabled()
            gc.disable()
            try:
                async with link:
                    result = await asyncio.to_thread(replay_in_thread, args)
            finally:
                if was_enabled:
                    gc.enable()
                save(directory / "link.json", link.report())
            rows = result["requests"]
            assert len(rows) == len(expected) and {r["request"] for r in rows} == set(expected)
            for row, output in zip(rows, tokenizer.batch_decode([r["tokens"] for r in rows],
                                                                skip_special_tokens=True), strict=True):
                assert len(row["tokens"]) == OUTPUT_TOKENS
                match = re.match(r"\s*([+-]?\d+)\b", output)
                row["text"] = output
                row["expected_integer"] = expected[row["request"]]
                row["first_integer"] = int(match[1]) if match else None
            save(directory / "result.json", result)
            result["device"] = account_trial(event_paths, offsets, result, directory)
            save(directory / "result.json", result)
            report = link.report()
            assert not report["errors"] and report["connections"]
            for direction in ("upload", "download"):
                assert report[direction]["bytes"] > 0 and report[direction]["min_ms"] >= one_way
            print(f"DONE {backend} {name} cloud_ms={result['device']['cloud_npu_ms']:.2f}", flush=True)


def test_balanced_four_edge_network(tmp_path, pytestconfig, edge_cloud_target, edge_cloud_dtype, tp):
    if not pytestconfig.getoption("--edge-cloud-network-experiment"):
        pytest.skip("enable --edge-cloud-network-experiment for the multi-trace benchmark")
    from transformers import AutoTokenizer

    model, cards = edge_cloud_target
    delay = pytestconfig.getoption("--edge-cloud-one-way-ms")
    repeats = pytestconfig.getoption("--edge-cloud-repeats")
    assert math.isfinite(delay) and delay > 0 and repeats >= 1
    assert len(cards) >= tp + 1
    layout_path = EXAMPLE / "network-layout.json"
    layout = json.loads(layout_path.read_bytes())
    assert layout["cuts"] == [2, 4, 6, 8]
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    traces, expected = write_traces(tmp_path, tokenizer, layout["cuts"])
    save(tmp_path / "design.json", {"dtype": edge_cloud_dtype, "tp": tp, "layout": layout,
                                    "delays_ms": [0, delay], "repeats": repeats, "warmup_round": 0,
                                    "arrival_tolerance_ms": ARRIVAL_TOLERANCE_MS,
                                    "rates": list(traces), "visible_cards": cards[:1 + tp],
                                    "model": model, "memory_fraction": .9})
    cloud_port, edge_port, native_port, link_port = ports(4)
    cloud = f"tcp://127.0.0.1:{cloud_port}"
    edge = f"tcp://127.0.0.1:{edge_port}"
    wire = f"tcp://127.0.0.1:{link_port}"
    cloud_cards = cards[1:1 + tp]
    common = ["--model", model, "--layout", str(layout_path), "--dtype", edge_cloud_dtype,
              "--device-memory-utilization", "0.9"]
    events = tmp_path / "cloud.jsonl"
    edge_events = tmp_path / "edge.jsonl"
    with ExitStack() as stack:
        services = [
            stack.enter_context(service([*CLI, "cloud", *common, "--bind", cloud, "--tensor-parallel-size",
                                         str(tp), "--events", str(events)], cloud_cards, tmp_path, "cloud")),
            stack.enter_context(service([*CLI, "edge", *common, "--cuts", *map(str, layout["cuts"]),
                                         "--cloud", wire, "--bind", edge, "--events", str(edge_events)],
                                        cards[:1], tmp_path, "edge")),
        ]
        wait_until(lambda: all(f.exists() and f.stat().st_size for f in (events, edge_events)), services)
        asyncio.run(measure("fixed-ab", cloud_port, link_port, edge, [events], tmp_path,
                            traces, expected, tokenizer, delay, repeats))

    ranks = tmp_path / "ranks"
    native_events = [ranks / f"rank-{i}.jsonl" for i in range(tp)]
    cmd = ["vllm", "serve", model, "--served-model-name", "qwen-network", "--port", str(native_port),
           "--host", "127.0.0.1", "--max-model-len", str(layout["max_model_len"]),
           "--max-num-batched-tokens", str(layout["tokens"][-1]), "--max-num-seqs", str(layout["sequences"][-1]),
           "--dtype", edge_cloud_dtype, "--tensor-parallel-size", str(tp), "--gpu-memory-utilization", "0.9",
           "--enforce-eager", "--no-enable-prefix-caching", "--worker-cls", "vllm_ascend.edge_cloud.native.TimedWorker",
           "--additional-config", json.dumps({"edge_cloud_native_events": str(ranks)})]

    def healthy():
        try:
            with urlopen(f"http://127.0.0.1:{native_port}/health", timeout=1) as response:
                return response.status == 200 and all(p.exists() and p.stat().st_size for p in native_events)
        except (URLError, TimeoutError):
            return False

    with service(cmd, cloud_cards, tmp_path, "native") as server:
        wait_until(healthy, [server])
        asyncio.run(measure("native", native_port, link_port, edge, native_events, tmp_path,
                            traces, expected, tokenizer, delay, repeats))
    from examples.disaggregated.edge_cloud.network_summary import summarize

    summary = summarize(tmp_path)
    assert len(summary["conditions"]) == 4
    late = [(key, r["repeat"], backend, r[backend + "_lateness_ms"])
            for key, condition in summary["conditions"].items() for r in condition["rounds"]
            for backend in ("split", "native")
            if any(r[backend + "_lateness_ms"][p] > limit for p, limit in ARRIVAL_TOLERANCE_MS.items())]
    assert not late, late
