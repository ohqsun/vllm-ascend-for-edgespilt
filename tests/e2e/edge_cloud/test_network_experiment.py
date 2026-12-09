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
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pytest

from examples.disaggregated.edge_cloud.network_link import DelayLink
from examples.disaggregated.edge_cloud.network_workload import OUTPUT_TOKENS, write_traces
from vllm_ascend.edge_cloud.protocol import Layout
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


def replay_in_thread(args, timeout):
    # The client and the link have separate event loops. A stalled service
    # cannot leave the benchmark waiting forever for a final token.
    return asyncio.run(asyncio.wait_for(run_trace(args), timeout=timeout))


def trial_order(traces, delay, repeats, timeline):
    if timeline:
        yield "warmup", traces["warmup"], 0.0
        for one_way in (delay, 0.0):
            yield f"40rps-d{one_way:g}-r1", traces["40rps"], one_way
        return
    conditions = [("4rps", 0.0), ("40rps", delay), ("4rps", delay), ("40rps", 0.0)]
    for repeat in range(repeats + 1):
        offset = repeat % len(conditions)
        for rate, one_way in conditions[offset:] + conditions[:offset]:
            yield f"{rate}-d{one_way:g}-r{repeat}", traces[rate], one_way


async def measure(backend, target_port, link_port, edge_addr, event_paths, root,
                  traces, expected, tokenizer, delay, repeats, timeline, output_tokens, schedule=None, timeout=None):
    endpoints = [edge_addr] * 4 if isinstance(edge_addr, str) else edge_addr
    edge_routes = [f"edge{i}={addr}" for i, addr in enumerate(endpoints, 1)]
    for name, trace, one_way in (schedule or trial_order(traces, delay, repeats, timeline)):
        directory = root / "trials" / backend / name
        directory.mkdir(parents=True)
        offsets = [p.stat().st_size for p in event_paths]
        args = Namespace(backend=backend, trace=trace, model="qwen-network",
                         edge=edge_routes,
                         native_url=f"http://127.0.0.1:{link_port}/v1")
        link = DelayLink(target_port, one_way, link_port,
                         trace_path=directory / "link-chunks.jsonl" if timeline else None)
        print(f"START {backend} {name}", flush=True)
        # Large vLLM/PyTorch object graphs live in the test process. A
        # cyclic collection holds the GIL for both the client and relay.
        gc.collect()
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            async with link:
                result = await asyncio.to_thread(replay_in_thread, args, timeout or (1800 if timeline else 300))
        finally:
            if was_enabled:
                gc.enable()
            save(directory / "link.json", link.report())
        rows = result["requests"]
        workload = [json.loads(line) for line in trace.read_bytes().splitlines() if line.strip()]
        limits = {r["request"]: r["max_tokens"] for r in workload}
        ids = set(limits)
        assert len(rows) == len(ids) and {r["request"] for r in rows} == ids
        for row, output in zip(rows, tokenizer.batch_decode([r["tokens"] for r in rows],
                                                            skip_special_tokens=True), strict=True):
            assert len(row["tokens"]) == (output_tokens or limits[row["request"]])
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
    native_mode = pytestconfig.getoption("--edge-cloud-native-mode")
    case = pytestconfig.getoption("--edge-cloud-chunk-case")
    timeline = bool(case) or pytestconfig.getoption("--edge-cloud-128-timeline")
    if not (timeline or pytestconfig.getoption("--edge-cloud-network-experiment")):
        pytest.skip("enable --edge-cloud-network-experiment for the multi-trace benchmark")
    from transformers import AutoTokenizer

    model, cards = edge_cloud_target
    delay = pytestconfig.getoption("--edge-cloud-one-way-ms")
    repeats = pytestconfig.getoption("--edge-cloud-repeats")
    prefix_batch = pytestconfig.getoption("--edge-cloud-prefix-batch")
    tail_batch = pytestconfig.getoption("--edge-cloud-tail-batch")
    assert min(prefix_batch, tail_batch) >= 1
    assert math.isfinite(delay) and delay > 0 and repeats >= 1
    assert len(cards) >= tp + 1
    profile = pytestconfig.getoption("--edge-cloud-layout-dir")
    edge_layout_path = Path(profile).resolve() / "edge.json" if profile else EXAMPLE / "network-layout.json"
    layout_path = Path(profile).resolve() / "cloud.json" if profile else edge_layout_path
    edge_layout = json.loads(edge_layout_path.read_bytes())
    layout = json.loads(layout_path.read_bytes())
    edge_sequences = pytestconfig.getoption("--edge-cloud-edge-sequence-limit")
    entry_tokens = pytestconfig.getoption("--edge-cloud-entry-tokens")
    stage_tokens = pytestconfig.getoption("--edge-cloud-stage-tokens")
    stage_sequences = pytestconfig.getoption("--edge-cloud-stage-sequences")
    if profile:
        if any((edge_sequences is not None, entry_tokens, stage_tokens, stage_sequences)):
            raise pytest.UsageError("choose a layout directory or individual stage and entry overrides")
        edge_cfg, cloud_cfg = Layout.load(edge_layout_path), Layout.load(layout_path)
        assert (edge_cfg.cuts, edge_cfg.entry_upload_limits, edge_cfg.max_model_len) == (
            cloud_cfg.cuts, cloud_cfg.entry_upload_limits, cloud_cfg.max_model_len)
    if edge_sequences is not None or entry_tokens:
        sequences = edge_layout["sequences"]
        if edge_sequences is not None:
            sequences = [*sequences[:-1], edge_sequences]
        edge_layout = {**edge_layout, "sequences": sequences}
        if entry_tokens:
            edge_layout.update(tokens=entry_tokens, upload_tokens=entry_tokens)
        edge_layout_path = tmp_path / "edge-layout.json"
        save(edge_layout_path, edge_layout)
        Layout.load(edge_layout_path)
    resident_sessions = pytestconfig.getoption("--edge-cloud-kv-resident-sessions")
    if stage_tokens or stage_sequences or entry_tokens:
        layout = {**layout, "tokens": stage_tokens or layout["tokens"],
                  "sequences": stage_sequences or layout["sequences"],
                  "upload_tokens": edge_layout.get("upload_tokens") or edge_layout["tokens"]}
        layout_path = tmp_path / "cloud-layout.json"
        save(layout_path, layout)
        Layout.load(layout_path)
    if resident_sessions is not None:
        # The service CLI sizes the physical pool. Record its expected effective
        # layouts so the experiment can verify actual rank configuration later.
        edge_blocks = Layout.load(edge_layout_path).with_resident_sessions(resident_sessions).blocks
        cloud_blocks = Layout.load(layout_path).with_resident_sessions(resident_sessions).blocks
        edge_layout = {**edge_layout, "blocks": edge_blocks}
        layout = {**layout, "blocks": cloud_blocks}
    client_cuts = pytestconfig.getoption("--edge-cloud-client-cuts") or layout["cuts"]
    if len(client_cuts) != 4 or not set(client_cuts).issubset(layout["cuts"]):
        raise pytest.UsageError("all four logical clients need a cut provided by the service layout")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    output_tokens = 128 if timeline else OUTPUT_TOKENS
    traces, expected = write_traces(tmp_path, tokenizer, client_cuts, prompt_tokens=128 if timeline else None,
                                   output_tokens=output_tokens, rates=["40rps"] if timeline else None)
    cap = None if case in (None, "native") or case.endswith("default") else int(case.split("-")[1])
    ingress = 16 if case and case.startswith("batch-") else 1
    fill_decode = pytestconfig.getoption("--edge-cloud-fill-single-decode")
    if fill_decode and (len(layout["cuts"]) != 1 or case != "batch-default"):
        raise pytest.UsageError("decode fill comparison needs a batch-default single-suffix replay")
    cloud_cli = [CLI[0], str(Path(__file__).with_name("fill_decode_cloud.py"))] if fill_decode else CLI
    save(tmp_path / "design.json", {"dtype": edge_cloud_dtype, "tp": tp, "layout": layout, "edge_layout": edge_layout,
                                    "fill_decode_max_wait_ms": 100 if fill_decode else 0,
                                    "kv_resident_sessions": resident_sessions, "delays_ms": [delay] if case else [0, delay],
                                    "repeats": repeats if case or not timeline else 1,
                                    "warmup_round": "warmup" if timeline else 0,
                                    "native_mode": native_mode, "condition": case, "client_cuts": client_cuts, "prefill_chunk": cap, "ingress_batch": ingress,
                                    "edge_prefix_batch": prefix_batch, "edge_tail_batch": tail_batch,
                                    "input_tokens_per_request": 128 if timeline else None,
                                    "output_tokens_per_request": output_tokens,
                                    "arrival_tolerance_ms": ARRIVAL_TOLERANCE_MS,
                                    "rates": list(traces), "visible_cards": cards[:1 + tp],
                                    "model": model, "memory_fraction": .9})
    if timeline:
        traces["warmup"] = tmp_path / "warmup.jsonl"
        traces["warmup"].write_bytes(b"".join(traces["40rps"].read_bytes().splitlines(keepends=True)[:4]))
    schedule = None
    if case:
        schedule = [("warmup", traces["warmup"], 0.0)]
        schedule.extend((f"40rps-d{delay:g}-r{i}", traces["40rps"], delay) for i in range(1, repeats + 1))
    cloud_port, edge_port, native_port, link_port = ports(4)
    cloud = f"tcp://127.0.0.1:{cloud_port}"
    edge = f"tcp://127.0.0.1:{edge_port}"
    wire = f"tcp://127.0.0.1:{link_port}"
    cloud_cards = cards[1:1 + tp]
    common = ["--model", model, "--dtype", edge_cloud_dtype,
              "--device-memory-utilization", "0.9"]
    if resident_sessions is not None:
        common.extend(("--kv-resident-sessions", str(resident_sessions)))
    events = tmp_path / "cloud.jsonl"
    edge_events = tmp_path / "edge.jsonl"
    if case != "native":
        cloud_options = ["--ingress-batch", str(ingress)] if ingress > 1 else []
        edge_options = ["--prefill-chunk", str(cap)] if cap else []
        edge_options.extend(("--edge-prefix-batch", str(prefix_batch), "--edge-tail-batch", str(tail_batch)))
        launched = time.monotonic()
        with ExitStack() as stack:
            services = [
                stack.enter_context(service([*cloud_cli, "cloud", *common, "--layout", str(layout_path),
                                             "--bind", cloud, "--tensor-parallel-size",
                                             str(tp), "--events", str(events), *cloud_options], cloud_cards, tmp_path, "cloud")),
                stack.enter_context(service([*CLI, "edge", *common, "--layout", str(edge_layout_path),
                                             "--cuts", *map(str, layout["cuts"]),
                                             "--cloud", wire, "--bind", edge, "--events", str(edge_events), *edge_options],
                                            cards[:1], tmp_path, "edge")),
            ]
            wait_until(lambda: all(f.exists() and f.stat().st_size for f in (events, edge_events)), services)
            save(tmp_path / "fixed-ab-startup.json", {"service_ready_s": time.monotonic() - launched})
            asyncio.run(measure("fixed-ab", cloud_port, link_port, edge, [events], tmp_path,
                                traces, expected, tokenizer, delay, repeats, timeline, output_tokens, schedule))

    ranks = tmp_path / "ranks"
    native_events = [ranks / f"rank-{i}.jsonl" for i in range(tp)]
    cmd = ["vllm", "serve", model, "--served-model-name", "qwen-network", "--port", str(native_port),
           "--host", "127.0.0.1", "--max-model-len", str(layout["max_model_len"]),
           "--max-num-batched-tokens", str(layout["tokens"][-1]), "--max-num-seqs", str(layout["sequences"][-1]),
           "--dtype", edge_cloud_dtype, "--tensor-parallel-size", str(tp), "--gpu-memory-utilization", "0.9",
           "--no-enable-prefix-caching", "--worker-cls", "vllm_ascend.edge_cloud.native.TimedWorker",
           "--additional-config", json.dumps({"edge_cloud_native_events": str(ranks)})]

    if native_mode == "graph":
        cmd.extend(["--compilation-config", json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY"})])
    else:
        cmd.append("--enforce-eager")

    def healthy():
        try:
            with urlopen(f"http://127.0.0.1:{native_port}/health", timeout=1) as response:
                return response.status == 200 and all(p.exists() and p.stat().st_size for p in native_events)
        except (URLError, TimeoutError):
            return False

    if case in (None, "native"):
        launched = time.monotonic()
        with service(cmd, cloud_cards, tmp_path, "native") as server:
            wait_until(healthy, [server])
            save(tmp_path / "native-startup.json", {"service_ready_s": time.monotonic() - launched})
            asyncio.run(measure("native", native_port, link_port, edge, native_events, tmp_path,
                                traces, expected, tokenizer, delay, repeats, timeline, output_tokens, schedule))
    if case:
        return
    if timeline:
        from examples.disaggregated.edge_cloud.network_summary import paired_round

        comparisons = {}
        for one_way in (delay, 0.0):
            name = f"40rps-d{one_way:g}-r1"
            split, native = (json.loads((tmp_path / "trials" / backend / name / "result.json").read_bytes())
                             for backend in ("fixed-ab", "native"))
            comparisons[name] = paired_round(split, native, tp)
        save(tmp_path / "comparisons.json", comparisons)
        for result in comparisons.values():
            for backend in ("split", "native"):
                assert all(result[backend + "_lateness_ms"][p] <= limit for p, limit in ARRIVAL_TOLERANCE_MS.items())
        return
    from examples.disaggregated.edge_cloud.network_summary import summarize

    summary = summarize(tmp_path)
    assert len(summary["conditions"]) == 4
    late = [(key, r["repeat"], backend, r[backend + "_lateness_ms"])
            for key, condition in summary["conditions"].items() for r in condition["rounds"]
            for backend in ("split", "native")
            if any(r[backend + "_lateness_ms"][p] > limit for p, limit in ARRIVAL_TOLERANCE_MS.items())]
    assert not late, late
