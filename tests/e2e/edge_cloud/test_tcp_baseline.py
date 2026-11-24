# SPDX-License-Identifier: Apache-2.0
"""Linux target smoke test through real TCP sockets and the native HTTP API."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pytest

from vllm_ascend.edge_cloud.replay import device_accounting

EXAMPLE = Path(__file__).resolve().parents[3] / "examples/disaggregated/edge_cloud"
CLI = [sys.executable, "-m", "vllm_ascend.edge_cloud"]


def ports(count):
    with ExitStack() as stack:
        result = []
        for _ in range(count):
            sock = stack.enter_context(socket.socket())
            sock.bind(("127.0.0.1", 0))
            result.append(sock.getsockname()[1])
        return result


@contextmanager
def service(command, cards, directory, name):
    log = directory / (name + ".log")
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=",".join(cards),
               VLLM_WORKER_MULTIPROC_METHOD="spawn")
    with log.open("wb") as output:
        proc = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
        try:
            yield proc, log
        finally:
            if proc.poll() is None:
                # Let the controller drain its sockets and shut down its TP workers.
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def wait_until(check, services, seconds=600):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        for proc, log in services:
            if proc.poll() is not None:
                pytest.fail(f"{log.name} exited with {proc.returncode}\n" + log.read_text(errors="replace")[-5000:])
        if check():
            return
        time.sleep(.25)
    pytest.fail("target service timed out: " + ", ".join(str(log) for _, log in services))


def invoke(*args):
    subprocess.run([*CLI, *map(str, args)], check=True, timeout=600)


def test_same_trace_over_tcp_and_native_http(tmp_path, edge_cloud_target, edge_cloud_dtype, tp):
    model, cards = edge_cloud_target
    if len(cards) < tp + 1:
        pytest.skip(f"requires one edge NPU and {tp} separate cloud NPU(s)")
    cloud_cards = cards[1:1 + tp]
    cloud_port, edge_port, http_port = ports(3)
    cloud = f"tcp://127.0.0.1:{cloud_port}"
    edge = f"tcp://127.0.0.1:{edge_port}"
    uri = f"http://127.0.0.1:{http_port}"
    memory_fraction = "0.9"
    layout_path = EXAMPLE / "layout.json"
    cuts = json.loads(layout_path.read_text())["cuts"]
    shared = ["--model", model, "--layout", str(layout_path),
              "--device-memory-utilization", memory_fraction, "--dtype", edge_cloud_dtype]
    trace = EXAMPLE / "arrivals.jsonl"
    events = tmp_path / "cloud.jsonl"
    edge_events = tmp_path / "edge.jsonl"
    # Preserve first-use observations and compare the next identical trace
    # with both servers already exercised. Each replay gets new wire IDs.
    prefixes = ("first-", "")
    split = tmp_path / "split.json"
    with ExitStack() as stack:
        running = [
            stack.enter_context(service([*CLI, "cloud", *shared, "--bind", cloud,
                                         "--tensor-parallel-size", str(tp),
                                         "--events", str(events)], cloud_cards, tmp_path, "cloud")),
            stack.enter_context(service([*CLI, "edge", *shared, "--cuts", *map(str, cuts),
                                          "--cloud", cloud, "--bind", edge, "--events", str(edge_events)],
                                         cards[:1], tmp_path, "edge")),
        ]
        wait_until(lambda: all(f.exists() and f.stat().st_size for f in (events, edge_events)), running)
        endpoints = [arg for i in range(1, 5) for arg in ("--edge", f"edge{i}={edge}")]
        for prefix in prefixes:
            invoke("replay", "--trace", trace, "--output", tmp_path / f"{prefix}split.json",
                   "--device-events", events, *endpoints)
    comparison = tmp_path / "comparison.json"
    ranks = tmp_path / "ranks"
    rank_logs = [ranks / f"rank-{rank}.jsonl" for rank in range(tp)]
    cmd = ["vllm", "serve", model, "--served-model-name", "qwen-test", "--port", str(http_port),
           "--host", "127.0.0.1", "--max-model-len", "256", "--max-num-batched-tokens", "7",
           "--max-num-seqs", "7", "--tensor-parallel-size", str(tp), "--dtype", edge_cloud_dtype,
           "--gpu-memory-utilization", memory_fraction, "--enforce-eager", "--no-enable-prefix-caching",
           "--worker-cls", "vllm_ascend.edge_cloud.native.TimedWorker",
           "--additional-config", json.dumps({"edge_cloud_native_events": str(ranks)})]

    def healthy():
        try:
            with urlopen(uri + "/health", timeout=1) as response:
                return response.status == 200
        except (URLError, TimeoutError):
            return False

    with service(cmd, cloud_cards, tmp_path, "native") as server:
        wait_until(healthy, [server])
        for prefix in prefixes:
            invoke("replay", "--backend", "native", "--model", "qwen-test", "--native-url", uri + "/v1",
                   "--trace", trace, "--output", tmp_path / f"{prefix}native.json")
        client_results = [json.loads((tmp_path / f"{prefix}native.json").read_bytes()) for prefix in prefixes]

        def logged():
            try:
                for client_result in client_results:
                    device_accounting(rank_logs, client_result)
                return True
            except (FileNotFoundError, ValueError):
                return False

        wait_until(logged, [server], seconds=30)
        mismatches = {}
        for prefix in prefixes:
            output = tmp_path / f"{prefix}comparison.json"
            invoke("replay", "--from-result", tmp_path / f"{prefix}native.json", "--device-events", *rank_logs,
                   "--compare", tmp_path / f"{prefix}split.json", "--output", output)
            outcome = json.loads(output.read_bytes())["comparison"]
            mismatches[prefix or "warm"] = outcome["token_mismatch_requests"]

    result = json.loads(comparison.read_bytes())
    split_result = json.loads(split.read_bytes())
    assert result["trace_sha256"] == split_result["trace_sha256"]
    assert split_result["device"]["configuration"]["tp"] == tp
    assert {rank["rank"] for rank in result["device"]["configuration"]} == set(range(tp))
    assert len(result["requests"]) == 4 and result["device"]["cloud_npu_ms"] > 0
    assert not any(mismatches.values()), mismatches
