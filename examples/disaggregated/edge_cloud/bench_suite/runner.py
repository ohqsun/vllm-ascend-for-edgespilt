# SPDX-License-Identifier: Apache-2.0
"""Start real services sequentially, replay one immutable trace on each."""

import asyncio
import json
import os
import platform
import shutil
import subprocess
import sys
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from .config import make_workload
from .results import export_case, save


def environment():
    versions = {}
    for pkg in ("torch", "torch-npu", "vllm", "vllm-ascend"):
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = None
    git = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                         capture_output=True, text=True) if shutil.which("git") else None
    return {"host": platform.node(), "python": platform.python_version(), "versions": versions,
            "git_head": git.stdout.strip() if git and git.returncode == 0 else None,
            "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES")}


def run(c, root):
    from transformers import AutoTokenizer
    from vllm_ascend.edge_cloud.protocol import Layout

    model = Path(c["model"]).expanduser().resolve(strict=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    root.mkdir(parents=True, exist_ok=False)
    save(root / "config.json", c)
    env = environment()
    save(root / "environment.json", env)
    expected = make_workload(c, tokenizer, root)
    for case in c["cases"]:
        run_dir = root / "cases" / case["id"]
        run_dir.mkdir(parents=True)
        layout = c["layout"] | case.get("cloud_layout", {})
        for side, value in (("edge", c["layout"]), ("cloud", layout)):
            path = run_dir / f"{side}-layout.json"
            save(path, value)
            Layout.load(path)
        design = {"suite": c["name"], "condition": case["id"], "case": case, "model": str(model),
                  "dtype": c["dtype"], "layout": layout, "edge_layout": c["layout"], "client_cuts": c["client_cuts"],
                  "groups": [[g["device"], g["cuts"]] for g in c["edge_groups"]], "cloud_devices": c["cloud_devices"],
                  "tp": len(c["cloud_devices"]), "repeats": c["repeats"], "delays_ms": c["one_way_ms"],
                  "workload": c["workload"], "environment": env}
        model_config = json.loads((model / "config.json").read_bytes())
        design["model_depth"] = model_config.get("num_hidden_layers")
        if "physical_cloud" in c:
            design["physical_cloud"] = c["physical_cloud"]
        save(run_dir / "design.json", design)
        run_case(c, case, run_dir, root, tokenizer, expected, model)
        export_case(run_dir, root / "results")


def run_case(c, case, dest, root, tokenizer, expected, model):
    from tests.e2e.edge_cloud.test_network_experiment import measure
    from tests.e2e.edge_cloud.test_tcp_baseline import ports, service, wait_until

    backend = case["backend"]
    groups = c["edge_groups"] if backend == "fixed-ab" else []
    target, link, *edge_ports = ports(2 + len(groups))
    addresses = {cut: f"tcp://127.0.0.1:{port}" for group, port in zip(groups, edge_ports, strict=True)
                 for cut in group["cuts"]}
    routes = [addresses[cut] for cut in c["client_cuts"]] if backend == "fixed-ab" else []
    cards = list(map(str, c["cloud_devices"]))
    tp = str(len(cards))
    fraction = str(c["memory_fraction"])
    with ExitStack() as stack:
        def launch(cmd, devices, label):
            return stack.enter_context(service(list(map(str, cmd)), devices, dest, label))

        if backend == "fixed-ab":
            cli = [sys.executable, "-m", "vllm_ascend.edge_cloud"]
            common = ["--model", model, "--dtype", c["dtype"], "--device-memory-utilization", fraction]
            logs = [dest / "cloud.jsonl"]
            servers = [launch([*cli, "cloud", *common, "--layout", dest / "cloud-layout.json", "--bind",
                               f"tcp://127.0.0.1:{target}", "--tensor-parallel-size", tp, "--events", logs[0],
                               "--ingress-batch", case.get("ingress_batch", 1)], cards, "cloud")]
            edge_logs = []
            for group, port in zip(groups, edge_ports, strict=True):
                label = f"edge{group['device']}"
                path = dest / (label + ".jsonl")
                edge_logs.append(path)
                cmd = [*cli, "edge", *common, "--layout", dest / "edge-layout.json", "--cuts", *group["cuts"],
                       "--bind", f"tcp://127.0.0.1:{port}", "--cloud", f"tcp://127.0.0.1:{link}",
                       "--events", path, "--edge-prefix-batch", case.get("prefix_batch", 1),
                       "--edge-tail-batch", case.get("tail_batch", 1)]
                if "prefill_chunk" in case:
                    cmd.extend(["--prefill-chunk", case["prefill_chunk"]])
                servers.append(launch(cmd, [str(group["device"])], label))
            wait_until(lambda: all(p.exists() and p.stat().st_size for p in logs + edge_logs), servers)
        else:
            ranks = dest / "ranks"
            logs = [ranks / f"rank-{i}.jsonl" for i in range(len(cards))]
            layout = c["layout"]
            cmd = ["vllm", "serve", model, "--served-model-name", "qwen-network", "--host", "127.0.0.1",
                   "--port", target, "--tensor-parallel-size", tp, "--dtype", c["dtype"],
                   "--max-model-len", layout["max_model_len"], "--max-num-batched-tokens", layout["tokens"][-1],
                   "--max-num-seqs", layout["sequences"][-1], "--gpu-memory-utilization", fraction,
                   "--no-enable-prefix-caching", "--worker-cls", "vllm_ascend.edge_cloud.native.TimedWorker",
                   "--additional-config", json.dumps({"edge_cloud_native_events": str(ranks)})]
            if case.get("native_mode", "eager") == "graph":
                cmd.extend(["--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}'])
            else:
                cmd.append("--enforce-eager")
            server = launch(cmd, cards, "native")

            def healthy():
                try:
                    with urlopen(f"http://127.0.0.1:{target}/health", timeout=1) as response:
                        return response.status == 200 and all(p.exists() and p.stat().st_size for p in logs)
                except (URLError, TimeoutError):
                    return False

            wait_until(healthy, [server])

        def replay(schedule, output):
            asyncio.run(measure(backend, target, link, routes, logs, dest, {}, expected, tokenizer,
                                0, c["repeats"], True, output, schedule, timeout=c["timeout_s"]))

        if c["warmup_tokens"]:
            replay([("warmup", root / "warmup.jsonl", 0)], c["warmup_tokens"])
        schedule = [(f"d{delay}-r{repeat}", root / "trace.jsonl", delay)
                    for repeat in range(1, c["repeats"] + 1) for delay in c["one_way_ms"]]
        replay(schedule, c["workload"].get("output_tokens"))
