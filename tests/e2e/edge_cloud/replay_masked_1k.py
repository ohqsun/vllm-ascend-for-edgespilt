"""Replay four balanced waves, with 1024 input and 1024 generated tokens."""
import argparse
import asyncio
import json
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from transformers import AutoTokenizer
from examples.disaggregated.edge_cloud.network_workload import write_traces
from tests.e2e.edge_cloud.test_network_experiment import measure
from tests.e2e.edge_cloud.test_tcp_baseline import ports, service, wait_until


def run(mode, root, model):
    root = root.resolve()
    root.mkdir()
    cuts = [2, 4, 6, 8]
    groups = [[0,[2,8]], [1,[4,6]]]
    layouts = {}
    for side in ("edge", "cloud"):
        layout = Path(__file__).resolve().parents[3] / "examples/disaggregated/edge_cloud/network-layout.json"
        config = json.loads(layout.read_bytes())
        config.update(max_model_len=2048, blocks=513)
        if side == "cloud":
            config.update(cycle_boundary="masked", frozen_cycle_graph=True)
        (root/f"{side}.json").write_text(json.dumps(config))
        layouts[side] = config
    design = dict(tp=4, layout=layouts["cloud"], edge_layout=layouts["edge"], client_cuts=cuts,
                  groups=groups, physical_cloud=[4,5,6,7], model=model, edge_prefix_batch=16,
                  edge_tail_batch=16, delays_ms=[10], dtype="float16", repeats=2)
    (root/"design.json").write_text(json.dumps(design))
    tok = AutoTokenizer.from_pretrained(model,local_files_only=True)
    traces, expected = write_traces(root,tok,cuts,prompt_tokens=1024,output_tokens=1024,rates=["40rps"])
    trace = traces["40rps"]
    rows = trace.read_bytes().splitlines(keepends=True)[:16]
    trace.write_bytes(b"".join(rows))
    assert Counter(json.loads(x)["cut"] for x in rows) == dict.fromkeys(cuts,4)
    warm = root/"warmup.jsonl"
    warm.write_text("".join(json.dumps(dict(json.loads(x),max_tokens=16))+"\n" for x in rows[:4]))
    target,link,*edge_ports = ports(4)
    url = lambda port: f"tcp://127.0.0.1:{port}"
    cloud_cards = ["2","3","4","5"]
    backend = {"masked":"fixed-ab","native":"native"}[mode]
    endpoints = [url(edge_ports[0]),url(edge_ports[1]),url(edge_ports[1]),url(edge_ports[0])]
    with ExitStack() as stack:
        if mode == "masked":
            cli = [sys.executable,"-m","vllm_ascend.edge_cloud"]
            common = ["--model",model,"--dtype","float16","--device-memory-utilization","0.9"]
            logs = [root/"cloud.jsonl"]
            servers = [stack.enter_context(service([*cli,"cloud",*common,"--layout",str(root/"cloud.json"),
                       "--bind",url(target),"--tensor-parallel-size","4","--events",str(logs[0])],cloud_cards,root,"cloud"))]
            for (card,assigned),port in zip(groups,edge_ports,strict=True):
                servers.append(stack.enter_context(service([*cli,"edge",*common,"--layout",str(root/"edge.json"),
                    "--cuts",*map(str,assigned),"--bind",url(port),"--cloud",url(link),"--edge-batching",
                    "--events",str(root/f"edge{card}.jsonl")],[str(card)],root,f"edge{card}")))
            wait_until(lambda: all(p.exists() and p.stat().st_size for p in [*logs,root/"edge0.jsonl",root/"edge1.jsonl"]),servers)
        else:
            ranks = root/"ranks"
            logs = [ranks/f"rank-{i}.jsonl" for i in range(4)]
            cmd = ["vllm","serve",model,"--served-model-name","qwen-network","--port",str(target),
                   "--host","127.0.0.1","--max-model-len","2048","--max-num-batched-tokens","64",
                   "--max-num-seqs","16","--dtype","float16","--tensor-parallel-size","4",
                   "--gpu-memory-utilization","0.9","--no-enable-prefix-caching","--enforce-eager",
                   "--worker-cls","vllm_ascend.edge_cloud.native.TimedWorker",
                   "--additional-config",json.dumps({"edge_cloud_native_events":str(ranks)})]
            server = stack.enter_context(service(cmd,cloud_cards,root,"native"))
            def healthy():
                try:
                    with urlopen(f"http://127.0.0.1:{target}/health",timeout=1) as response:
                        return response.status == 200 and all(p.exists() and p.stat().st_size for p in logs)
                except (URLError,TimeoutError):
                    return False
            wait_until(healthy,[server])
        for count,schedule in [(16,[("warmup",warm,0.)]),
                               (1024,[(f"40rps-d10-r{i}",trace,10.) for i in (1,2)])]:
            asyncio.run(measure(backend,target,link,endpoints,logs,root,traces,expected,tok,10,2,True,count,schedule))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("masked", "native"))
    parser.add_argument("output", type=Path, help="New directory for service logs and measurements")
    parser.add_argument("--model", required=True, help="Local Qwen3-0.6B checkpoint")
    args = parser.parse_args()
    run(args.mode, args.output, str(Path(args.model).resolve()))
