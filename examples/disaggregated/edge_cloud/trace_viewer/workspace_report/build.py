# SPDX-License-Identifier: Apache-2.0
"""Build the measured Ascend concurrency and workspace report with Python 3.12+.

Run from the vllm-ascend checkout:
    python -m examples.disaggregated.edge_cloud.trace_viewer.workspace_report.build ../doc ../doc/report
"""

import argparse
import base64
import gzip
import hashlib
import json
import tarfile
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ...trace_export import export_trial, records

CAMPAIGN = {"p": "ascend-prepare-20261128", "u": "ascend-upload-overlap-20261128", "n": "ascend-prefill-ttft-20261125"}
# condition, caption, campaign, independent service starts, matching starting version
GROUPS = [
    ("notify", "计算并行 · 独立发段线程", "u", ["notify-a", "notify-b"], "ubase"),
    ("reuse", "预分配 batch 元数据缓冲区", "p", ["reuse"], "pbase"),
    ("ahead", "预分配并提前填充继承行", "p", ["ahead", "aheadcheck"], "pbase"),
    ("joint", "合并进度 RPC", "u", ["joint-a", "joint-b"], "ubase"),
    ("jointahead", "合并进度 RPC ＋ 提前填充", "u", ["joint-ahead-a", "joint-ahead-b"], "ubase"),
    ("ubase", "开始版本 · 上传实验", "u", ["base-a", "base-b"], "notify"),
    ("pbase", "开始版本 · 缓冲区实验", "p", ["base", "basecheck"], "reuse"),
    ("threadtrace", "诊断 · 独立发段线程", "u", ["trace-thread"], "basetrace"),
    ("basetrace", "诊断 · 原版上传", "u", ["trace-base"], "threadtrace"),
    ("hosttrace", "诊断 · 原版主机细分", "u", ["trace-host"], "basetrace"),
    ("jointtrace", "诊断 · 合并进度 RPC", "u", ["trace-joint"], "basetrace"),
    ("native48", "原生 vLLM · 48 序列", "n", ["native1024"], "notify"),
    ("native64", "原生 vLLM · 64 序列", "n", ["native64"], "notify"),
]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_chunk(output, key, data):
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    payload = base64.b64encode(gzip.compress(raw, compresslevel=3, mtime=0)).decode()
    (output / "data" / (key + ".js")).write_text(f'window.loadTimelineChunk("{key}","{payload}");', encoding="ascii")


def enrich(trace, trial, root):
    origin = int(trace["origin_ns"])

    def ms(ns):
        return (ns - origin) / 1e6

    wires = {r["wire_id"]: i for i, r in enumerate(read(trial / "result.json")["requests"])}
    actions = {(a["cycle"], a["stage"]): i for i, a in enumerate(trace["actions"])}
    extra = defaultdict(list)
    seen = {}
    refs = []
    packets = {}
    for lineno, e in enumerate(records(trial / "cloud.jsonl"), 1):
        k = e["kind"]

        def add(lane, a, b, ref=None, *, source_line=lineno):
            if b < a:
                raise ValueError((lane, a, b))
            if ms(b) >= 0 and ms(a) <= trace["duration_ms"]:
                extra[lane].append([ms(a), ms(b), source_line, ref])

        if k in ("plan", "completed"):
            act = e["action"]
            idx = actions[act["cycle"], ("A1", "A2", "A3", "B")[act["stage"]]]
            a = trace["actions"][idx]
            if k == "plan":
                a["planLine"] = lineno
                a["dispatchEnd"] = ms(e["launch_return_ns"])
            else:
                a["line"] = lineno
                a["meta"] = []
                for rank, r in enumerate(e["ranks"]):
                    a["meta"].append(
                        [
                            r.get(field)
                            for field in (
                                "rows_cpu_ns",
                                "metadata_submit_ns",
                                "prepare_stream_ms",
                                "ahead_submit_ns",
                                "inherited_prepared",
                            )
                        ]
                    )
                    if r.get("ahead_start_ns") is not None and r.get("ahead_end_ns") is not None:
                        add(f"ahead{rank}", r["ahead_start_ns"], r["ahead_end_ns"], idx)
        elif k == "host_launch_completed":
            cycle, stage = e["action"]
            idx = actions[cycle, ("A1", "A2", "A3", "B")[stage]]
            trace["actions"][idx]["hostDone"] = ms(e["ns"])
        elif k == "control_pass":
            for tag, a, b in (
                ("receive", "start_ns", "received_ns"),
                ("retire", "received_ns", "retired_ns"),
                ("admit", "retired_ns", "admitted_ns"),
                ("readyCheck", "admitted_ns", "ready_ns"),
                ("poll", "start_ns", "poll_end_ns"),
            ):
                if e.get(b) is not None:
                    add(tag, e[a], e[b])
        elif k == "ingress_cpu":
            for tag, a, b in e["spans"]:
                add("net_" + tag, a, b)
        elif k == "ingress":
            u = e["unit"]
            packets[u["request"]] = u["step"]
        elif k in ("ingress_batch", "progress_rpc"):
            i = len(refs)
            refs.append([[wires[w], packets[w]] for w in e["requests"]])
            add("progress" if k == "progress_rpc" else "rpc", e["start_ns"], e["submitted_ns"], i)
        elif k == "upload_ranks":
            member = [wires[e["request"]], e["step"]]
            for rank, r in enumerate(e["ranks"]):
                group = (rank, r["start_ns"], r["issued_ns"])
                if group in seen:
                    refs[seen[group]].append(member)
                    continue
                i = seen[group] = len(refs)
                refs.append([member])
                for tag, a, b in r["host"] + r["device"]:
                    add(f"r{rank}_{tag}", a, b, i)
    for lineno, e in enumerate(records(root / "edge.jsonl"), 1):
        if e["kind"] == "edge_batch" and e["members"][0]["request"] in wires:
            i = len(refs)
            refs.append([[wires[u["request"]], u["step"]] for u in e["members"]])
            extra[e["method"]].append([ms(e["start_ns"]), ms(e["end_ns"]), lineno, i])
    for lane in extra.values():
        lane.sort(key=lambda v: v[0])
    trace["extra"], trace["refs"] = extra, refs


def batch(job):
    docs, out, group, campaign, block, source = job
    base = docs / CAMPAIGN[campaign]
    archive = base / "raw" / (source + ".tar.gz")
    digest = sha(archive)
    if campaign == "p":
        metric = read(base / "metrics.json")
        expected = metric["hashes"][source]
        rows = metric["runs"][source]
    elif campaign == "u":
        info = read(base / "evidence" / (source + ".json"))
        expected, rows = info["sha256"], info["rows"]
    else:
        expected = read(base / "verification.json")["raw_sha256"][archive.name]
        rows = []
    assert expected == digest, source
    manifest = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with tarfile.open(archive) as tar:
            tar.extractall(root, filter="data")
        design = read(root / "design.json")
        trials = root / "trials" / ("native" if campaign == "n" else "fixed-ab")
        for trial in sorted(trials.glob("40rps-d10-r*")):
            rep = int(trial.name.rsplit("r", 1)[1])
            trace = export_trial(root, trial, design)
            split = campaign != "n"
            row = next((v for v in rows if v["rep"] == rep), {})
            if split:
                enrich(trace, trial, root)
                assert row["accuracy"]["exact_sequences"] == len(trace["requests"]) == 64
                assert abs(row["cloud_s"] * 1000 - trace["summary"]["cloud_ms"]) < 0.01
            key = f"{campaign}-{source}-r{rep}"
            gap = (
                sum(
                    g["end"] - g["start"]
                    for g in trace["gaps"]
                    if g["kind"] == "internal"
                    and trace["actions"][g["left"]]["cycle"] == trace["actions"][g["right"]]["cycle"]
                )
                if split
                else None
            )
            if split:
                prev = row.get("timing", {}).get("within_s", row.get("upload", {}).get("chain_s"))
                assert abs(gap - prev * 1000) < 0.02, (key, gap, prev)
            summary = trace["summary"]
            for r in trace["requests"]:
                r.pop("token_sent", None)
            prep = [max(v[1] for v in a["meta"]) / 1e6 for a in trace["actions"] if split and a["phase"] == "decode"]
            layout = design["layout"]
            metadata = dict(
                key=key,
                group=group,
                source=source,
                campaign=campaign,
                block=block,
                rep=rep,
                traceHash=trace["trace_sha256"],
                sha=digest,
                trial=trial.name,
                backend=trace["backend"],
                wall=trace["duration_ms"],
                cloud=summary["cloud_ms"],
                gap=gap,
                internal=summary["internal_gap_ms"],
                itl=summary["itl_ms"]["p95"],
                ttft=summary["ttft_ms"]["p95"],
                batch=len(trace["actions"]),
                meta=sum(prep) / len(prep) if prep else None,
                eligible=row.get("eligible"),
                error=summary["clock_error_us_max"],
                layout=layout,
                cuts=design["layout"]["cuts"],
            )
            trace["id"] = key
            write_chunk(out, key, trace)
            manifest.append(metadata)
    print(source, len(manifest), flush=True)
    return manifest


def save_manifest(docs, out, rows):
    history = read(docs / CAMPAIGN["p"] / "metrics.json")["runs"]["base"]
    host = read(docs / CAMPAIGN["u"] / "evidence" / "trace-host.json")["rows"][0]
    summary = host["upload"]
    measurements = {
        "historical": {
            key: sum(r["timing"][key] for r in history) / len(history)
            for key in ("before_recv_s", "before_upload_rpc_s")
        },
        "host_key": f"u-trace-host-r{host['rep']}",
        "recv": summary["recv_parts_s"],
        "rpc": summary["rpc_parts_s"],
        "recv_total": summary["before_recv_s"],
        "rpc_total": summary["before_rpc_s"],
    }
    if any(abs(sum(measurements[k].values()) - measurements[k + "_total"]) > 1e-6 for k in ("recv", "rpc")):
        raise ValueError("controller or RPC parts do not reconcile")
    manifest = dict(groups=GROUPS, rows=rows, ingress=measurements)
    (out / "data" / "manifest.js").write_text(
        "window.study=" + json.dumps(manifest, ensure_ascii=False, separators=(",", ":")) + ";", encoding="utf8"
    )


def main():
    from .hardware import export
    from .package import PROFILES, assemble

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("docs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    docs, out = args.docs.resolve(), args.output.resolve()
    (out / "data").mkdir(parents=True, exist_ok=True)
    jobs = [(docs, out, g, c, b, s) for g, _, c, sources, _ in GROUPS for b, s in enumerate(sources)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for result in pool.map(batch, jobs) for r in result]
    hashes = {r["traceHash"] for r in rows}
    assert len(hashes) == 1, hashes
    save_manifest(docs, out, rows)

    for mode in PROFILES:
        export(docs / CAMPAIGN["u"] / "evidence" / "profiles", out, mode)
    print(assemble(out), flush=True)


if __name__ == "__main__":
    main()
