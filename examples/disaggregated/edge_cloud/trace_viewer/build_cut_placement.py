# SPDX-License-Identifier: Apache-2.0
"""Build a self-contained placement comparison with per-run full-duration resource traces."""

import argparse
import json
from pathlib import Path

from ..trace_analysis.cut_placement import CONDITIONS

HERE = Path(__file__).parent
NAMES = {
    "hetero": "异构 2/4/6/8",
    "single": "全切 2 · 单后缀",
    "routed": "全切 2 · 保留四段",
    "native": "历史原生 · 单批 1024 / 48",
}


def build(evidence, cache, output):
    data = json.loads((evidence / "summary.json").read_text(encoding="utf8"))
    runs = sorted(data["rounds"], key=lambda r: ([*CONDITIONS, "native"].index(r["condition"]), r["pair"]))
    rows, resources = [], []
    for i, r in enumerate(runs):
        native = r["condition"] == "native"
        row = {
            "condition": r["condition"],
            "run": r["run"],
            "source": r["source"],
            "round": r["pair"],
            "sha256": r["sha256"],
            "label": ("历史" if native else r["block"].upper() + " 组") + f" · R{r['rep']}",
            "archive": data["native_archive"] if native else "raw/" + r["source"] + ".tar.gz",
            "selected": not native and r["pair"] in data["included_pairs"],
            "accuracy": r["accuracy"]["exact_sequences"],
        }
        rows.append(
            {
                **row,
                **{
                    k: r[k]
                    for k in (
                        "ttft_p95_ms",
                        "itl_p95_ms",
                        "cloud_s",
                        "wall_s",
                        "arrival_p95_ms",
                        "arrival_max_ms",
                        "eligible",
                    )
                },
            }
        )
        payload = (cache / f"{r['source']}-r{r['rep']}.b64").read_text(encoding="ascii")
        resources.append(f'<script type="application/octet-stream" id="resource-{i}">{payload}</script>')
    schedule = (evidence / "schedule.log").read_text(encoding="utf8")
    order_by_block = {}
    for line in schedule.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1] == "START":
            condition, block = fields[2].rsplit("-", 1)
            if condition in CONDITIONS:
                order_by_block.setdefault(block, []).append(condition)
    dataset = {
        "orderByBlock": order_by_block,
        "cases": data["cases"],
        "order": list(NAMES),
        "names": NAMES,
        "rows": rows,
        "included": data["included_pairs"],
        "fingerprint": data["normalized_trace_sha256"],
        "resourceComparison": {
            "defaultCase": "hetero",
            "choices": list(NAMES),
            "match": {"hetero": "single", "single": "hetero", "routed": "hetero", "native": "hetero"},
            "note": "同一批 64 条请求、同一轮次槽位。各自从首条实际提交对齐，共用毫秒刻度。",
            "nativeNote": (
                "原生来自 11 月 25 日。使用相同请求、模型、TP4 和 1024 token / 48 序列上限。"
                "历史回放与本次实验分别计时，主对照只统计本次三组。"
            ),
        },
    }
    template = (HERE / "cut_placement.html").read_text(encoding="utf8")
    shared = (HERE / "prefill.html").read_text(encoding="utf8")
    start = shared.index('<section id="trace"')
    trace = shared[start : shared.index("</section>", start) + len("</section>")]
    trace = trace.replace("原生对照 · 同轮号", "对照条件 · 同槽位")
    trace = trace.replace("四条队列曲线按切分点 2、4、6、8\n              顺序记录", "队列曲线按当前布局的切分点记录")
    scripts = [
        (HERE / name).read_text(encoding="utf8") for name in ("timeline.js", "prefill_resources.js", "cut_placement.js")
    ]
    values = {
        "STYLE": (HERE / "prefill.css").read_text(encoding="utf8"),
        "TRACE": trace,
        "RUNS": "\n".join(resources),
        "DATA": json.dumps(dataset, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c"),
        "JS": "\n".join(scripts),
        "DATE": schedule.split("T", 1)[0],
    }
    for key, value in values.items():
        template = template.replace("{{" + key + "}}", value)
    output.write_text(template, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    build(args.evidence, args.cache, args.evidence / "index.html")
