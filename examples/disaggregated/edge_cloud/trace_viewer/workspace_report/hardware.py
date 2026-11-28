# SPDX-License-Identifier: Apache-2.0
"""Export TP0 hardware-clock windows, independently reconciled with the profiler analysis."""

import json
import re
from decimal import Decimal
from pathlib import Path

from .build import read, sha, write_chunk


def export(path, out, mode):
    import gzip

    proof = read(path / f"{mode}.overlap.json")
    archive = path / f"{mode}.trace.json.gz"
    assert sha(archive) == proof["trace_sha256"]
    streams = proof["streams"]
    with gzip.open(archive, "rt", encoding="utf8") as fp:
        raw = json.load(fp, parse_float=Decimal)
    events = raw["traceEvents"] if isinstance(raw, dict) else raw
    hw = set(proof["process_names"])
    tids = {}
    for e in events:
        if str(e.get("pid")) in hw and e.get("ph") == "M" and e["name"] == "thread_name":
            m = re.search(r"\bStream\s+(\d+)\b", str(e["args"]["name"]), re.I)
            if m:
                tids[e["pid"], e["tid"]] = int(m[1])
    dma = []
    kernels = []
    for i, e in enumerate(events):
        if e.get("ph") != "X" or str(e.get("pid")) not in hw:
            continue
        stream = tids.get((e["pid"], e["tid"]))
        if stream not in (streams["upload"], streams["compute"]):
            continue
        name = e["name"]
        typ = e.get("args", {}).get("Task Type", "")
        if stream == streams["upload"] and name in proof["upload_names"] and typ == "PCIE_DMA_SQE":
            rows = dma
        elif (
            stream == streams["compute"]
            and name in proof["kernel_names"]
            and re.search(r"ai[_ ]?core|ai[_ ]?vector|aiv|mix_aic|\baic\b", typ, re.I)
        ):
            rows = kernels
        else:
            continue
        a = int(Decimal(str(e["ts"])) * 1000)
        dur = int(Decimal(str(e["dur"])) * 1000)
        if dur > 0:
            rows.append([a, a + dur, name, i])
    dma.sort()
    kernels.sort()
    assert len(dma) == proof["upload_count"] and len(kernels) == proof["compute_count"], (mode, len(dma), len(kernels))
    origin = min(dma[0][0], kernels[0][0])
    hits = []
    j = 0
    for i, (a, b, _, _) in enumerate(dma):
        while j < len(kernels) and kernels[j][1] <= a:
            j += 1
        k = j
        while k < len(kernels) and kernels[k][0] < b:
            left, right = max(a, kernels[k][0]), min(b, kernels[k][1])
            if right > left:
                hits.append([left - origin, right - origin, i, k])
            k += 1
    assert abs(sum(b - a for a, b, *_ in hits) / 1000 - proof["overlap_us"]) < 0.002
    for row in dma + kernels:
        row[0] -= origin
        row[1] -= origin
    write_chunk(
        out,
        "hw-" + mode,
        dict(
            origin=str(origin),
            dma=dma,
            kernels=kernels,
            hits=hits,
            streams=streams,
            span=max(dma[-1][1], kernels[-1][1]),
            total=proof["upload_us"],
            overlap=proof["overlap_us"],
            source=archive.name,
        ),
    )


if __name__ == "__main__":
    import sys

    for name in ("trace-thread", "trace-base", "trace-joint"):
        export(Path(sys.argv[1]), Path(sys.argv[2]), name)
