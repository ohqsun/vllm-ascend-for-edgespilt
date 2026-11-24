# SPDX-License-Identifier: Apache-2.0
"""Build a single-file, offline experimental report with independently selectable replays."""

import argparse
import ast
import base64
import hashlib
import json
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from ..trace_export import read_json
from .batching_data import CASES, file_digest, prepare, selected_trials


def implementation(evidence):
    """Read the measured source snapshot and locate the routines shown in the report."""
    version = read_json(evidence / "source-ids.json")["src"]
    modules = {"edge_batch.py": ("_take",), "worker.py": ("edge_prefix_batch", "edge_tail_batch"),
               "edge.py": ("device_step",), "cli.py": ("build_parser",)}
    output = {}
    with tarfile.open(evidence / "runtime-source.tar.gz", "r:gz") as archive:
        for name, names in modules.items():
            path = "vllm_ascend/edge_cloud/" + name
            # The runtime archive can come from a CRLF checkout. Show and verify the Git blob.
            data = archive.extractfile(path).read().replace(b"\r\n", b"\n")
            header = f"blob {len(data)}\0".encode()
            blob = hashlib.sha1(header + data, usedforsecurity=False).hexdigest()
            if blob != version["blobs"][path]:
                raise ValueError(f"measured source checksum differs for {path}")
            source = data.decode("utf-8")
            ranges = {n.name: [min([n.lineno] + [d.lineno for d in n.decorator_list]), n.end_lineno]
                      for n in ast.walk(ast.parse(source)) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                      and n.name in names}
            if set(ranges) != set(names):
                raise ValueError(f"measured routine missing in {path}")
            output[name] = {"path": path, "blob": blob, "code": source, "ranges": ranges}
    return {"git": version["git"], "modules": output}


def render(evidence, cache, output):
    source = Path(__file__).resolve().parent
    summary = read_json(evidence / "qualified-summary.json")
    index = read_json(cache / "runs.json")
    chosen = {f"{case}-{ordinal}": (case, ordinal, row)
              for trials in selected_trials(summary).values() for case, ordinal, row in trials}
    if index["trace_sha256"] != summary["trace_sha256"] or set(index["runs"]) != set(chosen):
        raise ValueError("timeline index differs from the qualified experiment")
    metadata = {"summary": summary, "index": index, "verification": read_json(evidence / "verification.json"),
                "environment": read_json(evidence / "environment.json"), "suffix": read_json(evidence / "suffix-audit-all.json"),
                "implementation": implementation(evidence)}
    html = (source / "batching.html").read_text(encoding="utf-8")
    markers = {"/*__STYLE__*/": "batching.css", "/*__TIMELINE__*/": "timeline.js",
               "/*__REQUEST__*/": "request_view.js", "/*__SUMMARY__*/": "batching_summary.js", "/*__APP__*/": "batching_view.js"}
    for marker, filename in markers.items():
        if html.count(marker) != 1:
            raise ValueError(f"missing or repeated template marker {marker}")
        html = html.replace(marker, (source / filename).read_text(encoding="utf-8"))
    if html.count("__METADATA__") != 1 or html.count("<!--__TRACES__-->") != 1:
        raise ValueError("incomplete HTML template")
    html = html.replace("__METADATA__", json.dumps(metadata, ensure_ascii=False, allow_nan=False,
                                                  separators=(",", ":")).replace("<", "\\u003c"))
    head, tail = html.split("<!--__TRACES__-->")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, mode="wb", delete=False) as handle:
        temp = Path(handle.name)
    try:
        with temp.open("wb") as out:
            out.write(head.encode())
            for case in CASES:
                for ordinal in (1, 2, 3):
                    key = f"{case}-{ordinal}"
                    entry = index["runs"][key]
                    _, _, attempt = chosen[key]
                    path = cache / (key + ".gz")
                    if (entry["case"], entry["ordinal"], entry["source"], entry["round"]) != (
                            case, ordinal, attempt["source"], attempt["round"]):
                        raise ValueError(f"cached source mismatch for {key}")
                    if file_digest(path) != entry["sha256"]:
                        raise ValueError(f"compressed timeline checksum mismatch for {key}")
                    out.write(f'<script type="application/octet-stream" id="trace-{key}">'.encode())
                    out.write(base64.b64encode(path.read_bytes()))
                    out.write(b"</script>\n")
            out.write(tail.encode())
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="verified experiment directory with raw archives and qualified-summary.json")
    parser.add_argument("output", type=Path)
    parser.add_argument("--from-traces", type=Path, help="reuse a verified cache prepared by batching_data")
    args = parser.parse_args()
    if args.from_traces:
        render(args.evidence, args.from_traces, args.output)
    else:
        with TemporaryDirectory(prefix="ascend-batch-report-") as folder:
            cache = Path(folder)
            prepare(args.evidence, cache)
            render(args.evidence, cache, args.output)
    print(f"{args.output} ({args.output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
