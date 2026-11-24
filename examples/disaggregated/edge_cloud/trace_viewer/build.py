# SPDX-License-Identifier: Apache-2.0
"""Bundle verified trace exports into an offline HTML report with no runtime dependencies."""

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path


def bundle(directory, previous, comparisons, output, analysis=None):
    here = Path(__file__).resolve().parent
    html = (here / "layout.html").read_text(encoding="utf-8")
    metadata = {"historical": json.loads(previous.read_bytes()), "pairs": json.loads(comparisons.read_bytes()),
                "sources": {}}
    payload = []
    if analysis:
        conditions = json.loads(analysis.read_bytes())["conditions"]
        metadata["longest_itl"] = {k: v["split"]["longest_itl"] for k, v in conditions.items()}
    for delay in (10, 0):
        identities = []
        for backend in ("fixed-ab", "native"):
            key = f"{backend}-40rps-d{delay}-r1"
            source = directory / f"{key}.json"
            compressed = source.with_suffix(".json.gz")
            raw = source.read_bytes() if source.exists() else gzip.decompress(compressed.read_bytes())
            data = json.loads(raw)
            if data["schema"] != 1 or data["backend"] != backend or data["tp"] != 4 or data["cuts"] != [2, 4, 6, 8]:
                raise ValueError(f"unexpected trace configuration for {key}")
            if len(data["requests"]) != 64 or any(r["prompt"] != 128 or len(r["tokens"]) != 128
                                                  for r in data["requests"]):
                raise ValueError(f"incomplete 128/128 workload for {key}")
            identities.append(data["trace_sha256"])
            metadata["sources"][key] = hashlib.sha256(raw).hexdigest()
            packed = base64.b64encode(gzip.compress(raw, compresslevel=7, mtime=0)).decode("ascii")
            payload.append(f'<script type="application/octet-stream" id="data-{key}">{packed}</script>')
        if len(set(identities)) != 1 or f"40rps-d{delay}-r1" not in metadata["pairs"]:
            raise ValueError("both backends must have a checked comparison on the same trace")
    js_meta = json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    payload.append('<script type="application/json" id="metadata">' + js_meta + "</script>")
    replacements = {"/*__STYLE__*/": (here / "style.css").read_text(encoding="utf-8"),
                    "<!--__DATA__-->": "\n".join(payload),
                    "/*__REQUEST__*/": (here / "request_view.js").read_text(encoding="utf-8"),
                    "/*__APP__*/": "\n".join((here / name).read_text(encoding="utf-8")
                                             for name in ("timeline.js", "app.js"))}
    for marker, body in replacements.items():
        if html.count(marker) != 1:
            raise ValueError(f"missing template field {marker}")
        html = html.replace(marker, body)
    output.write_text(html, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_directory", type=Path)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--comparisons", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, help="Quantitative analysis with observed FCFS head decisions")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundle(args.data_directory, args.previous, args.comparisons, args.output, args.analysis)
