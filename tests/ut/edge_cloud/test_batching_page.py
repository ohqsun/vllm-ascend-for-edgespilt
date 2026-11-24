# SPDX-License-Identifier: Apache-2.0
import gzip
import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

from examples.disaggregated.edge_cloud.trace_viewer.batching_data import CASES
from examples.disaggregated.edge_cloud.trace_viewer.build_batching import render


class EmbeddedScripts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sources = []
        self.traces = []

    def handle_starttag(self, tag, attrs):
        if tag != "script":
            return
        attrs = dict(attrs)
        if "src" in attrs:
            self.sources.append(attrs["src"])
        if attrs.get("type") == "application/octet-stream":
            self.traces.append(attrs["id"])


class BatchingPageTest(unittest.TestCase):
    def test_offline_page_embeds_all_rounds_and_refuses_corrupt_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = gzip.compress(b"{}", mtime=0)
            cases, runs = {}, {}
            for case in CASES:
                rows = []
                for i in (1, 2, 3):
                    key = f"{case}-{i}"
                    (root / (key + ".gz")).write_bytes(data)
                    rows.append({"source": case, "round": i, "selected": True, "eligible": True,
                                 "submission_p95_ms": 1, "submission_max_ms": 1})
                    runs[key] = {"case": case, "source": case, "round": i, "ordinal": i,
                                 "sha256": hashlib.sha256(data).hexdigest()}
                cases[case] = {"arrival_attempts": rows}
            for name, obj in {"qualified-summary": {"cases": cases, "trace_sha256": "abc"},
                              "runs": {"runs": runs, "trace_sha256": "abc"}, "verification": {},
                              "environment": {}, "suffix-audit-all": {}}.items():
                (root / (name + ".json")).write_text(json.dumps(obj), encoding="utf-8")
            blobs = {}
            with tarfile.open(root / "runtime-source.tar.gz", "w:gz") as archive:
                for file, names in {"edge_batch.py": ["_take"], "worker.py": ["edge_prefix_batch", "edge_tail_batch"],
                                    "edge.py": ["device_step"], "cli.py": ["build_parser"]}.items():
                    code = "".join(f"def {name}():\n    pass\n" for name in names).encode()
                    member = tarfile.TarInfo("vllm_ascend/edge_cloud/" + file)
                    archived = code.replace(b"\n", b"\r\n")
                    member.size = len(archived)
                    archive.addfile(member, io.BytesIO(archived))
                    blobs[member.name] = hashlib.sha1(f"blob {len(code)}\0".encode() + code, usedforsecurity=False).hexdigest()
            (root / "source-ids.json").write_text(json.dumps({"src": {"git": "fake", "blobs": blobs}}), encoding="utf-8")
            output = root / "index.html"
            render(root, root, output)
            original = output.read_bytes()
            parsed = EmbeddedScripts()
            parsed.feed(original.decode())
            self.assertEqual(set(parsed.traces), {"trace-" + key for key in runs})
            self.assertFalse(parsed.sources)
            (root / "combined-3.gz").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                render(root, root, output)
            self.assertEqual(output.read_bytes(), original)
