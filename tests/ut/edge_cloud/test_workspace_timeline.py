# SPDX-License-Identifier: Apache-2.0
import base64
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from examples.disaggregated.edge_cloud.trace_viewer.workspace_report.build import sha, write_chunk
from examples.disaggregated.edge_cloud.trace_viewer.workspace_report.hardware import export
from examples.disaggregated.edge_cloud.trace_viewer.workspace_report.package import PROFILES, assemble


class WorkspaceReportTest(unittest.TestCase):
    def test_offline_archive_uses_manifest_and_preserves_previous_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "report"
            data = root / "data"
            data.mkdir(parents=True)
            (data / "manifest.js").write_text('window.study={"rows":[{"key":"u-test-r1"}]};')
            write_chunk(root, "u-test-r1", {"origin_ns": "1234567890123456789"})
            for profile in PROFILES:
                write_chunk(root, "hw-" + profile, {})
            (data / "stale.js").write_text("older report")
            archive = assemble(root)
            with ZipFile(archive) as package:
                self.assertIsNone(package.testzip())
                self.assertIn("index.html", package.namelist())
                self.assertNotIn("data/stale.js", package.namelist())
                chunk = package.read("data/u-test-r1.js")
                value = json.loads(gzip.decompress(base64.b64decode(chunk.split(b'"')[3])))
                self.assertEqual(value["origin_ns"], "1234567890123456789")
            before = sha(archive)
            (data / "u-test-r1.js").unlink()
            with self.assertRaises(FileNotFoundError):
                assemble(root)
            self.assertEqual(sha(archive), before)

    def test_profiler_respects_hardware_stream_type_and_nanosecond_intersections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()

            def event(name, tid, ts, dur, task):
                return {
                    "name": name,
                    "ph": "X",
                    "pid": 7,
                    "tid": tid,
                    "ts": ts,
                    "dur": dur,
                    "args": {"Task Type": task},
                }

            events = [
                {"pid": 7, "tid": s, "ph": "M", "name": "thread_name", "args": {"name": "Stream " + str(s)}}
                for s in (4, 5)
            ]
            epoch = "1770000000000000."
            events.extend(
                [
                    event("copy", 4, epoch + "100", "0.090", "PCIE_DMA_SQE"),
                    event("copy", 4, epoch + "200", "0.010", "PCIE_DMA_SQE"),
                    event("model", 5, epoch + "150", "0.015", "MIX_AIC"),
                    event("model", 5, epoch + "171", "0.019", "AI_VECTOR"),
                    event("model", 5, epoch + "190", "0.010", "AI_CORE"),
                    event("model", 4, epoch + "100", "0.010", "AI_CORE"),
                    event("copy", 4, epoch + "200", "0.020", "CPU"),
                ]
            )
            trace = root / "test.trace.json.gz"
            trace.write_bytes(gzip.compress(json.dumps({"traceEvents": events}).encode()))
            proof = {
                "trace_sha256": sha(trace),
                "streams": {"compute": 5, "upload": 4},
                "process_names": {"7": "Ascend Hardware"},
                "upload_names": ["copy"],
                "kernel_names": ["model"],
                "upload_count": 2,
                "compute_count": 3,
                "upload_us": 0.1,
                "overlap_us": 0.034,
            }
            (root / "test.overlap.json").write_text(json.dumps(proof))
            export(root, root, "test")
            chunk = (root / "data" / "hw-test.js").read_bytes()
            out = json.loads(gzip.decompress(base64.b64decode(chunk.split(b'"')[3])))
            self.assertEqual(out["origin"], "1770000000000000100")
            self.assertEqual(out["hits"], [[50, 65, 0, 0], [71, 90, 0, 1]])
            self.assertEqual(out["span"], 110)
