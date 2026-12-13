# SPDX-License-Identifier: Apache-2.0
"""Portable suite checks, runnable without torch, pytest or a device."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from examples.disaggregated.edge_cloud.bench_suite.viewer import HERE, build_viewer
from examples.disaggregated.edge_cloud.bench_suite.config import make_workload, validate
from examples.disaggregated.edge_cloud.bench_suite.results import publish, summary_rows
from examples.disaggregated.edge_cloud.network_workload import write_traces


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def decode(self, ids):
        return bytes(ids).decode()


class TestBenchSuite(TestCase):
    def setUp(self):
        self.config = json.loads((HERE / "default.json").read_bytes())
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_default_reproduces_historical_workload(self):
        validate(self.config)
        tokenizer = Tokenizer()
        traces, _ = write_traces(self.root, tokenizer, self.config["client_cuts"], prompt_tokens=1024,
                                 output_tokens=1024, rates=["40rps"])
        make_workload(self.config, tokenizer, self.root)
        actual = (self.root / "trace.jsonl").read_bytes().splitlines()
        self.assertEqual(actual, traces["40rps"].read_bytes().splitlines()[:16])
        self.assertEqual(len((self.root / "warmup.jsonl").read_bytes().splitlines()), 4)

    def test_native_only_needs_no_edge_hardware(self):
        c = self.config
        c.update(edge_groups=[], cases=[dict(id="graph", backend="native", native_mode="graph")])
        validate(c)
        make_workload(c, Tokenizer(), self.root)
        data = (self.root / "trace.jsonl").read_bytes()
        self.assertEqual(len(data.splitlines()), sum(c["workload"]["requests_per_client"]))
        c["cases"].append(dict(id="split", backend="fixed-ab"))
        with self.assertRaisesRegex(ValueError, "assign each cut"):
            validate(c)

    def test_large_skew_and_idle_clients(self):
        self.config["workload"]["requests_per_client"] = [20, 0, 1, 2]
        self.config["workload"]["wave_interval_ms"] = 1
        validate(self.config)
        expected = make_workload(self.config, Tokenizer(), self.root)
        rows = [json.loads(x) for x in (self.root / "trace.jsonl").read_bytes().splitlines()]
        self.assertEqual(len(expected), 23)
        self.assertEqual([r["at_ms"] for r in rows], sorted(r["at_ms"] for r in rows))

    def test_custom_trace_and_repeated_cuts(self):
        c = self.config
        c.update(client_cuts=[2,2], edge_groups=[{"device": 0, "cuts": [2]}])
        c["layout"].update(cuts=[2], tokens=[64], sequences=[16])
        rows = [dict(request=str(i), edge=f"edge{i}", cut=2, prompt_ids=[1,2], at_ms=5*i,
                     max_tokens=i, ignore_eos=True) for i in (1,2)]
        path = self.root / "source.jsonl"
        path.write_text("\n".join(map(json.dumps, rows)))
        c["workload"] = {"trace_file": str(path)}
        validate(c)
        make_workload(c, None, self.root)
        self.assertEqual(path.read_bytes(), (self.root / "trace.jsonl").read_bytes())
        c["edge_groups"][0]["device"] = c["cloud_devices"][0]
        with self.assertRaises(ValueError):
            validate(c)

    def test_malformed_capacities_and_output_lengths(self):
        self.config["layout"]["tokens"] = [16,16,32,48]
        with self.assertRaisesRegex(ValueError, "strictly"):
            validate(self.config)
        self.config["layout"]["tokens"] = [16,32,48,64]
        self.config["workload"]["output_tokens"] = 1025
        with self.assertRaisesRegex(ValueError, "max_model_len"):
            validate(self.config)

    def test_standalone_viewer(self):
        target = self.root / "new" / "timeline.html"
        build_viewer(target)
        html = target.read_text(encoding="utf-8")
        self.assertIn("window.TraceTimeline=", html)
        self.assertNotIn("/* DEFAULT_CONFIG */", html)
        self.assertNotIn("<script src=", html)

    def test_separate_clients_sharing_a_cut_and_missing_itl(self):
        data = {"experiment": "test", "condition": "masked", "backend": "fixed-ab", "trial": "d0-r1",
                "link": {"one_way_ms": 0}, "trace_sha256": "test", "duration_ms": 12,
                "summary": {"cloud_ms": 7, "internal_gap_ms": 2}, "requests": [
                    {"edge": "edge1", "cut": 2, "submitted": 1, "received": [3, 6, 10]},
                    {"edge": "edge2", "cut": 2, "submitted": 2, "received": [7]}]}
        a, b = summary_rows(data)
        self.assertEqual((a["itl_samples"], a["itl_p95_ms"], a["ttft_p95_ms"]), (2, 4, 2))
        self.assertEqual((b["itl_samples"], b["itl_p95_ms"], b["ttft_p95_ms"]), (0, None, 5))

    def test_failed_export_preserves_previous_artifact(self):
        path = self.root / "trace.gz"
        path.write_bytes(b"previous")

        def fail(tmp):
            tmp.write_bytes(b"partial")
            raise OSError("interrupted write")

        with self.assertRaises(OSError):
            publish(path, fail)
        self.assertEqual(path.read_bytes(), b"previous")
        self.assertEqual(list(self.root.iterdir()), [path])
