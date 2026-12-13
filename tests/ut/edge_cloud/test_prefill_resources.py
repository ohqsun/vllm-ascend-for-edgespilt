# SPDX-License-Identifier: Apache-2.0
import base64
import gzip
import json
import tempfile
import unittest
from pathlib import Path

from examples.disaggregated.edge_cloud.trace_export import STEP_COLUMNS
from examples.disaggregated.edge_cloud.trace_viewer.prefill_resources import encode_resources, resource_run


class ResourceReportTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.trial = self.root / "trial"
        self.trial.mkdir()
        self.raw = {"requests": [{"request": "test", "wire_id": "w1"}]}
        self.run = {
            "backend": "native", "trial": "trial", "origin_ns": "10000000000000000", "duration_ms": 8,
            "cuts": [2, 4, 6, 8], "tp": 4, "trace_sha256": "fixture",
            "requests": [{"id": "test", "cut": 8, "submitted": 0, "received": [3, 8], "session": {}, "steps": []}],
            "actions": [{"phase": "prefill", "start": 1, "end": 2}, {"phase": "decode", "start": 5, "end": 7}],
            "gaps": [{"kind": "internal", "start": 2, "end": 5}], "queue": [], "client_pending": [[0, 1], [8, 0]],
            "link_chunk_columns": ["connection", "direction", "bytes", "start", "end"],
            "link_chunks": [[1, "upload", 64, 0.125, 0.5]],
            "link": {"upload": {"chunks": 1}, "download": {"chunks": 0}},
            "summary": {"wall_ms": 8, "busy_union_ms": 3, "internal_gap_ms": 3},
        }
        self.measured = {"cloud_time": {"client_window_ms": 8, "client_window_device_union_ms": 3,
                                        "client_window_internal_gap_ms": 3}}

    def pack(self):
        return resource_run(self.run, self.raw, self.measured, self.trial, self.root, "test/r1")

    def test_full_decode_is_retained_with_independent_client_origin(self):
        packed = json.loads(gzip.decompress(base64.b64decode(encode_resources(self.pack()))))
        self.assertEqual(packed["origin_ns"], self.run["origin_ns"])
        self.assertEqual(packed["requests"][0]["received"][-1], packed["duration_ms"])
        self.assertEqual(packed["actions"][1], self.run["actions"][1])
        self.assertEqual(packed["link_chunks"], self.run["link_chunks"])
        self.assertNotIn("input_calls", packed)
        self.assertNotIn("edge_calls", packed)
        self.measured["cloud_time"]["client_window_internal_gap_ms"] = 0
        with self.assertRaisesRegex(ValueError, "internal_gap_ms"):
            self.pack()

    def test_split_host_calls_are_joined_once_to_their_physical_members(self):
        self.run["backend"] = "fixed-ab"
        origin = int(self.run["origin_ns"])
        values = {"phase": "prefill", "count": 2, "prefix_start": 1, "prefix_end": 2,
                  "tail_start": 6, "tail_end": 7, "upload": 2.125, "ingress": 2.5}
        self.run["requests"][0]["steps"] = [[values.get(k) for k in STEP_COLUMNS]]
        edge = [{"kind": "edge_batch", "method": "edge_" + method, "members": [{"request": "w1", "step": 0}],
                 "start_ns": origin + start * 1_000_000, "end_ns": origin + (start + 1) * 1_000_000}
                for method, start in (("prefix", 1), ("tail", 6))]
        (self.root / "edge.jsonl").write_text("\n".join(map(json.dumps, edge)), encoding="utf-8")
        call = {"kind": "ingress_batch", "requests": ["w1"], "start_ns": origin + 2_500_001,
                "submitted_ns": origin + 2_600_000}
        cloud = self.trial / "cloud.jsonl"
        cloud.write_text(json.dumps(call), encoding="utf-8")
        self.measured["edge_groups"] = {part: {"size_histogram": {"1": 1}, "work_units": 1, "calls": 1, "rpc_ms": 1}
                                        for part in ("edge_prefix", "edge_tail")}
        self.measured["upload_groups"] = {"calls": 1, "work_units": 1}
        packed = self.pack()
        for part in self.measured["edge_groups"].values():
            part["size_histogram"] = {1: 1}
        self.assertEqual(self.pack(), packed)
        self.assertEqual(packed["input_calls"], [[2.500001, 2.6, [0], "ingress_batch"]])
        self.assertEqual([x["members"] for x in packed["edge_calls"]], [[(0, 0)], [(0, 0)]])
        self.assertEqual(packed["requests"][0]["steps"], [[2.125, 2.5]])
        cloud.write_text(json.dumps({**call, "requests": ["w1", "foreign"]}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "crosses replays"):
            self.pack()
