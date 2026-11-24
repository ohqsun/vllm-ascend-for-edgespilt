# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path

from examples.disaggregated.edge_cloud.trace_export import (
    STEP_COLUMNS, Trace, count_curve, export_trial, interval_coverage,
)


def log(path, events):
    path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")


def request(name, prompt, outputs):
    return {"request": name, "wire_id": name, "cut": 2, "edge": "edge1", "prompt_tokens": prompt,
            "scheduled_ns": 0, "submitted_ns": 0, "received_ns": [1_000_000 * (i + 1) for i in range(outputs)],
            "tokens": list(range(outputs))}


class TraceExportTest(unittest.TestCase):
    def test_clipped_union_and_queue_evidence(self):
        queue = count_curve([(1, 0, 1), (4, 0, -1), (4, 1, 1), (7, 1, -1)], 2)
        gaps, stats = interval_coverage([(-1, 2, 0), (1, 3, 1), (6, 8, 2)], 10, queue)
        self.assertEqual(stats["busy_union_ms"], 5)
        self.assertEqual(stats["outside_window_ms"], 1)
        self.assertEqual(stats["overlap_ms"], 1)
        self.assertEqual(stats["internal_gap_ms"], 3)
        self.assertEqual(stats["ready_in_internal_gap_ms"], 3)
        self.assertEqual(stats["uncovered_ms"], 5)
        self.assertEqual([(g["kind"], g["left"], g["right"], g["ready_ms"]) for g in gaps],
                         [("internal", 1, 2, 3), ("trailing", 2, None, 0)])
        _, native = interval_coverage([(2, 4, 0)], 8)
        self.assertEqual(native["leading_ms"], 2)
        self.assertIsNone(native["ready_in_internal_gap_ms"])

    def test_native_chunks_mixed_batch_rank_membership_and_incomplete_logs(self):
        reqs = [request("aaa", 3, 2), request("bbb", 1, 2)]
        schedules = [{"aaa": 2, "bbb": 1}, {"aaa": 1, "bbb": 1}, {"aaa": 1}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank in (0, 1):
                events = [{"kind": "native_config", "rank": rank, "tp": 2}]
                for i, sched in enumerate(schedules):
                    start = 1000 * i + 10 * rank
                    counts = {f"cmpl-{name}-0-abcd": count for name, count in sched.items()}
                    events.append({"kind": "native_batch", "batch": i + 90, "rank": rank,
                                   "clock_error_ns": 50, "members": list(counts), "scheduled_tokens": counts,
                                   "forward_start": start, "forward_end": start + 700,
                                   "sample_start": start + 800, "sample_end": start + 900})
                log(root / f"rank-{rank}.jsonl", events)
            trace = Trace({"requests": reqs})
            trace.native_events(root, 2)
            self.assertEqual([a["phase"] for a in trace.actions[::2]], ["prefill", "mixed", "decode"])
            self.assertEqual(trace.actions[2]["members"], [[0, 1], [1, 1]])
            self.assertEqual(trace.actions[3]["stage"], "sample")
            self.assertEqual(trace.actions[0]["end"], 0.00071)
            trace.finish_steps([2], False)
            req = [dict(zip(STEP_COLUMNS, step)) for step in trace.requests[0]["steps"]]
            self.assertEqual([s["count"] for s in req], [2, 1, 1])
            self.assertEqual([s["emit"] for s in req], [False, True, True])
            self.assertEqual([s["token_time"] for s in req], [None, 1, 2])
            self.assertEqual(req[2]["actions"], [4, 5])
            log(root / "rank-1.jsonl", events[:-1])
            with self.assertRaisesRegex(ValueError, "missing native TP"):
                Trace({"requests": reqs}).native_events(root, 2)

    def test_split_joins_individual_steps_and_exposes_missing_observations(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trial = root / "trials/fixed-ab/test"
            trial.mkdir(parents=True)
            result = {"backend": "fixed-ab", "requests": [request("abc", 2, 1)], "trace_sha256": "test",
                      "device": {"cloud_npu_ms": 0.001, "actions": 1}}
            (trial / "result.json").write_text(json.dumps(result))
            unit = {"request": "abc", "step": 0, "entry": 0, "start": 0, "count": 2,
                    "phase": "prefill", "emit": True}
            action = {"cycle": 4, "stage": 0, "members": [unit], "inherited": 0}
            rank = {"s_ns": 2000, "e_ns": 3000, "f_ns": 3100, "clock_error_ns": 15,
                    "layout_ms": 0.0001, "graph_staging_ms": 0, "mode": "eager/prefill"}
            cloud = [
                {"kind": "cloud_open", "request": "abc", "ns": 100},
                {"kind": "cloud_admitted", "request": "abc", "ns": 125},
                {"kind": "ingress", "unit": unit, "received_ns": 1000},
                {"kind": "ready", "unit": unit, "activation_ns": 1200, "kv_ns": 125,
                 "ready_ns": 1200, "enq_ns": 1400},
                {"kind": "plan", "action": action, "prep_ns": 1410, "pick_ns": 1500,
                 "freeze_ns": 1500, "v_ns": 1510},
                {"kind": "completed", "action": action, "s_ns": 2000, "e_ns": 3000, "f_ns": 3100,
                 "omega_ns": 3200, "ranks": [rank]},
                {"kind": "egress", "unit": unit, "sent_ns": 3300},
            ]
            log(trial / "cloud.jsonl", cloud)
            edge = [
                {"kind": "edge_received", "request": "abc", "ns": 10},
                {"kind": "edge_token_sent", "request": "abc", "index": 0, "ns": 4000},
                {"kind": "prefix_queue", "unit": unit, "ns": 200},
                {"kind": "edge_prefix", "unit": unit, "start_ns": 300, "end_ns": 500},
                {"kind": "upload", "unit": unit, "ns": 510},
                {"kind": "tail_queue", "unit": unit, "ns": 3500},
                {"kind": "edge_tail", "unit": unit, "start_ns": 3600, "end_ns": 3700},
                {"kind": "edge_done", "unit": unit, "ns": 3900, "token": 0},
            ]
            log(root / "edge.jsonl", edge)
            counters = {"upload": {"bytes": 30, "chunks": 1}, "download": {"bytes": 10, "chunks": 1}}
            (trial / "link.json").write_text(json.dumps(counters))
            log(trial / "link-chunks.jsonl", [
                {"connection": 3, "direction": name, "bytes": info["bytes"], "read_ns": 450, "write_ns": 550}
                for name, info in counters.items()])
            design = {"layout": {"cuts": [2]}, "tp": 1}
            data = export_trial(root, trial, design)
            self.assertEqual(data["queue"], [[0.0014, 1], [0.0015, 0]])
            self.assertEqual(data["requests"][0]["session"]["cloud_admitted"], 0.000125)
            self.assertIsNone(data["requests"][0]["session"]["edge_kv_admitted"])
            self.assertEqual(data["requests"][0]["token_sent"], [0.004])
            self.assertEqual(data["link_chunks"][0], [3, "upload", 30, 0.00045, 0.00055])
            step = dict(zip(STEP_COLUMNS, data["requests"][0]["steps"][0]))
            self.assertEqual((step["actions"], step["egress"], step["token_time"]), ([0], 0.0033, 1))
            self.assertEqual(data["summary"]["by_stage"]["B"]["tokens"], 2)
            self.assertAlmostEqual(data["summary"]["step_ms"]["prefill"]["cloud_roundtrip"]["p50"], 0.00299)
            self.assertAlmostEqual(data["summary"]["session_ms"]["cloud_admission"]["max"], 0.000025)
            self.assertEqual(len(data["summary"]["rank_busy_union_ms"]), 1)
            self.assertAlmostEqual(data["gaps"][0]["rpc_to_start_ms"], 0.00049)
            log(root / "edge.jsonl", edge[:-1])
            with self.assertRaisesRegex(ValueError, "missing times"):
                export_trial(root, trial, design)


if __name__ == "__main__":
    unittest.main()
