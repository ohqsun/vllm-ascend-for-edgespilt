# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path

from examples.disaggregated.edge_cloud.trace_export import STEP_COLUMNS
from examples.disaggregated.edge_cloud.trace_viewer.batching_data import CASES, edge_calls, selected_trials


def step(start, end, tail_start, tail_end):
    row = {"phase": "decode", "count": 1, "prefix_start": start, "prefix_end": end,
           "tail_start": tail_start, "tail_end": tail_end}
    return [row.get(col) for col in STEP_COLUMNS]


def audit(histogram, duration):
    return {"size_histogram": histogram, "calls": sum(histogram.values()), "work_units": 2, "rpc_ms": duration}


class BatchingTimelineTest(unittest.TestCase):
    def test_mixed_cut_tail_is_one_call_and_members_must_agree(self):
        trace = {"origin_ns": "0", "requests": [{"cut": 2, "steps": [step(0, 1, 3, 5)]},
                                                 {"cut": 4, "steps": [step(1, 2, 3, 5)]}]}
        ids = {"one": 0, "two": 1}
        expected = {"edge_prefix": audit({"1": 2}, 2), "edge_tail": audit({"2": 1}, 2)}
        events = [("prefix", 0, 1, ["one"]), ("prefix", 1, 2, ["two"]), ("tail", 3, 5, ["one", "two"])]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "edge.jsonl"
            path.write_text("\n".join(json.dumps({"kind": "edge_batch", "method": "edge_" + method,
                "start_ns": begin * 10**6, "end_ns": end * 10**6,
                "members": [{"request": wire, "step": 0} for wire in wires]})
                for method, begin, end, wires in events), encoding="utf-8")
            calls = edge_calls(trace, expected, path, ids, True)
            self.assertEqual(calls[-1]["members"], [(0, 0), (1, 0)])
            self.assertEqual(calls[-1]["tokens"], 2)
            trace["requests"][1]["steps"][0][STEP_COLUMNS.index("tail_end")] = 6
            with self.assertRaisesRegex(ValueError, "request intervals"):
                edge_calls(trace, expected, path, ids, True)

    def test_legacy_serial_intervals_and_selection(self):
        trace = {"requests": [{"cut": 2, "steps": [step(1, 2, 3, 4), step(5, 6, 8, 9)]}]}
        expected = {"edge_prefix": audit({"1": 2}, 2), "edge_tail": audit({"1": 2}, 2)}
        self.assertEqual(len(edge_calls(trace, expected, None, {}, False)), 4)
        summary = {"cases": {name: {"arrival_attempts": [
            {"source": name, "round": i, "selected": i != 1, "eligible": i != 1,
             "submission_p95_ms": 2, "submission_max_ms": 4} for i in (1, 2, 3)] + [
            {"source": name + "-extra1", "round": 1, "selected": True, "eligible": True,
             "submission_p95_ms": 2, "submission_max_ms": 3}]} for name in CASES}}
        runs = selected_trials(summary)
        self.assertEqual(runs["serial-extra1"][0][:2], ("serial", 3))
        summary["cases"]["serial"]["arrival_attempts"][0]["selected"] = True
        with self.assertRaisesRegex(ValueError, "arrival selection"):
            selected_trials(summary)
