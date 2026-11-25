# SPDX-License-Identifier: Apache-2.0
import unittest

from examples.disaggregated.edge_cloud.trace_analysis.first_token import first_token_path
from examples.disaggregated.edge_cloud.trace_export import SESSION_FIELDS, STEP_COLUMNS
from examples.disaggregated.edge_cloud.trace_viewer.build_prefill import BLOCK_FIELDS, pack_run


def step(phase, pos, count, emit, actions, fields=None):
    values = {"phase": phase, "pos": pos, "count": count, "emit": emit, "actions": actions, **(fields or {})}
    return [values.get(name) for name in STEP_COLUMNS]


def action(start, end, stage, cycle=1, inherited=None):
    return {"start": start, "end": end, "cycle": cycle, "stage": stage, "phase": "prefill", "tokens": 2,
            "inherited": inherited, "members": [[0, 0]], "freeze": start, "ranks": [[start, end]] * 4}


def trace(backend, request, actions):
    return {"backend": backend, "requests": [request], "actions": actions, "queue": [], "gaps": [],
            "origin_ns": "8400000000000000000", "trial": "test", "cuts": [2, 4, 6, 8],
            "summary": {"cloud_ms": 10, "itl_ms": {"p95": 7}, "clock_error_us_max": 1}}


class FirstTokenReportTest(unittest.TestCase):
    def test_split_phase_boundaries_and_device_track_overlap(self):
        fields = dict(zip(BLOCK_FIELDS, range(6, 18), strict=True))
        session = dict(zip(SESSION_FIELDS, range(1, 6), strict=True))
        request = {"id": "r", "cut": 8, "prompt": 2, "session": session, "scheduled": 0, "submitted": 0,
                   "received": [18, 25], "steps": [step("prefill", 0, 2, True, [0], fields)]}
        verified = first_token_path({**request, "steps": [dict(zip(STEP_COLUMNS, request["steps"][0], strict=True))]})
        paths = {("split", 1, "r"): {"cut": 8, "chunks": 1, "ttft_ms": 18, **verified["parts_ms"]}}
        source = trace("fixed-ab", request, [action(12, 12.5, "B", inherited=0), action(22, 23, "B", cycle=2)])
        source["queue"] = [[10, 0, 0, 0, 1], [12, 0, 0, 0, 0]]
        row = {"source": "split", "round": "1", "ttft_p95_s": ".018", "itl_p95_ms": "7", "cloud_s": ".01"}
        raw = {"requests": [{"request": "r", "wire_id": "wire"}]}
        result = pack_run(source, raw, 1, row, paths)
        self.assertEqual(result["p95"], "r")
        self.assertEqual(result["clients"][0]["session"], [i*1_000_000 for i in range(1, 6)])
        self.assertEqual(result["clients"][0]["blocks"][0][2], [i*1_000_000 for i in range(6, 18)])
        self.assertEqual(len(result["actions"]), 1)
        self.assertEqual(result["actions"][0][9], [0, 0, 0, 0])
        paths["split", 1, "r"]["entry_fcfs"] += 1
        with self.assertRaisesRegex(ValueError, "entry_fcfs"):
            pack_run(source, raw, 1, row, paths)

    def test_native_keeps_first_sampling_and_global_gap_but_no_edge_boundaries(self):
        request = {"id": "n", "cut": 4, "prompt": 2, "submitted": 0, "received": [8, 15],
                   "steps": [step("prefill", 0, 2, True, [1, 2]), step("decode", 2, 1, True, [3])]}
        source = trace("native", request, [action(-3, -2, "sample", 0), action(1, 3, "forward"),
                                           action(4, 7, "sample"), action(10, 13, "forward", 2)])
        source["gaps"] = [{"kind": "internal", "start": 3, "end": 4, "left": 1, "right": 2, "ready_ms": None}]
        row = {"source": "native", "round": "2", "ttft_p95_s": ".008", "itl_p95_ms": "7", "cloud_s": ".01"}
        result = pack_run(source, {"requests": [{"request":"n","wire_id":"w"}]}, 1, row, {})
        self.assertEqual(result["clients"][0]["session"], [])
        self.assertEqual(result["clients"][0]["blocks"], [[0, 2, [], [0, 1]]])
        self.assertEqual(result["gaps"], [[3_000_000, 4_000_000, 0, 1, None]])


if __name__ == "__main__":
    unittest.main()
