# SPDX-License-Identifier: Apache-2.0
import unittest

from examples.disaggregated.edge_cloud.trace_analysis.cut_placement import (
    CONDITIONS,
    EDGES,
    HETERO,
    METRICS,
    check_outputs,
    stage_work,
    summarize,
    verify_workload,
)


class CutPlacementTest(unittest.TestCase):
    def test_compare_placement_only(self):
        rows = [
            {
                "request": f"q{i}",
                "edge": EDGES[i % 4],
                "cut": HETERO[i % 4],
                "at_ms": i * 25,
                "max_tokens": 128,
                "prompt_ids": [i] * 128,
            }
            for i in range(64)
        ]
        uniform = [{**row, "cut": 2} for row in rows]
        self.assertEqual(verify_workload(rows, rows, "hetero"), verify_workload(uniform, rows, "single"))
        with self.assertRaisesRegex(ValueError, "wrong placement"):
            verify_workload(rows, rows, "routed")
        uniform[1]["at_ms"] += 1
        with self.assertRaisesRegex(ValueError, "trace fields differ"):
            verify_workload(uniform, rows, "single")

    def test_layer_work_uses_actual_stage_and_decode_limit(self):
        requests = [{"cut": cut, "prompt": 1, "tokens": [42]} for cut in HETERO]
        actions = [
            {
                "stage": stage,
                "phase": "decode",
                "tokens": i + 1,
                "members": list(range(i + 1)),
                "inherited": i,
                "start": 1,
                "end": 3,
            }
            for i, stage in enumerate(("A1", "A2", "A3", "B"))
        ]
        layout = {"cuts": list(HETERO), "tokens": [8] * 4, "sequences": [4] * 4, "decode_tokens": [4] * 4}
        stages = stage_work({"actions": actions, "requests": requests}, layout, 28)
        self.assertEqual([s["layer_positions"] for s in stages.values()], [2, 4, 6, 76])
        trace = {"actions": [actions[-1]], "requests": [{**r, "cut": 2} for r in requests]}
        simple = {**layout, "cuts": [2]}
        suffix = stage_work(trace, simple, 28)
        self.assertEqual(list(suffix), ["B"])
        self.assertEqual((suffix["B"]["layers"], suffix["B"]["layer_positions"]), ([3, 27], 100))
        with self.assertRaisesRegex(ValueError, "batch exceeds"):
            stage_work(trace, {**simple, "decode_tokens": [3]}, 28)

    def test_qualification_is_paired_across_all_three_conditions(self):
        rows = [
            {
                "condition": c,
                "pair": i,
                "eligible": not (c == "single" and i == 2),
                **dict.fromkeys(METRICS, i),
                "by_edge": {e: {"ttft_p95_ms": i} for e in EDGES},
                "stage": {},
                "edge": {},
            }
            for c in CONDITIONS
            for i in (1, 2)
        ]
        result = summarize(rows, minimum_pairs=1)
        self.assertEqual(result["included_pairs"], [1])
        self.assertEqual(result["cases"]["hetero"]["cloud_s"], 1)
        with self.assertRaisesRegex(ValueError, "qualified pairs"):
            summarize(rows, minimum_pairs=2)
        with self.assertRaisesRegex(ValueError, "condition is missing"):
            summarize(rows[:-1], minimum_pairs=1)

    def test_report_first_token_mismatch_and_sequence_length(self):
        reference = {"r": list(range(128))}
        row = {"id": "r", "tokens": list(range(128))}
        row["tokens"][23] = -1
        proof = check_outputs([row], reference)
        self.assertEqual(proof, {"exact_sequences": 0, "matching_tokens": 127, "differences": [["r", 23, -1, 23]]})
        with self.assertRaisesRegex(ValueError, "output lengths"):
            check_outputs([{**row, "tokens": []}], reference)
