# SPDX-License-Identifier: Apache-2.0
import unittest

from examples.disaggregated.edge_cloud.trace_analysis.analyze_run import compare_outputs, intervals_at, peak
from examples.disaggregated.edge_cloud.trace_analysis.recompute_previous import NS_PER_MS, distribution


class TraceAnalysisTest(unittest.TestCase):
    def test_reused_kv_slots_are_half_open_at_handoff(self):
        reservations = [(1, 4), (2, 6), (4, 5)]
        self.assertEqual(intervals_at(reservations, [1, 2, 4, 5, 6]), [1, 2, 2, 1, 0])
        self.assertEqual(peak(reservations), {"count": 2, "at_ms": 2, "observed_sessions": 3})
        with self.assertRaisesRegex(ValueError, "backwards"):
            peak([(3, 1)])

    def test_device_meter_and_gaps_with_pending_work(self):
        ms = NS_PER_MS
        regions = [(0, 4 * ms, "forward"), (3 * ms, 5 * ms, "sample"), (8 * ms, 9 * ms, "forward")]
        spans = [(start, end) for start, end, _ in regions]
        result = distribution(regions, (0, 10 * ms), spans, 0, [(6 * ms, 9 * ms)])
        self.assertEqual(result["summed_region_ms"], 7)
        self.assertEqual(result["union_region_ms"], 6)
        self.assertEqual(result["inter_region_gap_ms"], 3)
        self.assertEqual(result["gap_with_any_enqueued_unpicked_unit_ms"], 2)

    def test_compare_pairs_by_request_and_reports_the_first_different_token(self):
        def request(name, tokens):
            return {"id": name, "cut": 2, "prompt": 128, "tokens": tokens}

        first = request("first", [0, 7])
        second = request("second", [2, 5])
        native = {"requests": [second, first]}
        split = {"requests": [request("first", [0, 9]), second]}
        result = compare_outputs(split, native, "trial", {})
        self.assertEqual(result["matching_requests"], 1)
        self.assertEqual(result["matching_positions"], 3)
        self.assertEqual(result["first_difference_histogram_1based"], {2: 1})
        with self.assertRaisesRegex(ValueError, "duplicate request ID"):
            compare_outputs({"requests": [second, second]}, native, "trial", {})
