# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm_ascend.edge_cloud.metrics import cloud_accounting
from vllm_ascend.edge_cloud.profile import Costs, signature
from vllm_ascend.edge_cloud.protocol import Work
from vllm_ascend.edge_cloud.scheduler import MissingEstimate


def test_measured_profile_rejects_missing_shapes():
    unit = Work("r", 1, 2, 9, 1, "decode", True)
    key = signature(2, (unit,), 128, set())
    c = Costs({key: 1.2}, 128, set())
    assert c(2, (unit,)) == 1.2
    with pytest.raises(MissingEstimate):
        c(3, (unit,))


def test_four_stage_accounting():
    a = {"request": "4a", "step": 0, "entry": 3}
    rows = [{"kind": "ready", "unit": a, "ready_ns": 200000, "enq_ns": 200000}]
    def ns(ms):
        return round(ms * 1e6)
    for i, (s, e) in enumerate([(2.5, 4.5), (5, 7.5), (8, 10.5), (11, 14)]):
        action = {"cycle": 0, "stage": i, "inherited": 0,
                  "members": [a] if i == 3 else []}
        rows.extend([{"kind": "plan", "action": action, "pick_ns": ns(10)},
                     {"kind": "completed", "action": action, "s_ns": ns(s),
                      "npu_ms": e-s}])
    stats = cloud_accounting(rows)
    assert stats["cloud_npu_ms"] == 10
    assert rows[-1]["s_ns"] / 1e6 + rows[-1]["npu_ms"] - 2 == 12
    assert stats["by_entry"][3]["queue_ms"] == [9.8]


def test_default_profile_covers_non_power_of_two_chunks_and_exact_graph_context():
    from vllm_ascend.edge_cloud.profile import shapes
    from vllm_ascend.edge_cloud.protocol import Layout

    layout = Layout((4, 8), (3, 7), (2, 4), max_model_len=16, graph_shapes=((7, 9),))
    rows = list(shapes(layout, None))
    assert (0, [{"phase": "prefill", "count": 3, "start": 5}]) in rows
    assert (1, [{"phase": "decode", "count": 1, "start": 6},
                {"phase": "decode", "count": 1, "start": 8}]) in rows
