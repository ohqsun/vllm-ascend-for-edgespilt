# SPDX-License-Identifier: Apache-2.0
from vllm_ascend.edge_cloud.graphs import select_graph
from vllm_ascend.edge_cloud.protocol import Work


def test_replay_requires_exact_ordered_contexts_and_all_decode():
    d = Work("a", 2, 0, 128, 1, "decode", True)
    e = Work("b", 3, 2, 9, 1, "decode", True)
    p = Work("p", 0, 2, 9, 1, "prefill", True)
    keys = {(2, (129, 10))}
    assert select_graph(2, (d, e), keys) == ((129, 10), "graph/129,10")
    for stage, units in ((1, (d, e)), (2, (e, d)), (2, (d,)), (2, (d, p))):
        assert select_graph(stage, units, keys)[0] is None
