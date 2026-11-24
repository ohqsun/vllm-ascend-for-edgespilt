# SPDX-License-Identifier: Apache-2.0
from examples.disaggregated.edge_cloud.benchmark_suffix import cases
from vllm_ascend.edge_cloud.protocol import Layout


def test_suffix_grid_covers_large_decode_and_mixed_shapes_with_disjoint_kv():
    layout = Layout((2, 4, 6, 8), (16, 32, 48, 64), (4, 8, 12, 16), blocks=65, block_size=128, max_model_len=256)
    observed = set()
    for key, members, tables in cases(layout):
        size, prefill, inherited = key
        assert len(members) == size and sum(u.count for u in members) <= layout.tokens[-1]
        assert inherited < size and sum(u.phase == "prefill" for u in members) == bool(prefill)
        pages = [p for table in tables for p in table]
        assert len(pages) == len(set(pages)) and 0 < min(pages) <= max(pages) < layout.blocks
        assert all(len(t) == (u.end + layout.block_size - 1) // layout.block_size for u, t in zip(members,tables))
        observed.add(key)
    assert all((n, q, 3*n//4) in observed for n in (8, 12, 16) for q in (0, 16, 24))
