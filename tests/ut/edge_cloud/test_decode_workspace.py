# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import torch

from vllm_ascend.edge_cloud.device import DecodeWorkspace
from vllm_ascend.edge_cloud.pages import BatchRows
from vllm_ascend.edge_cloud.protocol import Layout, Work


def test_reuse_preserves_inherited_rows_and_exposes_only_active_extent():
    cfg = Layout((2, 4), (4, 8), (2, 4), max_model_len=256, block_size=128)
    workspace = DecodeWorkspace(cfg, "cpu")
    first = Work("a", 2, 0, 128, 1, "decode", True)
    fresh = Work("b", 4, 1, 12, 1, "decode", True)
    def rows(units, tables):
        return BatchRows.pack(units, tables, cfg.block_size, cfg.pages_per_full_context)
    workspace.fill(rows((first,), ((3, 5),)), 0)
    workspace.fill(rows((fresh,), ((8,),)), 1)
    identity = SimpleNamespace(device_batch=lambda *args: args)
    pos, tables, slots, offsets, lengths, lens_list, ends, max_q = workspace.batch(identity, (first, fresh))
    assert pos.tolist() == [128, 12] and slots.tolist() == [640, 1036]
    assert tables.tolist() == [[3, 5], [8, 0]]
    assert offsets.tolist() == [0, 1, 2] and lengths.tolist() == lens_list == [129, 13]
    assert ends == [1, 2] and max_q == 1
    ptr = pos.data_ptr()
    workspace.fill(rows((fresh,), ((7,),)), 0)
    pos, tables, *_ = workspace.batch(identity, (fresh,))
    assert pos.data_ptr() == ptr and pos.tolist() == [12] and tables.tolist() == [[7, 0]]
