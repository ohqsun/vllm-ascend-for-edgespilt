# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.edge_cloud.graph_inputs import GraphRows, SingleRow, copy_additions
from vllm_ascend.edge_cloud.pages import BatchRows
from vllm_ascend.edge_cloud.protocol import Action, Layout, Work


def test_single_row_reuses_both_planes_without_writing_padding():
    pair = SingleRow(5, torch.bfloat16, pinned=False)
    bank = SimpleNamespace(inputs=torch.full((2, 16, 5), -42, dtype=torch.bfloat16))
    for i in range(3):
        src = torch.arange(10, dtype=torch.bfloat16).view(2, 5) + i
        frames = tuple(x.view(torch.uint8).numpy().tobytes() for x in src.unbind())
        pair.copy(frames, bank)
        assert torch.equal(bank.inputs[:, 0], src)
        assert torch.all(bank.inputs[:, 1:] == -42)


def test_compact_metadata_has_independent_stage_pages_and_resets_padding():
    layout = Layout((2, 4), (8, 16), (4, 8), max_model_len=256)
    buf = GraphRows(layout, "cpu", (2, 4), pinned=False)
    a = Work("a", 1, 0, 127, 1, "decode", True)
    b = Work("b", 2, 1, 128, 1, "decode", True)
    buf.fill(0, BatchRows.pack((a,), ((7,),), 128, 2))
    buf.fill(1, BatchRows.pack((a, b), ((5,), (3, 8)), 128, 2))
    buf.upload()
    assert buf.banks[0][2].tolist() == [7*128+127, 1]
    assert buf.banks[1][2].tolist() == [5*128+127, 8*128, 2, 3]
    assert buf.banks[1][0].tolist() == [127, 128, 0, 0]
    buf.fill(1, BatchRows.pack((b,), ((6, 11),), 128, 2))
    buf.upload()
    assert buf.banks[0][1].tolist() == [[7, 0], [0, 0]]
    assert buf.banks[1][1].tolist() == [[6, 11], [0, 0], [0, 0], [0, 0]]
    assert buf.banks[1][2].tolist() == [11*128, 1, 2, 3]
    with pytest.raises(ValueError, match="live graph rows"):
        buf.fill(0, BatchRows())


@pytest.mark.parametrize("order,groups", [((0, 1, 2), 1), ((2, 0, 1), 2), ((2, 1, 0), 3)])
def test_copy_additions_keeps_fcfs_and_inherited_rows(order, groups):
    slab = torch.arange(24).view(2, 3, 4)
    ready = object()
    worker = SimpleNamespace(inputs={}, upload_traces={}, input_groups={})
    target = torch.full((2, 5, 4), -1)
    inherited = Work("first", 1, 0, 128, 1, "decode", True)
    units = [inherited]
    for i in order:
        unit = Work(str(i), 1, 1, 128, 1, "decode", True)
        units.append(unit)
        worker.inputs[str(i)] = (slab[:, i:i+1].unbind(), ready)
        worker.input_groups[str(i)] = (slab, i)
    stream = Mock()
    refs = []
    assert copy_additions(worker, target, Action(1, 1, tuple(units), 1), stream, {}, refs) == groups
    assert len(refs) == 3 and not worker.inputs and not worker.input_groups
    stream.wait_event.assert_called_once_with(ready)
    assert torch.equal(target[:, 1:4], slab[:, list(order)])
    assert torch.all(target[:, [0, 4]] == -1)


def test_compact_metadata_rejects_unpacked_uploads():
    with pytest.raises(ValueError, match="compact_cycle_inputs"):
        Layout((2,), (8,), (8,), frozen_cycle_graph=True, compact_cycle_inputs=True)
