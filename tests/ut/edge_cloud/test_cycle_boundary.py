# SPDX-License-Identifier: Apache-2.0
from itertools import combinations_with_replacement
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.edge_cloud.cycle_graph import Bank, CycleGraph, expanded_capacities, fits_reserved
from vllm_ascend.edge_cloud.pages import BatchRows
from vllm_ascend.edge_cloud.protocol import Action, Layout, Work


def test_overflow_layout_preserves_every_legal_suffix_plan():
    limits = (4, 8, 12, 16)
    assert not fits_reserved((1, 8, 8, 8), limits)
    for start in range(len(limits)):
        suffix = limits[start:]
        expanded = expanded_capacities(suffix)
        for counts in combinations_with_replacement(range(1, 17), len(suffix)):
            if all(n <= cap for n, cap in zip(counts, suffix)):
                assert fits_reserved(counts, expanded)


@pytest.mark.parametrize("shapes", [(), ((0, 1),), ((2, 1),), ((1, 9),), ((1, 1, 1),)])
def test_invalid_exact_capture_shapes(shapes):
    with pytest.raises(ValueError):
        Layout((2, 4), (8, 16), (4, 8), frozen_cycle_graph=True, cycle_boundary="exact",
               cycle_exact_shapes=shapes)


def test_exact_suffixes_and_masked_default():
    assert Layout((2, 4), (8, 16), (4, 8)).cycle_boundary == "masked"
    Layout((2, 4), (8, 16), (4, 8), frozen_cycle_graph=True, cycle_boundary="exact",
           cycle_exact_shapes=((3,), (1, 5)))


def test_sparse_metadata_and_new_activations_follow_physical_rows():
    cap = CycleGraph.__new__(CycleGraph)
    cap.boundary = "reserved"
    cap.banks = []
    worker = SimpleNamespace(inputs={}, upload_traces={}, compute=Mock(),
                             _rows=lambda units,tables: BatchRows.pack(units,tables,128,2))
    units, commands = [], []
    for stage, capacity in enumerate((2, 4, 6)):
        devices = tuple(torch.empty(shape, dtype=torch.int32) for shape in ((capacity,),(capacity,2),(capacity,)))
        cap.banks.append(Bank(torch.full((2,capacity,1),-1), SimpleNamespace(slots=devices[2]),
                              tuple(torch.empty_like(t) for t in devices),devices,range(capacity)))
        unit = Work(str(stage), 1, stage, 12+stage, 1, "decode", True)
        units.append(unit)
        worker.inputs[unit.request] = ((torch.full((1,1),stage),torch.full((1,1),stage+10)),None)
        commands.append((Action(1,stage,tuple(units),stage),tuple((i+1,) for i in range(stage+1))))
    cap.stage(worker,commands)
    assert cap.output_rows == [0,2,4]
    last = cap.banks[-1]
    assert last.devices[0].tolist() == [12,0,13,0,14,0]
    assert last.devices[2].tolist() == [140,1,269,3,398,5]
    assert last.inputs[0,:,0].tolist() == [-1,-1,-1,-1,2,-1]
