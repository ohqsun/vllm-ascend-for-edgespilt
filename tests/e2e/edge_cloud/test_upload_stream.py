# SPDX-License-Identifier: Apache-2.0
from types import MethodType, SimpleNamespace

import torch

from vllm_ascend.edge_cloud.protocol import Layout, Work
from vllm_ascend.edge_cloud.worker import SegmentWorker


def test_packed_wire_order_and_lifetime(edge_cloud_target):
    """Verify both planes for every request on an actual upload stream."""
    cfg = Layout((2, 4), (8, 16), (4, 8), overlap_uploads=True, pack_decode_uploads=True)
    worker = SimpleNamespace(layout=cfg, device=torch.device("npu:0"), dtype=torch.float16,
                             width=4, inputs={}, upload=torch.npu.Stream(), _refresh_clock=lambda: None)
    worker._from_wire = MethodType(SegmentWorker._from_wire, worker)
    items = []
    expected = {}
    for i in range(3):
        unit = Work(str(i), 1, i%2, 9, 1, "decode", True)
        pair = tuple(torch.full((1, 4), 10*i+j, dtype=torch.float16) for j in (1, 2))
        items.append((unit, tuple(t.numpy().tobytes() for t in pair)))
        expected[unit.request] = pair
    SegmentWorker._put_decode_group(worker, items)
    first = worker.inputs.pop("0")
    first[1].synchronize()
    for key in ("1", "2"):
        pair, complete = worker.inputs[key]
        assert complete is first[1]
        for tensor, target in zip(pair, expected[key], strict=True):
            torch.testing.assert_close(tensor.cpu(), target, rtol=0, atol=0)
        assert pair[0].untyped_storage().data_ptr() == first[0][0].untyped_storage().data_ptr()
