# SPDX-License-Identifier: Apache-2.0
"""Exact-shape ACL graphs for the paged FIA decode path."""

from dataclasses import dataclass

import torch

from .pages import BatchRows


def select_graph(stage, members, keys):
    if any(u.phase != "decode" or u.count != 1 for u in members):
        return None, "eager/prefill"
    lengths = tuple(u.end for u in members)
    if (stage, lengths) in keys:
        return lengths, "graph/" + ",".join(map(str, lengths))
    return None, "eager/shape"


@dataclass
class Capture:
    graph: object
    batch: object
    inputs: torch.Tensor
    outputs: tuple


class DecodeGraphs:
    def __init__(self, worker):
        self.worker = worker
        self.graphs = {}

    def candidates(self):
        w = self.worker
        return [(s, lens) for s in w.stages if 0 <= s <= w.layout.b
                for lens in w.layout.graph_shapes
                if len(lens) <= min(w.layout.decode_limits[s], w.layout.sequences[s], w.layout.block_size)]

    def capture(self, keys):
        w = self.worker
        width = (w.layout.max_model_len + w.layout.block_size - 1) // w.layout.block_size
        stream = torch.npu.Stream(device=w.device)
        stream.wait_stream(w.compute)
        with torch.npu.stream(stream):
            for stage, lengths in keys:
                n = len(lengths)
                # Capture never touches live pages. Each dummy write has a distinct scratch slot.
                rows = BatchRows(list(range(n + 1)), [x - 1 for x in lengths], list(lengths),
                                 list(range(n)), [[0] * width for _ in lengths])
                attn = w.attn[stage]
                batch = attn.prepare(rows)
                inputs = torch.zeros((2, n, w.width), device=w.device, dtype=w.dtype)
                attn.forward(w.model, batch, inputs[0], inputs[1])
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    outputs = attn.forward(w.model, batch, inputs[0], inputs[1])
                self.graphs[stage, lengths] = Capture(graph, batch, inputs, outputs)
        w.compute.wait_stream(stream)
        stream.synchronize()

    def forward(self, action, batch, hidden, residual):
        w = self.worker
        lengths, mode = select_graph(action.stage, action.members, {} if w.force_eager else self.graphs)
        if lengths is None:
            return w.attn[action.stage].forward(w.model, batch, hidden, residual), mode, ()
        cap = self.graphs[action.stage, lengths]
        before, staged, replayed, saved = (torch.npu.Event(enable_timing=True) for _ in range(4))
        before.record()
        cap.batch.positions.copy_(batch.positions)
        cap.batch.tables.copy_(batch.tables)
        cap.batch.slots.copy_(batch.slots)
        cap.inputs[0].copy_(hidden)
        cap.inputs[1].copy_(residual)
        staged.record()
        cap.graph.replay()
        replayed.record()
        outputs = tuple(x.clone() for x in cap.outputs)
        saved.record()
        return outputs, mode, ((before, staged), (replayed, saved))
