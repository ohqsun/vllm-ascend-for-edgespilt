# SPDX-License-Identifier: Apache-2.0
"""Compare packed edge RPCs with individual RPCs on disjoint physical KV pages."""

import torch

from vllm_ascend.edge_cloud.model import local_stages
from vllm_ascend.edge_cloud.pages import PageLedger
from vllm_ascend.edge_cloud.protocol import Layout, Work

from .test_npu_path import role


def test_packed_prefix_tail_and_seeded_sampling(edge_cloud_target, edge_cloud_dtype):
    checkpoint, cards = edge_cloud_target
    layout = Layout((2, 4), (128, 256), (2, 8), blocks=17, max_model_len=192)
    entries = (0, 0, 1)
    tail = layout.b + 1
    ledger = PageLedger(layout, local_stages(layout, (0, 1)))
    for mode in ("single", "packed"):
        for i, entry in enumerate(entries):
            assert ledger.open(f"{mode}-{i}", entry, 140, (*range(-1, entry), tail))

    offsets = [0, 0, 0]
    with role(layout, (0, 1), cards[:1], checkpoint, edge_cloud_dtype) as rpc:
        for step, counts in enumerate(((126, 125, 4), (2, 3, 3), (1, 1, 1), (1, 1, 1))):
            expected = []
            for mode in ("single", "packed"):
                prefix, tails = [], []
                for i, (entry, count) in enumerate(zip(entries, counts, strict=True)):
                    emit = step >= 2 or (step == 1 and i != 1)
                    unit = Work(f"{mode}-{i}", step, entry, offsets[i], count,
                                "decode" if step >= 2 else "prefill", emit)
                    ledger.begin(unit)
                    ids = tuple(100 + (offsets[i] + j + 7 * i) % 137 for j in range(count))
                    prefix.append((unit, ids, {s: ledger.table(unit, s) for s in range(-1, entry)}))
                if mode == "single":
                    frames = [rpc("edge_prefix", *item)[0] for item in prefix]
                else:
                    frames = [*rpc("edge_prefix_batch", prefix[:2])[0], rpc("edge_prefix", *prefix[2])[0]]
                for i, ((unit, _, _), pair) in enumerate(zip(prefix, frames, strict=True)):
                    tails.append((unit, pair, ledger.table(unit, tail), 0.7 if i == 1 else 0.0, 3 + i))
                samples = ([rpc("edge_tail", *item, True)[0] for item in tails] if mode == "single"
                           else rpc("edge_tail_batch", tails, True)[0])
                if mode == "single":
                    expected = samples
                else:
                    for item, reference in zip(samples, expected, strict=True):
                        if reference is None:
                            assert item is None
                        else:
                            assert item[0] == reference[0]
                            torch.testing.assert_close(torch.tensor(item[1]), torch.tensor(reference[1]),
                                                       rtol=0.04, atol=0.35)
                for unit, *_ in prefix:
                    ledger.finish(unit)
            offsets = [p + n for p, n in zip(offsets, counts, strict=True)]
