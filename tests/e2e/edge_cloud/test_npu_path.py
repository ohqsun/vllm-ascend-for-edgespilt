# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare all cuts with an independent full-model reference across a physical KV page."""

import json
import multiprocessing as mp
import os
import time
import traceback
from contextlib import contextmanager
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.edge_cloud.model import local_stages
from vllm_ascend.edge_cloud.pages import PageLedger
from vllm_ascend.edge_cloud.protocol import Layout, Work
from vllm_ascend.edge_cloud.scheduler import FixedAB
from vllm_ascend.edge_cloud.transport import split_frames

def run_role(conn, layout, entries, tp, checkpoint, dtype):
    from vllm_ascend.edge_cloud.executor import SegmentExecutor
    engine = None
    try:
        engine = SegmentExecutor(checkpoint, layout, entries, tp, dtype=dtype)
        conn.send((True, None))
        while (call := conn.recv()) is not None:
            method, args = call
            conn.send((True, engine.rpc(method, *args)))
    except Exception:
        conn.send((False, traceback.format_exc()))
    finally:
        if engine is not None:
            engine.close()
        conn.close()


@contextmanager
def role(layout, entries, cards, checkpoint, dtype):
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=run_role, args=(child, layout, entries, len(cards), checkpoint, dtype))
    with patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": ",".join(cards),
                                 "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}):
        process.start()
    child.close()

    def read():
        assert parent.poll(600), "target worker timed out"
        ok, data = parent.recv()
        assert ok, data
        return data

    def rpc(method, *args):
        parent.send((method, args))
        return read()

    try:
        read()
        yield rpc
    finally:
        if process.is_alive():
            parent.send(None)
        process.join(15)
        if process.is_alive():
            process.terminate()
            process.join()
        parent.close()


def test_all_cuts_logits_kv_and_replay(tp, graphs, edge_cloud_target, edge_cloud_dtype, tmp_path):
    from transformers import AutoModelForCausalLM

    checkpoint, cards = edge_cloud_target
    if len(cards) < tp + 1:
        pytest.skip(f"requires one edge NPU and {tp} cloud NPU(s)")
    reference = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="eager"
    ).cpu().eval()
    shapes = tuple(tuple(range(128, 128+n)) for n in range(1, 5)) if graphs else ()
    layout = Layout((2, 4, 6, 8), (128, 256, 384, 512), (2, 3, 4, 5),
                    blocks=17, max_model_len=192, graph_shapes=shapes)
    entries = tuple(range(4))
    edge_pages = PageLedger(layout, local_stages(layout, entries))
    cloud_pages = PageLedger(layout, tuple(range(4)))
    tokens = [[100 + (j + 3 * i) % 137 for j in range(126 + i + int(i == 0))] for i in entries]
    planner = FixedAB(layout)
    for i in entries:
        assert edge_pages.open(str(i), i, 140, (*range(-1, i), 4))
        assert cloud_pages.open(str(i), i, 140, tuple(range(i, 4)))
    observations = []
    modes = []
    with (role(layout, entries, cards[:1], checkpoint, edge_cloud_dtype) as edge,
          role(layout, None, cards[1:1+tp], checkpoint, edge_cloud_dtype) as cloud):
        for step in range(5):
            units = {}
            for i in entries:
                start, count = (0, 125 + i) if step == 0 else (124 + i + step, 1)
                prefill = step < 2 or (step == 2 and i == 0)
                emit = step > 0 and (step > 1 or i != 0)
                unit = Work(str(i), step, i, start, count, "prefill" if prefill else "decode", emit)
                edge_pages.begin(unit)
                cloud_pages.begin(unit)
                prefix = {s: edge_pages.table(unit, s) for s in range(-1, i)}
                frames = edge("edge_prefix", unit, tokens[i][start:unit.end], prefix)[0]
                cloud("put_input", unit, frames)
                units[unit.request] = unit
            # Each put schedules asynchronous H2D and TP distribution.
            deadline = time.monotonic() + 30
            while True:
                ready = cloud("input_ready", list(units))
                if all(set(rank) == set(units) for rank in ready):
                    break
                assert time.monotonic() < deadline
            for r, unit in units.items():
                planner.offer(unit, max(rank[r] for rank in ready))
            pending = []
            def retire():
                key = pending.pop(0)
                limit = time.monotonic() + 90
                while not all(key in rank for rank in cloud("poll", [key])):
                    assert time.monotonic() < limit
                return cloud("retire", key)
            for s in range(4):
                a = planner.next_action()
                assert a.stage == s
                assert a.inherited == s
                if len(pending) == layout.inflight:
                    retire()
                cloud("launch", a, tuple(cloud_pages.table(u, s) for u in a.members))
                pending.append((a.cycle, s))
            while pending:
                reports = retire()
            assert len(reports) == tp
            modes.append([r["mode"] for r in reports])
            if graphs and step == 3:
                assert all(r["mode"] == "graph/128,129,130,131" for r in reports), reports
            else:
                assert all(r["mode"].startswith("eager") for r in reports)
            frames = reports[0]["frames"]
            counts = [u.count for u in a.members]
            row_bytes = reference.config.hidden_size * 2
            for u, pair in zip(a.members, split_frames(frames, counts, row_bytes), strict=True):
                i = u.entry
                result = edge("edge_tail", u, tuple(map(bytes, pair)), edge_pages.table(u, 4),
                              0.0, 0, True)[0]
                edge_pages.finish(u)
                cloud_pages.finish(u)
                if u.emit:
                    with torch.inference_mode():
                        logits = reference(torch.tensor([tokens[i]]), logits_to_keep=1).logits[:, -1].float()
                    token, actual = result
                    actual = torch.tensor(actual)
                    assert actual.shape == logits.shape and torch.isfinite(actual).all()
                    assert token == actual.argmax(-1).item()
                    errors = (actual - logits).abs()
                    observations.append({
                        "step": step, "cut": layout.cuts[i], "positions": len(tokens[i]),
                        "token": token, "fp32_token": logits.argmax().item(),
                        "vocab": logits.numel(), "max_abs": errors.max().item(),
                        "rms": errors.square().mean().sqrt().item(),
                        "outside_tolerance": int((~torch.isclose(actual, logits, rtol=0.04, atol=0.35)).sum()),
                    })
                    # Require top-1 equality where the reference margin exceeds logit error.
                    top = logits.topk(2).values[0]
                    if top[0] - top[1] > 2 * errors.max():
                        assert token == logits.argmax(-1).item()
                    tokens[i].append(token)
                else:
                    assert result is None
    report = {"dtype": edge_cloud_dtype, "tp": tp, "reference_dtype": "float32",
              "rtol": 0.04, "atol": 0.35, "b_modes_by_step_and_rank": modes, "rows": observations}
    (tmp_path / "accuracy.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    assert len(observations) == 15
    mismatches = [row for row in observations if row["outside_tolerance"]]
    assert not mismatches, f"FP32 logit tolerance exceeded on {len(mismatches)} rows: {mismatches}"
