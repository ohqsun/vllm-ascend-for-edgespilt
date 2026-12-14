# SPDX-License-Identifier: Apache-2.0
"""Teacher-force real token histories and compare eager and independent graph slots.

Run on the four cloud ranks in an isolated process. The test also loads the
prefix and tail on TP4 so the three paths receive identical activation tensors.
The service benchmark separately tests the actual TP1/TP4 boundary.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from vllm.config import set_current_vllm_config

from vllm_ascend.edge_cloud import executor
from vllm_ascend.edge_cloud.pages import BatchRows
from vllm_ascend.edge_cloud.protocol import Action, Layout, Work
from vllm_ascend.edge_cloud.worker import SegmentWorker


class ReferenceWorker(SegmentWorker):
    def load_model(self, **kwargs):
        with patch("vllm_ascend.edge_cloud.worker.local_stages",
                   side_effect=lambda layout, entries: tuple(range(-1, layout.b + 2))):
            return super().load_model(**kwargs)


@torch.inference_mode()
def paired_replay_on_rank(w, repeats, drain_pairs=False):
    """Measure consecutive graph calls with the data already staged.

    Run after the real-history check. Reuse its final position for timing
    only. No snapshot, fence, download, or host synchronization intervenes
    between the two graph launches. Both clocks are saved after the pair.
    """
    results = []
    with torch.npu.stream(w.compute):
        for left, a in w.cycles.items():
            for right, b in w.next_cycles.items():
                count = repeats + 2
                x = a.ticks.new_empty((count, *a.ticks.shape))
                y = b.ticks.new_empty((count, *b.ticks.shape))
                for i in range(count):
                    a.graph.replay()
                    if w.layout.cycle_device_handoff:
                        # The two graphs own a connected pair of event nodes.
                        # Copy the counters *after* B. Complete the gate ring
                        # before repeating slot zero, including for 3 slots.
                        alternate = w.handoff.streams[1]
                        with torch.npu.stream(alternate):
                            b.graph.replay()
                            x[i].copy_(a.ticks)
                            y[i].copy_(b.ticks)
                            if w.layout.third_decode_slot:
                                w.third_cycles[right].graph.replay()
                        alternate.synchronize()
                    else:
                        b.graph.replay()
                        x[i].copy_(a.ticks)
                        y[i].copy_(b.ticks)
                        if drain_pairs:
                            if w.layout.third_decode_slot:
                                w.third_cycles[right].graph.replay()
                            w.compute.synchronize()
                previous = x[2:, -2, 0].cpu().tolist()
                following = y[2:, 0, 0].cpu().tolist()
                gaps = [(end - start) / 50 for start, end in zip(previous, following, strict=True)]
                assert len(gaps) == repeats and min(gaps) >= 0
                first = x[2:, 0, 0].cpu().tolist()
                last = y[2:, -2, 0].cpu().tolist()
                assert all(l < a < b < r for l, a, b, r in zip(first, previous, following, last, strict=True))
                results.append(dict(left=left, right=right, prev_tick=previous, next_tick=following, gap_us=gaps,
                                    prev_start=first, next_end=last))
    return results


@torch.inference_mode()
def compare_kernels_on_rank(w):
    """Separate batch-size effects from the KV mask, with synthetic stress inputs.

    Use the first B-only case from check_cycle_model --production-shapes.
    Compare two variable-length eager paths and the production fixed-length
    mask in eager mode. Teacher-forced rows reset the input at every layer.
    The independent paths accumulate any differences through the whole suffix.
    This diagnostic does not relax the separate boundary regression test.
    """
    from vllm_ascend.ops.rotary_embedding import update_cos_sin

    with torch.npu.stream(w.compute), set_current_vllm_config(w.vllm_config):
        stage = w.layout.b
        cap = w.cycles[stage]
        attention = w.attn[stage]
        n = cap.sizes[0]
        pos = 1022 + stage
        width = w.layout.pages_per_full_context
        unit = Work(str(stage), 0, stage, pos, 1, "decode", True)
        table = tuple(range(width * stage + 1, width * (stage + 1) + 1))
        r = w._rows((unit,), (table,))
        a = attention.prepare(r)
        b = attention.prepare(BatchRows(list(range(n + 1)), r.positions + [0] * (n - 1),
                                        r.seq_lens + [1] * (n - 1), r.slots + list(range(1, n)),
                                        r.tables + [[0] * width for _ in range(n - 1)]))
        c = cap.banks[0].batch
        cap.metadata.fill(0, r)
        cap.metadata.upload()
        mask = (cap.kv_index[None, :] > c.positions[:, None]).view(n, 1, 1, w.layout.max_model_len)
        next(iter(c.metadata.values())).cycle_kv_mask = mask
        layers = w.vllm_config.compilation_config.static_forward_context
        for name in attention.names:
            cache = layers[name].kv_cache
            for page in range(4 * width + 1):
                cache[:, page].fill_((page % 9 - 4) / 128)
        gen = torch.Generator().manual_seed(17)
        small = tuple((torch.randn(1, w.width, generator=gen) * 0.03).to(w.device, dtype=w.dtype)
                      for _ in range(2))

        def pad(pair):
            return tuple(torch.cat([x[:1], x.new_zeros((n - 1, w.width))]) for x in pair)

        def run(layer, batch, pair):
            with attention.context(batch):
                update_cos_sin(batch.positions)
                return layer(batch.positions, *pair)

        def diff(pair, ref):
            return max(float((x[:1].float() - y[:1].float()).norm() / y[:1].float().norm().clamp_min(1e-6))
                       for x, y in zip(pair, ref, strict=True))

        wide = masked = pad(small)
        records = []
        for i in range(*w.model.ranges[stage]):
            layer = w.model.model.layers[i]
            teacher = pad(small)
            small = run(layer, a, small)
            wide = run(layer, b, wide)
            masked = run(layer, c, masked)
            forced_wide = run(layer, b, teacher)
            forced_mask = run(layer, c, teacher)
            records.append(dict(layer=i, wide_vs_single=diff(wide, small), masked_vs_single=diff(masked, small),
                                masked_vs_wide=diff(masked, wide), forced_wide_vs_single=diff(forced_wide, small),
                                forced_mask_vs_wide=diff(forced_mask, forced_wide)))
        return records


@torch.inference_mode()
def test_histories_on_rank(worker, sequences, positions):
    w = worker
    pages = w.layout.pages_per_full_context
    last = w.layout.b + 1
    results = []

    def table(i):
        return tuple(range(i * pages + 1, (i + 1) * pages + 1))

    def forward(s, members, tables, pair=None, ids=None):
        attention = w.attn[s]
        batch = attention.prepare(w._rows(members, tables))
        if pair is None:
            with attention.context(batch):
                pair = w.model.embed_input_ids(torch.tensor(ids, device=w.device)), None
        outputs = attention.forward(w.model, batch, *pair)
        if s == last and members[0].phase == "decode":
            with attention.context(batch):
                logits = w.model.last_logits(*outputs)
                return logits.float().cpu() if logits is not None else None
        return outputs

    def compare(h, ref):
        return max(float((x - y).norm() / y.norm().clamp_min(1e-8)) for x, y in zip(h, ref, strict=True))

    def snapshot(output, members):
        n = len(members)
        z = tuple(x[:n] for x in output)
        logits = forward(last, members, tuple(table(u.entry) for u in members), z)
        return tuple(x.float().cpu() for x in z), logits

    with torch.npu.stream(w.compute), set_current_vllm_config(w.vllm_config):
        consumed = 0
        for pos in positions:
            entries = {}
            for i, sequence in enumerate(sequences):
                # Replay teacher tokens since the last check. Earlier device
                # paths may overwrite only the current query's cache slot.
                for start in range(consumed, pos, 256):
                    ids = sequence[start:min(start + 256, pos)]
                    u = Work(str(i), start, i, start, len(ids), "prefill", False)
                    pair = None
                    for s in range(-1, last + 1):
                        pair = forward(s, (u,), (table(i),), pair, ids)
                u = Work(str(i), pos, i, pos, 1, "decode", True)
                pair = None
                for s in range(-1, i):
                    pair = forward(s, (u,), (table(i),), pair, [sequence[pos]])
                entries[i] = (u, tuple(x.clone() for x in pair))
            consumed = pos
            for first in range(last):
                members = ()
                commands = []
                for i in range(first, last):
                    members = (*members, entries[i][0])
                    action = Action(pos, i, members, len(members) - 1)
                    commands.append((action, tuple(table(u.entry) for u in members)))

                def stage(cap):
                    for u in members:
                        ready = torch.npu.Event()
                        ready.record()
                        w.inputs[u.request] = entries[u.entry][1], ready
                    return cap.stage(w, commands)

                def eager():
                    pair = None
                    for a, tables in commands:
                        new = tuple(x.clone() for x in entries[a.stage][1])
                        joined = (new if pair is None else
                                  tuple(torch.cat([x, y]) for x, y in zip(pair, new, strict=True)))
                        pair = forward(a.stage, a.members, tables, joined)
                    return snapshot(pair, members)

                def masked(cap, replay):
                    refs = stage(cap)
                    if replay:
                        cap.graph.replay()
                        output = cap.output
                    else:
                        for j, (bank, (a, _)) in enumerate(zip(cap.banks, commands, strict=True)):
                            mask = (cap.kv_index[None, :] > bank.batch.positions[:, None]).view(
                                -1, 1, 1, w.layout.max_model_len)
                            next(iter(bank.batch.metadata.values())).cycle_kv_mask = mask
                            output = w.attn[a.stage].forward(w.model, bank.batch, *bank.inputs.unbind())
                            if a.stage != w.layout.b:
                                for dest, src in zip(cap.banks[j + 1].inputs.unbind(), output, strict=True):
                                    dest[:a.rows].copy_(src[:a.rows])
                    result = snapshot(output, members)
                    del refs
                    return result

                variable, dynamic_logits = eager()
                padded, padded_logits = masked(w.cycles[first], False)
                actual, actual_logits = masked(w.cycles[first], True)
                other, other_logits = masked(w.next_cycles[first], True)
                if w.layout.third_decode_slot:
                    third, third_logits = masked(w.third_cycles[first], True)
                repeated, repeat_logits = masked(w.cycles[first], True)
                if w.layout.cycle_device_handoff:
                    # Leave the token at slot zero without recapturing a
                    # graph or sending a second, out-of-band primer.
                    for slot in range(1, w.layout.graph_slots):
                        w._graph_capture(slot, first).graph.replay()
                variable_repeat, dynamic_repeat_logits = eager()
                padded_repeat, padded_repeat_logits = masked(w.cycles[first], False)
                row = dict(pos=pos, first=first, active=len(members),
                           dynamic_repeat=compare(variable_repeat, variable),
                           padded_repeat=compare(padded_repeat, padded),
                           vs_padded=compare(actual, padded), vs_dynamic=compare(actual, variable),
                           vs_second_slot=compare(actual, other), vs_repeat=compare(actual, repeated))
                if w.layout.third_decode_slot:
                    row["vs_third_slot"] = compare(actual, third)
                    if actual_logits is not None:
                        row["third"] = third_logits.argmax(-1).tolist()
                if actual_logits is not None:
                    for key, logits in (("dynamic", dynamic_logits), ("padded", padded_logits),
                                        ("dynamic_again", dynamic_repeat_logits),
                                        ("padded_again", padded_repeat_logits),
                                        ("replay", actual_logits), ("other", other_logits),
                                        ("repeat", repeat_logits)):
                        row[key] = logits.argmax(-1).tolist()
                        top, ids = logits.topk(2, dim=-1)
                        row[key + "_top2"] = [
                            dict(ids=index, scores=scores, margin=scores[0] - scores[1])
                            for index, scores in zip(ids.tolist(), top.tolist(), strict=True)
                        ]
                    row["vs_dynamic_logits"] = compare((actual_logits,), (dynamic_logits,))
                    row["dynamic_repeat_logits"] = compare((dynamic_repeat_logits,), (dynamic_logits,))
                    row["padded_repeat_logits"] = compare((padded_repeat_logits,), (padded_logits,))
                    row["vs_repeat_logits"] = compare((repeat_logits,), (actual_logits,))
                    row["vs_padded_logits"] = compare((actual_logits,), (padded_logits,))
                    row["teacher_next"] = [sequences[u.entry][pos + 1] for u in members]
                results.append(row)
    return results


@torch.inference_mode()
def check_single_upload_on_rank(w, position):
    """Use the last staged real query. Compare all slots and the wire outputs."""
    pages = w.layout.pages_per_full_context
    reports = []
    assert not w.inputs and not w.running
    for first in range(w.layout.b + 1):
        cap = w.cycles[first]
        # Row zero of the first bank is an input, never the destination of
        # an earlier layer in this suffix. It was staged by test_histories.
        source = cap.banks[0].inputs[:, :1].contiguous().cpu()
        assert torch.isfinite(source).all() and torch.count_nonzero(source)
        frames = w.frames(source)
        unit = Work(str(first), position, first, position, 1, "decode", True)
        table = tuple(range(first * pages + 1, (first + 1) * pages + 1))
        w.put_single_graph_input(unit, frames)
        w.drop_input(unit.request)
        assert not w.inputs and w.preplaced is None
        expected = None
        cases = (False, True, True, False) if w.layout.graph_slots == 2 else (False, True) * 3
        for preplace in cases:
            cycle = w.cycle_serial + 1
            slot = (cycle - 1) % w.layout.graph_slots
            commands = [(Action(cycle, stage, (unit,), int(stage > first)), (table,))
                        for stage in range(first, w.layout.b + 1)]
            if w.layout.single_metadata_lookahead:
                previous = Work(unit.request, unit.step - 1, first, position - 1, 1, "decode", True)
                # Only construct metadata. KV and the actual query stay at
                # the final position from the independent real-history check.
                hint = [(Action(cycle - 1, a.stage, (previous,), a.inherited), t) for a, t in commands]
                assert w._prepare_single_metadata(hint)
            if preplace:
                w.put_single_graph_input(unit, frames)
            else:
                w.put_decode_ready(((unit, frames),))
            selected = w._graph_capture(cycle - 1, first)
            if w.layout.single_metadata_lookahead:
                parts = w.single_cycle_result(commands)
                assert parts[0]["single_metadata_hit"] is preplace
                assert parts[0]["single_metadata_prepared"]
            else:
                w.launch_cycle(commands)
                parts = w.retire_cycle([(cycle, action.stage) for action, _ in commands])
            assert parts[0]["single_graph_upload"] is preplace
            assert parts[0]["graph_input_groups"] == int(not preplace)
            assert parts[0]["graph_slot"] == slot
            assert not w.inputs and not w.running and w.preplaced is None
            exact_input = torch.equal(selected.banks[0].inputs[:, :1].cpu(), source)
            value = tuple(t[0].cpu() for t in selected.output)
            reply = parts[-1]["frames"]
            if expected is None:
                expected = value, reply
            exact = all(torch.equal(a, b) for a, b in zip(value, expected[0], strict=True))
            reports.append(dict(first=first, slot=slot, direct=preplace, input_identical=exact_input,
                                metadata_hit=parts[0].get("single_metadata_hit", False),
                                output_identical=exact, wire_identical=reply == expected[1]))
    return reports


@torch.inference_mode()
def check_pipeline_on_rank(w, position):
    """Hold three independent steps, retire FIFO and check every wraparound.

    Each suffix owns a separate real request and page range. Replay the
    same query at the same position only after its previous fence. Each
    suffix sees every physical slot exactly once in the pipelined pass.
    """
    assert w.layout.graph_slots == 3 and not w.running and not w.inputs
    pages = w.layout.pages_per_full_context
    frames = [w.frames(cap.banks[0].inputs[:, :1].contiguous().cpu()) for cap in w.cycles.values()]
    assert len(frames) == 4
    expected = {}
    pending = []
    results = []

    def submit(first):
        cycle = w.cycle_serial + 1
        unit = Work(str(first), position, first, position, 1, "decode", True)
        table = tuple(range(first * pages + 1, (first + 1) * pages + 1))
        commands = [(Action(cycle, stage, (unit,), int(stage > first)), (table,))
                    for stage in range(first, w.layout.b + 1)]
        assert first not in [entry for entry, _, _ in pending]
        w.put_inputs(((unit, frames[first]),))
        w.launch_cycle(commands, notify=False)
        pending.append((first, cycle, [(cycle, a.stage) for a, _ in commands]))
        return commands

    def consume():
        depth = len(pending)
        first, cycle, keys = pending.pop(0)
        parts = w.retire_cycle(keys)
        slot = parts[0]["graph_slot"]
        assert slot == (cycle - 1) % 3
        cap = w._graph_capture(cycle - 1, first)
        entry = tuple(t[0].cpu() for t in cap.output)
        wire = parts[-1]["frames"]
        if first not in expected:
            expected[first] = entry, wire
            return
        reference, reply = expected[first]
        results.append(dict(first=first, cycle=cycle, slot=slot, depth=depth,
                            start=parts[0]["tick_start"], end=parts[-1]["tick_end"],
                            wire_identical=wire == reply,
                            output_identical=all(torch.equal(a, b) for a, b in zip(reference, entry, strict=True))))

    for first in range(4):
        submit(first)
        consume()
    for index in range(12):
        commands = submit(index % 4)
        if len(pending) == 3:
            if index == 2:
                # The storage guard must run before staging, even if the NPU
                # has already finished and only host retirement is pending.
                try:
                    w.launch_cycle(commands, notify=False)
                except RuntimeError as exc:
                    assert "live graph slot" in str(exc)
                else:
                    raise AssertionError("allowed a fourth unretired graph")
            consume()
    while pending:
        consume()
    assert not w.running and not w.inputs and len(results) == 12
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("trace", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--kernel-report", type=Path)
    parser.add_argument("--pair-report", type=Path)
    parser.add_argument("--drain-pairs", action="store_true",
                        help="Drain after each measured pair for a matched graph handoff control")
    parser.add_argument("--probe-report", type=Path, help="Also inspect a repeated trace prompt near a divergence")
    parser.add_argument("--single-upload-report", type=Path, help="Check the single-row direct H2D on both slots")
    parser.add_argument("--prepare-successor", action="store_true", help="Test checked next-position metadata")
    parser.add_argument("--pipeline-report", type=Path, help="Check three concurrent decode captures")
    parser.add_argument("--device-handoff", action="store_true", help="Gate adjacent replays on the NPU")
    parser.add_argument("--probe-suffix", default="-task14")
    parser.add_argument("--probe-token", type=int, default=184, help="One-based output token in the trace")
    args = parser.parse_args()
    if args.prepare_successor and not args.single_upload_report:
        parser.error("--prepare-successor needs --single-upload-report")
    prompts = [json.loads(line) for line in args.trace.read_text().splitlines()][:4]
    answer = {q["request"]: q["tokens"] for q in json.loads(args.result.read_text())["requests"]}
    assert [q["cut"] for q in prompts] == [2, 4, 6, 8]
    sequences = [q["prompt_ids"] + answer[q["request"]] for q in prompts]
    assert all(len(s) == 2048 for s in sequences)
    layout = Layout((2, 4, 6, 8), (512, 1024, 1536, 2048), (16, 32, 48, 64),
                    decode_tokens=(16, 32, 48, 64), max_model_len=2048, blocks=65,
                    frozen_cycle_graph=True, retire_cycle_together=True, overlap_uploads=True,
                    pack_decode_uploads=True, async_cycle=True, cycle_lookahead=True, compact_cycle_inputs=True,
                    decode_upload_receipt=bool(args.single_upload_report),
                    single_graph_upload=bool(args.single_upload_report),
                    cycle_notify=args.prepare_successor, single_session_result=args.prepare_successor,
                    single_metadata_lookahead=args.prepare_successor, third_decode_slot=bool(args.pipeline_report),
                    cycle_device_handoff=args.device_handoff)
    default_args = executor.EngineArgs

    def reference(**kwargs):
        kwargs["worker_cls"] = "tests.e2e.edge_cloud.check_cycle_history.ReferenceWorker"
        return default_args(**kwargs)

    with patch.object(executor, "EngineArgs", side_effect=reference):
        engine = executor.SegmentExecutor(args.model, layout, None, args.tp, dtype="bfloat16")
    try:
        rows = engine.engine.collective_rpc(test_histories_on_rank, args=(sequences, (1024, 1152, 2046)))
        args.output.write_text(json.dumps(rows, indent=2))
        if args.pair_report:
            pairs = engine.engine.collective_rpc(paired_replay_on_rank, args=(32, args.drain_pairs))
            args.pair_report.write_text(json.dumps(pairs, indent=2))
        if args.single_upload_report:
            direct = engine.engine.collective_rpc(check_single_upload_on_rank, args=(2046,))
            args.single_upload_report.write_text(json.dumps(direct, indent=2))
            assert all(len(rank) == 8 * layout.graph_slots for rank in direct)
            assert all(r["input_identical"] and r["output_identical"] and r["wire_identical"]
                       for rank in direct for r in rank)
        if args.pipeline_report:
            pipeline = engine.engine.collective_rpc(check_pipeline_on_rank, args=(2046,))
            args.pipeline_report.write_text(json.dumps(pipeline, indent=2))
            for rank in pipeline:
                assert len({(r["first"], r["slot"]) for r in rank}) == 12
                assert all(r["output_identical"] and r["wire_identical"] for r in rank)
                assert all(a["end"] < b["start"] for a, b in zip(rank, rank[1:]))
        if args.kernel_report:
            kernels = engine.engine.collective_rpc(compare_kernels_on_rank)
            args.kernel_report.write_text(json.dumps(kernels, indent=2))
        if args.probe_report:
            chosen = sorted((q for q in map(json.loads, args.trace.read_text().splitlines())
                             if q["request"].endswith(args.probe_suffix)), key=lambda q: q["cut"])
            assert [q["cut"] for q in chosen] == [2, 4, 6, 8]
            assert len({tuple(q["prompt_ids"]) for q in chosen}) == 1
            assert 3 <= args.probe_token < min(len(answer[q["request"]]) for q in chosen)
            seq = [q["prompt_ids"] + answer[q["request"]] for q in chosen]
            pos = len(chosen[0]["prompt_ids"]) + args.probe_token - 2
            assert len({tuple(s[:pos + 1]) for s in seq}) == 1
            # All paths use identical teacher tokens through the probed
            # position. The following step resumes each trace's own history.
            probe = engine.engine.collective_rpc(test_histories_on_rank, args=(seq, (pos-1, pos, pos+1)))
            args.probe_report.write_text(json.dumps(dict(position=pos, token=args.probe_token,
                requests=[q["request"] for q in chosen], ranks=probe), indent=2))
        # Save every diagnostic even on a strict failure. Check eager repeats
        # independently of the graph to distinguish reduction sensitivity
        # from slot reuse. Do not relax the production-history assertions.
        for suite in ([rows, probe] if args.probe_report else [rows]):
            for rank in suite:
                assert len(rank) == 12
                for row in rank:
                    assert row["vs_padded"] == row["vs_second_slot"] == row["vs_repeat"] == 0
                    if args.pipeline_report:
                        assert row["vs_third_slot"] == 0
                    assert row["dynamic_repeat"] == row["padded_repeat"] == 0
            for row in suite[0]:
                assert row["replay"] == row["padded"] == row["other"] == row["repeat"]
                if args.pipeline_report:
                    assert row["replay"] == row["third"]
                assert row["dynamic"] == row["dynamic_again"] and row["padded"] == row["padded_again"]
        for row in rows[0]:
            assert row["replay"] == row["dynamic"]
        print("All primary dynamic/padded/slot/repeat greedy decisions matched.", flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
