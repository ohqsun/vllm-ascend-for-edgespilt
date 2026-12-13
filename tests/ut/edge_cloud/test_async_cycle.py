# SPDX-License-Identifier: Apache-2.0
"""Rank-local graph completion must not change the user-visible phase order."""

from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.edge_cloud.cloud import Cloud
from vllm_ascend.edge_cloud.protocol import Layout, Message, Work


def controller(**options):
    layout = Layout((2, 4, 6, 8), (4, 8, 12, 16), (4, 8, 12, 16),
                    frozen_cycle_graph=True, retire_cycle_together=True,
                    overlap_uploads=True, async_cycle=True, **options)
    model = SimpleNamespace(hf_text_config=SimpleNamespace(hidden_size=1),
                            dtype=SimpleNamespace(itemsize=2))
    engine = SimpleNamespace(layout=layout, config=SimpleNamespace(model_config=model),
                             rpc=Mock(return_value=[4096] * 4), submit=Mock())
    return Cloud(engine, "weights", observe=Mock()), Mock()


def admit(cloud, sock, name, entry=0, phase="decode"):
    cloud.open(name.encode(), Message("open", name, model_key="weights", entry=entry, length=2))
    cloud.admit(sock)
    unit = Work(name, 0, entry, 0, 1, phase, True)
    cloud.ledger.begin(unit)
    cloud.plan.offer(unit, 0)
    sock.reset_mock()
    return unit


def completion(keys, rank):
    return [dict(s_ns=10 * stage, e_ns=10 * stage + rank, f_ns=10 * stage + rank + 1,
                 frames=(b"ab", b"cd") if stage == 3 and rank == 0 else None)
            for _, stage in keys]


def test_eager_submission_does_not_block_older_retirement():
    from vllm_ascend.edge_cloud.worker import SegmentWorker

    cloud, sock = controller(cycle_lookahead=True, eager_cycle=True, eager_lookahead=True,
                             cycle_notify=True, background_eager=True)
    admit(cloud, sock, "a", phase="prefill")
    cloud.engine.rpc.reset_mock()
    cloud.dispatch()
    command, actions = cloud.engine.rpc.call_args.args
    assert command == "start_eager_cycle"
    keys = cloud.cycle_groups[0]
    older = (keys[0][0] - 1, 3)
    gate = Event()
    rank = SimpleNamespace(layout=cloud.layout, forward_task=None, forward_cycle=None,
                           running={older: True, keys[-1]: True}, cycle_notifier=None,
                           _ready=Mock(return_value=True), retire=Mock(side_effect=lambda key: key),
                           launch_eager_cycle=lambda _: gate.wait(2))
    rank._finish_eager = lambda **kw: SegmentWorker._finish_eager(rank, **kw)
    with ThreadPoolExecutor(max_workers=1) as rank.forward_pool:
        SegmentWorker.start_eager_cycle(rank, actions)
        try:
            assert SegmentWorker.poll_cycle(rank, keys) is None
            assert SegmentWorker.poll_cycle(rank, [older]) == [older]
            assert rank.forward_task is not None
        finally:
            gate.set()
        assert rank._finish_eager(wait=True)
    assert SegmentWorker.poll_cycle(rank, keys) == list(keys)
    assert rank.forward_cycle is None and rank.forward_task is None


def test_cloud_warmup_uses_only_non_overlapping_scratch_rows_before_admission():
    from vllm_ascend.edge_cloud.pages import BatchRows
    from vllm_ascend.edge_cloud.worker import SegmentWorker

    layout = controller(warm_cloud_mixed=True)[0].layout
    rank = SimpleNamespace(layout=layout, cycle_serial=0, inputs={}, running={}, carry={}, forward_task=None,
                           profile_action=Mock(return_value=dict(npu_ms=1.0)))
    reports = SegmentWorker.warm_cloud_mixed(rank)
    assert [r["rows"] for r in reports] == [1, 8]
    assert rank.profile_action.call_count == 2
    for i, call in enumerate(rank.profile_action.call_args_list):
        action, tables = call.args
        assert call.kwargs["force_eager"] and action.stage == i
        assert action.inherited == i and all(t == (0,) for t in tables)
        rows = BatchRows.pack(action.members, tables, layout.block_size, layout.pages_per_full_context)
        assert len(set(rows.slots)) == action.rows and max(rows.slots) < layout.block_size
    rank.cycle_serial = 1
    with pytest.raises(RuntimeError, match="fresh cloud"):
        SegmentWorker.warm_cloud_mixed(rank)
    with pytest.raises(ValueError, match="warm_cloud_mixed"):
        controller(warm_cloud_mixed=True, upload_tokens=(1, 1, 1, 1))


def test_shared_prefill_drains_all_readers_before_recycling(tmp_path, monkeypatch):
    from pathlib import Path
    from vllm_ascend.edge_cloud.input_region import create_input, map_input, read_group

    cloud, sock = controller(shared_eager_input=True)
    readers = []
    monkeypatch.setenv("HOME", str(tmp_path))

    def attach(method, path, size):
        assert method == "map_eager_input"
        readers.extend(map_input(path, size) for _ in range(cloud.ranks))
        return [size] * cloud.ranks

    cloud.shared_input = create_input(attach, cloud.ranks, 12)
    assert not list(Path(tmp_path).iterdir())
    try:
        prompt = Work("a", 0, 0, 0, 2, "prefill", True)
        other = Work("b", 0, 1, 0, 1, "prefill", True)
        last = Work("c", 0, 1, 0, 1, "prefill", True)
        f1, f2, f3 = Future(), Future(), Future()
        cloud.engine.submit.side_effect = [f1, f2, f3]
        cloud.submit_inputs([(prompt, (b"abCD", b"efGH"))])
        cloud.submit_inputs([(other, (b"ij", b"KL"))])
        cloud.submit_inputs([(last, (b"mn", b"op"))])
        assert [c.args[:2] for c in cloud.engine.submit.call_args_list] == [
            ("put_shared_inputs", 0), ("put_shared_inputs", 8), ("put_inputs", ((last, (b"mn", b"op")),))]
        assert cloud.input_position == 12
        f1.set_result(None)
        for region in readers:
            assert read_group(region, 0, (prompt, other), 2) == [
                (prompt, (b"abCD", b"efGH")), (other, (b"ij", b"KL"))]
            with pytest.raises(ValueError, match="exceeds"):
                read_group(region, 8, (prompt,), 2)
        f2.set_result(None)
        f3.set_result(None)
        cloud.finish_upload_commands()
        assert cloud.input_position == 0
        assert not cloud.upload_futures
    finally:
        cloud.shared_input.close()
        for region in readers:
            region.close()


def test_shared_decode_keeps_order_and_reserves_until_mp_ack():
    from vllm_ascend.edge_cloud.worker import SegmentWorker

    with pytest.raises(ValueError, match="shared_decode_input"):
        controller(shared_decode_input=True)
    cloud, sock = controller(shared_eager_input=True, shared_decode_input=True, pack_decode_uploads=True)
    cloud.shared_input = bytearray(16)
    offered = [(Work("late", 0, 2, 0, 1, "decode", True), (b"ab", b"cd")),
               (Work("early", 0, 0, 0, 1, "decode", True), (b"EF", b"GH"))]
    cloud.submit_inputs(list(offered))
    method, offset, units = cloud.engine.submit.call_args.args
    assert (method, offset, units) == ("put_shared_inputs", 0, tuple(u for u, _ in offered))
    assert cloud.input_position == 8
    worker = SimpleNamespace(layout=cloud.layout, width=1, dtype=SimpleNamespace(itemsize=2),
                             shared_input=cloud.shared_input, put_inputs=Mock())
    SegmentWorker.put_shared_inputs(worker, offset, units)
    worker.put_inputs.assert_called_once_with(offered)
    cloud.submit_inputs([(Work("one", 0, 0, 0, 1, "decode", True), (b"ij", b"kl"))])
    assert cloud.engine.submit.call_args.args[0] == "put_inputs"
    assert cloud.input_position == 8
    cloud.finish_upload_commands()
    assert cloud.input_position == 0
    with pytest.raises(ValueError, match="multi-row"):
        SegmentWorker.put_shared_inputs(worker, 0, units[:1])


def test_shared_prefill_rejects_partial_mapping_and_failed_ack(tmp_path, monkeypatch):
    from vllm_ascend.edge_cloud.input_region import create_input, write_group

    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(RuntimeError, match="not all"):
        create_input(lambda *args: [64, None], 2, 64)
    cloud, sock = controller(shared_eager_input=True)
    cloud.shared_input = bytearray(16)
    unit = Work("d", 0, 0, 0, 1, "decode", True)
    cloud.submit_inputs([(unit, (b"ab", b"cd"))])
    assert cloud.engine.submit.call_args.args[0] == "put_inputs"
    with pytest.raises(ValueError, match="mismatch"):
        write_group(cloud.shared_input, 0, [(unit, (b"ab", b""))], 2)
    with pytest.raises(ValueError, match="exceeds"):
        write_group(cloud.shared_input, 15, [(unit, (b"ab", b"cd"))], 2)
    failed = Future()
    failed.set_exception(RuntimeError("copy not acknowledged"))
    cloud.upload_futures.append(failed)
    cloud.input_position = 8
    with pytest.raises(RuntimeError, match="not acknowledged"):
        cloud.finish_upload_commands()
    assert cloud.input_position == 8


def test_failure_on_forward_thread_surfaces_before_another_cycle():
    from vllm_ascend.edge_cloud.worker import SegmentWorker

    with pytest.raises(ValueError, match="background_eager"):
        controller(background_eager=True)
    rank = SimpleNamespace(forward_task=Future(), forward_cycle=6)
    rank.forward_task.set_exception(RuntimeError("eager failed"))
    with pytest.raises(RuntimeError, match="eager failed"):
        SegmentWorker._finish_eager(rank, wait=False)


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_ordered_worker_queue_never_waits_for_previous_issue_or_overtakes_it(graph, fail):
    from vllm_ascend.edge_cloud.worker import SegmentWorker

    with pytest.raises(ValueError, match="queue_eager_successor"):
        controller(queue_eager_successor=True)
    cloud, sock = controller(cycle_lookahead=True, eager_cycle=True, eager_lookahead=True,
                             cycle_notify=True, background_eager=True, queue_eager_successor=True)
    admit(cloud, sock, "a", phase="prefill")
    cloud.engine.rpc.return_value = [True] * 4
    cloud.dispatch()
    first = cloud.engine.rpc.call_args.args
    assert first[0] == "start_ordered_cycle" and not first[-1]
    admit(cloud, sock, "b", phase="decode" if graph else "prefill")
    cloud.dispatch()
    second = cloud.engine.rpc.call_args.args
    assert second[0] == "start_ordered_cycle" and second[-1] == graph
    left, right = cloud.cycle_groups
    gate, started, release = Event(), Event(), Event()
    received = []

    def forward(commands):
        received.append(commands[0][0].cycle)
        if len(received) == 1:
            started.set()
            assert gate.wait(4)
            if fail:
                raise RuntimeError("submission error")
        else:
            assert release.wait(4)

    rank = SimpleNamespace(layout=cloud.layout, forward_task=None, forward_queue={}, running={left[-1]: 1, right[-1]: 1},
                           cycle_notifier=None, _ready=lambda key: True, retire=lambda key: key,
                           launch_eager_cycle=forward, launch_cycle=forward)
    rank._advance_submissions = lambda: SegmentWorker._advance_submissions(rank)
    with ThreadPoolExecutor(max_workers=1) as rank.forward_pool:
        try:
            assert SegmentWorker.start_ordered_cycle(rank, *first[1:])
            assert started.wait(2)
            previous = rank.forward_task
            assert SegmentWorker.start_ordered_cycle(rank, *second[1:])
            assert not previous.done()
            assert SegmentWorker.poll_cycle(rank, left) is None
            with pytest.raises(RuntimeError, match="excess submission"):
                SegmentWorker.start_ordered_cycle(rank, *second[1:])
            gate.set()
            if fail:
                with pytest.raises(RuntimeError, match="submission error"):
                    rank.forward_task.result(timeout=2)
                with pytest.raises(RuntimeError, match="submission error"):
                    SegmentWorker.poll_cycle(rank, left)
                assert received == [left[0][0]]
                return
            previous.result(timeout=2)
            assert SegmentWorker.poll_cycle(rank, left) == list(left)
            assert SegmentWorker.poll_cycle(rank, right) is None
            release.set()
            rank.forward_task.result(timeout=2)
            assert SegmentWorker.poll_cycle(rank, right) == list(right)
            assert rank.forward_task is None and not rank.forward_queue
            assert received == [left[0][0], right[0][0]]
            # A graph with no pending producer runs in the reader as usual.
            rank.launch_cycle = Mock()
            assert not SegmentWorker.start_ordered_cycle(rank, second[1], True)
            rank.launch_cycle.assert_called_once_with(second[1])
        finally:
            gate.set()
            release.set()


def put_eligible(cloud, sock, name, phase="decode"):
    cloud.open(name.encode(), Message("open", name, model_key="weights", entry=0, length=2))
    cloud.admit(sock)
    unit = Work(name, 0, 0, 0, 1, phase, True)
    cloud.ledger.begin(unit)
    cloud.history_ready[name] = 0
    cloud.submit_inputs([(unit, (b"ab", b"cd"))])
    return unit


@pytest.mark.parametrize("last,other,method", [
    (True, False, "put_single_graph_input"), (True, True, "put_decode_ready"), (False, False, "put_decode_ready")
])
def test_direct_graph_upload_needs_an_idle_final_drain(last, other, method):
    cloud, sock = controller(cycle_lookahead=True, compact_cycle_inputs=True, pack_decode_uploads=True,
                             decode_upload_receipt=True, single_graph_upload=True)
    cloud.open(b"one", Message("open", "one", model_key="weights", entry=0, length=2))
    if other:
        cloud.open(b"two", Message("open", "two", model_key="weights", entry=1, length=2))
    cloud.admit(sock)
    unit = Work("one", 0, 0, 0, 1, "decode", True)
    cloud.ledger.begin(unit)
    cloud.history_ready["one"] = 37
    cloud.submit_inputs([(unit, (b"ab", b"cd"))], final=last)
    assert cloud.engine.submit.call_args.args[0] == method
    assert not cloud.plan.queued
    cloud.engine.submit.return_value.result.return_value = [{"one": v} for v in (31, 43, 15, 24)]
    cloud.ready()
    assert cloud.plan.queues[0][0][0] == 43


def test_direct_graph_upload_requires_complete_slot_and_releases_on_cancel():
    from vllm_ascend.edge_cloud.worker import SegmentWorker

    with pytest.raises(ValueError, match="single_graph_upload"):
        controller(single_graph_upload=True)
    unit = Work("x", 1, 3, 333, 1, "decode", True)
    graph = object()
    rank = SimpleNamespace(preplaced=(unit, graph), prepared_single=(graph, unit, ()), inputs={"x": ((), object())},
                           input_groups={}, generators={}, upload_traces={})
    SegmentWorker.drop_input(rank, "y")
    assert rank.preplaced == (unit, graph)
    SegmentWorker.drop_input(rank, "x")
    assert rank.preplaced is None and not rank.inputs and rank.prepared_single is None
    rank.preplaced = (unit, graph)
    rank.inputs["x"] = (), object()
    only = [(SimpleNamespace(members=(unit,)), ())]
    assert SegmentWorker._resolve_preplaced(rank, graph, only)
    assert rank.preplaced is None and not rank.inputs


def test_single_metadata_reuse_requires_the_exact_step_slot_and_all_page_tables():
    from vllm_ascend.edge_cloud.protocol import Action
    from vllm_ascend.edge_cloud.worker import SegmentWorker

    with pytest.raises(ValueError, match="single_metadata_lookahead"):
        controller(single_metadata_lookahead=True)
    u = Work("x", 1, 2, 33, 1, "decode", True)
    cap = object()
    tables = (((10,),), ((12,),))
    commands = [(Action(4, 2 + i, (u,), i), t) for i, t in enumerate(tables)]
    rank = SimpleNamespace(prepared_single=None, layout=SimpleNamespace(block_size=128, max_model_len=256))
    for bank, actual in [(object(), commands), (cap, commands[:1]),
                         (cap, [commands[0], (commands[1][0], ((15,),))]),
                         (cap, [(Action(4, 2, (Work("x", 2, 2, 34, 1, "decode", True),), 0), tables[0]),
                                commands[1]])]:
        rank.prepared_single = cap, u, tables
        assert not SegmentWorker._take_single_metadata(rank, bank, actual)
        assert rank.prepared_single is None
    rank.prepared_single = cap, u, tables
    assert SegmentWorker._take_single_metadata(rank, cap, commands)
    assert not SegmentWorker._take_single_metadata(rank, cap, commands)
    for position in (127, 255):
        rank.prepared_single = cap, u, tables
        at_end = Work("x", 40, 3, position, 1, "decode", True)
        assert not SegmentWorker._prepare_single_metadata(rank, [(Action(4, 3, (at_end,), 0), tables[0])])
        assert rank.prepared_single is None


def test_upload_receipt_preserves_maximum_timestamp_and_removes_query():
    cloud, sock = controller(pack_decode_uploads=True, decode_upload_receipt=True)
    cloud.engine.rpc.reset_mock()
    unit = put_eligible(cloud, sock, "one")
    future = cloud.engine.submit.return_value
    assert cloud.engine.submit.call_args.args[0] == "put_decode_ready"
    future.result.return_value = [{"one": i} for i in (10, 99, 88, 12)]
    cloud.ready()
    cloud.engine.rpc.assert_not_called()
    assert cloud.plan.queues[0][0] == (99, 0, unit)
    future.result.assert_called_once()
    assert cloud.upload_receipt is None and not cloud.uploads
    put_eligible(cloud, sock, "two")
    assert cloud.engine.submit.call_args.args[0] == "put_inputs"


@pytest.mark.parametrize("stamps", [[{"one": 1}] * 3, [{"one": 1}] * 3 + [{}]])
def test_receipt_must_be_unanimous(stamps):
    cloud, sock = controller(pack_decode_uploads=True, decode_upload_receipt=True)
    put_eligible(cloud, sock, "one")
    cloud.engine.submit.return_value.result.return_value = stamps
    with pytest.raises(RuntimeError, match="missing TP"):
        cloud.ready()
    assert not cloud.plan.queued


def test_upload_receipt_never_applies_to_a_reopened_request():
    cloud, sock = controller(pack_decode_uploads=True, decode_upload_receipt=True)
    old = put_eligible(cloud, sock, "one")
    cloud.engine.submit.return_value.result.return_value = [{"one": 12}] * 4
    cloud.receive(sock, b"one", Message("cancel", "one"), ())
    new = put_eligible(cloud, sock, "one")
    assert old == new and old is not new
    cloud.engine.rpc.return_value = [{"one": 88}] * 4
    cloud.ready()
    cloud.engine.rpc.assert_called_with("input_ready", ["one"])
    assert cloud.plan.queues[0][0] == (88, 0, new)


def test_upload_receipt_falls_back_for_prefill_or_independent_transfers():
    from vllm_ascend.edge_cloud.worker import SegmentWorker

    cloud, sock = controller(pack_decode_uploads=True, decode_upload_receipt=True)
    unit = put_eligible(cloud, sock, "one", phase="prefill")
    assert cloud.engine.submit.call_args.args[0] == "put_inputs"
    event = Mock()
    rank = SimpleNamespace(layout=cloud.layout, put_inputs=Mock(), clock=Mock(return_value=44),
                           inputs={"one": (None, event), "two": (None, event)})
    with pytest.raises(ValueError, match="packed decode"):
        SegmentWorker.put_decode_ready(rank, [(unit, ())])
    units = [(Work(name, 1, 0, 1, 1, "decode", True), ()) for name in ("one", "two")]
    assert SegmentWorker.put_decode_ready(rank, units) == {"one": 44, "two": 44}
    event.synchronize.assert_called_once()
    rank.inputs["two"] = (None, Mock())
    with pytest.raises(RuntimeError, match="single decode"):
        SegmentWorker.put_decode_ready(rank, units)


def test_partial_group_does_not_advance_or_publish_tokens():
    cloud, sock = controller()
    admit(cloud, sock, "one")
    cloud.dispatch()
    keys = tuple(cloud.inflight)
    cloud.engine.rpc.return_value = [completion(keys, 0), None, completion(keys, 2), None]
    cloud.retire(sock)
    cloud.engine.rpc.assert_called_with("poll_cycle", keys)
    assert tuple(cloud.inflight) == keys and cloud.ledger.sessions["one"].next_step == 0
    sock.send_multipart.assert_not_called()
    cloud.engine.rpc.return_value = [None, completion(keys, 1), None, completion(keys, 3)]
    cloud.retire(sock)
    assert not cloud.inflight and not cloud.cycle_reports
    assert cloud.ledger.sessions["one"].next_step == 1
    sock.send_multipart.assert_called_once()
    reports = [call.kwargs for call in cloud.observe.call_args_list if call.args == ("completed",)]
    assert len(reports) == 4 and reports[-1]["e_ns"] == 33


def test_single_session_direct_result_has_one_round_trip_and_rechecks_admissions():
    from vllm_ascend.edge_cloud.worker import SegmentWorker

    cloud, sock = controller(single_session_result=True, cycle_notify=True, cycle_lookahead=True)
    admit(cloud, sock, "alone")
    cloud.engine.rpc.reset_mock()
    cloud.dispatch()
    keys = cloud.cycle_groups[0]
    method, commands = cloud.engine.submit.call_args.args
    assert method == "single_cycle_result"
    future = cloud.engine.submit.return_value
    future.result.return_value = [completion(keys, i) for i in range(4)]
    rank = SimpleNamespace(layout=cloud.layout, running={}, launch_cycle=Mock(),
                           retire_cycle=Mock(return_value="done"), cycle_notifier=Mock())
    assert SegmentWorker.single_cycle_result(rank, commands) == "done"
    rank.launch_cycle.assert_called_once_with(commands, notify=False)
    rank.retire_cycle.assert_called_once_with(list(keys))
    rank.cycle_notifier.signal.assert_called_once_with(0)
    admit(cloud, sock, "arrived")
    assert not cloud.can_plan_ahead()
    cloud.retire(sock)
    future.result.assert_called_once()
    assert not cloud.inflight and cloud.single_result is None
    cloud.engine.rpc.assert_not_called()
    cloud.dispatch()
    assert cloud.engine.rpc.call_args.args[0] == "launch_cycle"
    assert cloud.engine.submit.call_count == 1


def test_single_result_requires_every_rank_before_sending():
    cloud, sock = controller(single_session_result=True, cycle_notify=True)
    admit(cloud, sock, "alone", 3)
    cloud.dispatch()
    keys = cloud.cycle_groups[0]
    cloud.engine.submit.return_value.result.return_value = [completion(keys, i) for i in range(3)]
    with pytest.raises(RuntimeError, match="missing single-session"):
        cloud.retire(sock)
    sock.send_multipart.assert_not_called()


def test_single_result_never_delivers_cancelled_work():
    cloud, sock = controller(single_session_result=True, cycle_notify=True)
    admit(cloud, sock, "alone", 3)
    cloud.dispatch()
    keys = cloud.cycle_groups[0]
    cloud.receive(sock, b"alone", Message("cancel", "alone"), ())
    assert "alone" in cloud.ledger.sessions
    cloud.engine.submit.return_value.result.return_value = [completion(keys, i) for i in range(4)]
    cloud.retire(sock)
    assert "alone" not in cloud.ledger.sessions
    sock.send_multipart.assert_not_called()


def test_single_result_requires_notification_mode():
    with pytest.raises(ValueError, match="single_session_result"):
        controller(single_session_result=True)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_shared_output_still_excludes_cancelled_rows(phase):
    cloud, sock = controller(shared_eager_output=True, shared_decode_output=phase == "decode")
    admit(cloud, sock, "cancelled", 3, phase=phase)
    admit(cloud, sock, "keep", 3, phase=phase)
    cloud.dispatch()
    key, = cloud.inflight
    cloud.receive(sock, b"cancelled", Message("cancel", "cancelled"), ())
    cloud.shared_output = b"abcdABCD"
    reports = [completion([key], i)[0] for i in range(4)]
    reports[0].update(frames=None, shared_output_bytes=8)
    cloud.complete(sock, key, reports)
    sock.send_multipart.assert_called_once()
    result = sock.send_multipart.call_args.args[0]
    assert result[0] == b"keep" and result[-2:] == [b"cd", b"CD"]
    assert "cancelled" not in cloud.ledger.sessions


def test_shared_decode_output_requires_an_ordered_host_owner():
    with pytest.raises(ValueError, match="shared_decode_output"):
        controller(shared_decode_output=True)


def test_frozen_eager_cycle_keeps_actions_in_order_and_reuses_the_terminal_fence():
    from vllm_ascend.edge_cloud.worker import SegmentWorker

    cloud, sock = controller(eager_cycle=True, cycle_lookahead=True)
    admit(cloud, sock, "prefix")
    admit(cloud, sock, "deep", 3, phase="prefill")
    cloud.engine.rpc.reset_mock()
    cloud.dispatch()
    cloud.engine.rpc.assert_called_once()
    command, actions = cloud.engine.rpc.call_args.args
    assert command == "launch_eager_cycle"
    assert [a.stage for a, _ in actions] == [0, 1, 2, 3]
    assert all(len(t) == len(a.members) for a, t in actions)
    assert cloud.layout.cloud_stage_slots == 4
    assert not cloud.frozen and len(cloud.cycle_groups) == 1
    plan = [c.kwargs for c in cloud.observe.call_args_list if c.args == ("plan",)]
    assert len(plan) == 4 and all(p["eager_cycle"] and not p["cycle_graph"] for p in plan)
    assert len({p["v_ns"] for p in plan}) == 1
    keys = cloud.cycle_groups[0]
    rank = SimpleNamespace(layout=cloud.layout, free_slots=[0, 1, 2, 3], launch=Mock(), cycle_notifier=Mock(),
                           running={key: SimpleNamespace(safe="fence") for key in keys})
    with pytest.raises(ValueError, match="complete eager suffix"):
        SegmentWorker.launch_eager_cycle(rank, actions[:-1])
    rank.launch.assert_not_called()
    SegmentWorker.launch_eager_cycle(rank, actions)
    assert [call.args for call in rank.launch.call_args_list] == actions
    rank.cycle_notifier.notify.assert_called_once_with(keys[-1][0], "fence")
    rank.free_slots = [0, 1, 2]
    with pytest.raises(RuntimeError, match="insufficient slots"):
        SegmentWorker.launch_eager_cycle(rank, actions)
    admit(cloud, sock, "wait")
    assert not cloud.can_plan_ahead()
    cloud.dispatch()
    assert cloud.plan.queued == {"wait"}
    updates = [completion(keys, i) for i in range(4)]
    updates[0][-1]["frames"] = (b"abXY", b"cdVW")
    cloud.engine.rpc.return_value = updates
    cloud.retire(sock)
    assert not cloud.inflight and not cloud.cycle_groups
    assert [msg.args[0][-2:] for msg in sock.send_multipart.call_args_list] == [[b"ab", b"cd"], [b"XY", b"VW"]]
    cloud.dispatch()
    assert cloud.engine.rpc.call_args.args[0] == "launch_cycle"


def test_eager_cycle_requires_terminal_poll_and_separate_scratch_slots():
    with pytest.raises(ValueError, match="eager_cycle"):
        Layout((2,), (8,), (8,), eager_cycle=True)
    with pytest.raises(ValueError, match="eager_cycle"):
        controller(eager_cycle=True, decode_workspace="ahead")
    cloud, _ = controller()
    assert cloud.layout.cloud_stage_slots == cloud.layout.inflight == 2


@pytest.mark.parametrize("left,right", [("prefill", "prefill"), ("prefill", "decode"), ("decode", "prefill")])
def test_eager_lookahead_preserves_order_and_limits_total_inflight(left, right):
    cloud, sock = controller(eager_cycle=True, cycle_lookahead=True, eager_lookahead=True, cycle_notify=True)
    assert cloud.layout.cloud_stage_slots == 8
    for i, phase in enumerate((left, right, "decode")):
        admit(cloud, sock, str(i), phase=phase)
        assert cloud.can_plan_ahead() == (i == 1)
        cloud.dispatch()
    launches = [c.args[0] for c in cloud.engine.rpc.call_args_list if c.args[0].startswith("launch_")]
    assert launches == [("launch_cycle" if p == "decode" else "launch_eager_cycle") for p in (left, right)]
    assert len(cloud.inflight) == 8 and cloud.plan.queued == {"2"}
    first, second = cloud.cycle_groups
    assert first[-1] == (0, 3) and second[-1] == (1, 3)
    cloud.engine.rpc.return_value = [completion(first, 0), None, None, None]
    cloud.retire(sock)
    assert not cloud.can_plan_ahead()
    sock.send_multipart.assert_not_called()
    cloud.engine.rpc.return_value = [None, *(completion(first, i) for i in (1, 2, 3))]
    cloud.retire(sock)
    assert cloud.can_plan_ahead() and len(cloud.inflight) == 4
    cloud.dispatch()
    assert cloud.cycle_groups[0] == second and len(cloud.inflight) == 8
    assert [cloud.ledger.sessions[str(i)].next_step for i in range(3)] == [1, 0, 0]


@pytest.mark.parametrize("eager,graphs", [(True, False), (False, True)])
def test_eager_lookahead_requires_both_cycle_types(eager, graphs):
    with pytest.raises(ValueError, match="eager_lookahead"):
        controller(eager_cycle=eager, cycle_lookahead=graphs, eager_lookahead=True)


def test_notification_waiter_must_not_sleep_on_a_runnable_second_slot():
    cloud, sock = controller(cycle_lookahead=True, cycle_notify=True)
    admit(cloud, sock, "one")
    cloud.dispatch()
    assert not cloud.can_plan_ahead()
    admit(cloud, sock, "two")
    assert cloud.can_plan_ahead()
    cloud.dispatch()
    assert len(cloud.cycle_groups) == 2 and not cloud.can_plan_ahead()


def test_third_graph_reuses_only_a_retired_slot_and_never_a_live_capture():
    from vllm_ascend.edge_cloud.worker import SegmentWorker

    with pytest.raises(ValueError, match="third_decode_slot"):
        controller(third_decode_slot=True)
    cloud, sock = controller(cycle_lookahead=True, third_decode_slot=True)
    assert cloud.layout.graph_slots == 3 and cloud.layout.cloud_stage_slots == 2
    rank = SimpleNamespace(layout=cloud.layout, cycles={0: "a"}, next_cycles={0: "b"}, third_cycles={0: "c"})
    assert [SegmentWorker._graph_capture(rank, i, 0) for i in range(6)] == list("abcabc")
    for i in range(4):
        admit(cloud, sock, str(i), entry=(i + 1) % 4)
        assert cloud.can_plan_ahead() == (0 < i < 3)
        cloud.dispatch()
    assert len(cloud.cycle_groups) == 3 and cloud.plan.queued == {"3"}
    first, second, third = cloud.cycle_groups
    cloud.engine.rpc.return_value = [completion(first, 0), None, None, None]
    cloud.retire(sock)
    cloud.dispatch()
    assert len(cloud.cycle_groups) == 3 and cloud.plan.queued == {"3"}
    assert not cloud.can_plan_ahead()
    sock.send_multipart.assert_not_called()
    cloud.engine.rpc.return_value = [None, *(completion(first, i) for i in (1, 2, 3))]
    cloud.retire(sock)
    assert cloud.can_plan_ahead()
    cloud.dispatch()
    assert list(cloud.cycle_groups)[:2] == [second, third]
    assert cloud.cycle_groups[-1][-1] == (3, 3)
    assert [cloud.ledger.sessions[str(i)].next_step for i in range(4)] == [1, 0, 0, 0]


@pytest.mark.parametrize("prompt_at", [0, 1, 2])
def test_third_graph_never_skips_or_admits_a_mixed_cycle(prompt_at):
    cloud, sock = controller(eager_cycle=True, cycle_lookahead=True, eager_lookahead=True, third_decode_slot=True)
    for i in range(3):
        admit(cloud, sock, str(i), phase="prefill" if i == prompt_at else "decode")
        cloud.dispatch()
    assert len(cloud.cycle_groups) == 2 and not cloud.can_plan_ahead()
    assert cloud.plan.queued == {"2"} and cloud.layout.cloud_stage_slots == 8


def test_partial_group_cancellation_retains_kv_until_final_fence():
    cloud, sock = controller()
    admit(cloud, sock, "one", 3)
    cloud.dispatch()
    keys = tuple(cloud.inflight)
    cloud.engine.rpc.return_value = [completion(keys, 0), None, None, None]
    cloud.retire(sock)
    cloud.receive(sock, b"one", Message("cancel", "one"), ())
    assert "one" in cloud.ledger.sessions
    cloud.engine.rpc.return_value = [None, *(completion(keys, i) for i in (1, 2, 3))]
    cloud.retire(sock)
    assert "one" not in cloud.ledger.sessions
    sock.send_multipart.assert_not_called()


def test_partial_group_detects_duplicate_rank():
    cloud, sock = controller()
    admit(cloud, sock, "one", 2)
    cloud.dispatch()
    keys = tuple(cloud.inflight)
    cloud.engine.rpc.return_value = [completion(keys, 0), None, None, None]
    cloud.retire(sock)
    with pytest.raises(RuntimeError, match="inconsistent"):
        cloud.retire(sock)


@pytest.mark.parametrize("overlap,joint", [(False, False), (True, False), (False, True)])
def test_async_requires_stream_safe_uploads_and_one_fence(overlap, joint):
    with pytest.raises(ValueError, match="async_cycle"):
        Layout((2,), (8,), (8,), frozen_cycle_graph=True, overlap_uploads=overlap,
               retire_cycle_together=joint, async_cycle=True)


def test_two_graphs_use_distinct_requests_and_a_bounded_fifo():
    cloud, sock = controller(cycle_lookahead=True)
    cloud.engine.rpc.reset_mock()
    for name in ("one", "two", "three"):
        admit(cloud, sock, name)
        cloud.dispatch()
    assert list(cloud.plan.queued) == ["three"]
    assert len(cloud.cycle_groups) == 2 and len(cloud.inflight) == 8
    assert [c.args[0] for c in cloud.engine.rpc.call_args_list] == ["launch_cycle", "launch_cycle"]
    keys = cloud.cycle_groups[0]
    cloud.engine.rpc.return_value = [completion(keys, i) for i in range(4)]
    cloud.retire(sock)
    assert cloud.ledger.sessions["one"].next_step == 1
    assert cloud.ledger.sessions["two"].next_step == 0
    cloud.dispatch()
    assert [c[0][0] for c in cloud.cycle_groups] == [1, 2]
    assert not cloud.plan.queued
    for name in ("two", "three"):
        keys = cloud.cycle_groups[0]
        cloud.engine.rpc.return_value = [completion(keys, i) for i in range(4)]
        cloud.retire(sock)
        assert cloud.ledger.sessions[name].next_step == 1
    assert not cloud.inflight and not cloud.cycle_groups
    assert [c.args[0][0] for c in sock.send_multipart.call_args_list] == [b"one", b"two", b"three"]


def test_poll_trace_keeps_first_receipt_for_each_rank():
    cloud, sock = controller(cycle_lookahead=True, cycle_notify=True, trace_cycle_wake=True)
    admit(cloud, sock, "a")
    cloud.dispatch()
    keys = cloud.cycle_groups[0]
    cloud.engine.rpc.return_value = [completion(keys, i) if i < 2 else None for i in range(4)]
    cloud.retire(sock)
    assert not sock.send_multipart.called
    early = cloud.poll_trace["last_response_ns"]
    cloud.engine.rpc.return_value = [None, None, completion(keys, 2), completion(keys, 3)]
    cloud.retire(sock)
    events = [c.kwargs for c in cloud.observe.call_args_list if c.args[0] == "completed" and "poll_trace" in c.kwargs]
    trace = events[0]["poll_trace"]
    assert len(events) == 1 and trace["attempt_count"] == 2 and cloud.poll_trace is None
    assert trace["confirmed_ns"] == [early] * 2 + [trace["last_response_ns"]] * 2
    assert trace["first_probe_ns"] <= early <= trace["last_probe_ns"] <= trace["last_response_ns"]


@pytest.mark.parametrize("queued", [True, False])
def test_early_refill_requires_every_rank_and_waits_for_ack_after_sending(queued):
    cloud, sock = controller(cycle_lookahead=True, refill_on_completion=True, cycle_notify=queued,
                             eager_cycle=queued, eager_lookahead=queued, background_eager=queued,
                             queue_eager_successor=queued)
    order = []
    cloud.engine.rpc.return_value = [False] * 4
    for name in ("one", "two", "three"):
        admit(cloud, sock, name)
        cloud.dispatch()
    keys = cloud.cycle_groups[0]
    cloud.engine.rpc.return_value = [completion(keys, i) if i < 3 else None for i in range(4)]
    cloud.retire(sock)
    assert len(cloud.cycle_groups) == 2 and not cloud.engine.submit.called and not sock.send_multipart.called

    def submit(method, commands, *args):
        assert method == ("start_ordered_cycle" if queued else "launch_cycle")
        assert [u.request for u in commands[-1][0].members] == ["three"]
        assert cloud.ledger.sessions["one"].active is not None
        order.append("submitted")
        return SimpleNamespace(result=lambda: order.append("ack") or [False] * 4)

    cloud.engine.submit.side_effect = submit
    sock.send_multipart.side_effect = lambda msg: order.append(msg[0])
    cloud.engine.rpc.return_value = [None] * 3 + [completion(keys, 3)]
    cloud.retire(sock)
    assert order == ["submitted", b"one", "ack"]
    assert cloud.refill_ack is None and not cloud.plan.queued
    assert [k[0][0] for k in cloud.cycle_groups] == [1, 2]
    assert len(cloud.inflight) == 8 and cloud.ledger.sessions["one"].next_step == 1


@pytest.mark.parametrize("reason", ["upload", "cancel", "lease", "prefill"])
def test_early_refill_skips_pending_lifecycle_or_mixed_work(reason):
    with pytest.raises(ValueError, match="refill_on_completion"):
        controller(refill_on_completion=True)
    cloud, sock = controller(cycle_lookahead=True, refill_on_completion=True)
    for name in ("one", "two"):
        admit(cloud, sock, name)
        cloud.dispatch()
    admit(cloud, sock, "three", phase="prefill" if reason == "prefill" else "decode")
    if reason == "upload":
        cloud.uploads["four"] = Mock()
    elif reason == "cancel":
        cloud.cancelled.add("two")
    elif reason == "lease":
        cloud.sessions["three"].last_seen -= cloud.lease_seconds + 1
    assert not cloud._can_refill()
    keys = cloud.cycle_groups[0]
    cloud.engine.rpc.return_value = [completion(keys, i) for i in range(4)]
    cloud.retire(sock)
    assert not cloud.engine.submit.called and len(cloud.cycle_groups) == 1
    assert cloud.plan.queued == {"three"}


@pytest.mark.parametrize("mode", ["ready", "partial", "disabled", "prefill", "cancelled", "mixed"])
def test_refill_after_eager_checks_only_decode_and_never_bypasses_a_rank(mode):
    with pytest.raises(ValueError, match="refill_after_eager"):
        controller(refill_after_eager=True)
    cloud, sock = controller(cycle_lookahead=True, eager_cycle=True, eager_lookahead=True,
                             refill_on_completion=True, refill_after_eager=mode != "disabled")
    admit(cloud, sock, "old", phase="prefill")
    cloud.dispatch()
    admit(cloud, sock, "active", phase="prefill" if mode == "mixed" else "decode")
    cloud.dispatch()
    keys = cloud.cycle_groups[0]
    cloud.open(b"third", Message("open", "third", model_key="weights", entry=2, length=2))
    cloud.admit(sock)
    sock.reset_mock()
    unit = Work("third", 0, 2, 0, 1, "prefill" if mode == "prefill" else "decode", True)
    cloud.ledger.begin(unit)
    cloud.uploads["third"] = unit
    if mode == "cancelled":
        cloud.cancelled.add("active")
    order = []

    def rpc(method, args):
        order.append(method)
        if method == "poll_cycle":
            return [completion(keys, i) for i in range(4)]
        assert method == "input_ready" and args == ["third"]
        return [{"third": i + 1} if i < 3 or mode == "ready" else {} for i in range(4)]

    def submit(method, commands):
        assert method == "launch_cycle" and commands[-1][0].members == (unit,)
        assert cloud.ledger.sessions["old"].active is not None
        order.append("refill")
        return SimpleNamespace(result=lambda: [None] * 4)

    cloud.engine.rpc.side_effect = rpc
    cloud.engine.submit.side_effect = submit
    sock.send_multipart.side_effect = lambda msg: order.append(msg[0])
    cloud.retire(sock)
    assert order == (["poll_cycle"] + (["input_ready"] if mode in ("ready", "partial") else [])
                     + (["refill"] if mode == "ready" else []) + [b"old"])
    assert ("third" in cloud.uploads) == (mode != "ready")
    assert len(cloud.cycle_groups) == (2 if mode == "ready" else 1)


@pytest.mark.parametrize("pack", [True, False])
def test_mixed_plan_waits_for_the_graph_to_drain(pack):
    cloud, sock = controller(cycle_lookahead=True, pack_decode_uploads=pack)
    admit(cloud, sock, "one", 3)
    cloud.dispatch()
    admit(cloud, sock, "two", 2, phase="prefill")
    admit(cloud, sock, "three", 0)
    cloud.engine.rpc.reset_mock()
    cloud.dispatch()
    cloud.engine.rpc.assert_not_called()
    assert cloud.plan.queued == {"two", "three"}
    keys = cloud.cycle_groups[0]
    cloud.engine.rpc.return_value = [completion(keys, i) for i in range(4)]
    cloud.retire(sock)
    cloud.dispatch()
    launch = cloud.engine.rpc if pack else cloud.engine.submit
    assert launch.call_args.args[0] == "launch"
    assert not cloud.cycle_groups and cloud.frozen


def test_single_graph_mode_keeps_existing_dispatch_gate():
    cloud, sock = controller()
    admit(cloud, sock, "one", 3)
    cloud.dispatch()
    admit(cloud, sock, "two", 3)
    cloud.dispatch()
    assert len(cloud.cycle_groups) == 1 and cloud.plan.queued == {"two"}


@pytest.mark.parametrize("slots,async_cycle,mode", [(1, True, "masked"), (2, False, "masked"),
                                                   (2, True, "reserved")])
def test_lookahead_rejects_incompatible_layouts(slots, async_cycle, mode):
    with pytest.raises(ValueError, match="cycle_lookahead"):
        Layout((2,), (8,), (8,), frozen_cycle_graph=True, overlap_uploads=True,
               retire_cycle_together=True, async_cycle=async_cycle,
               inflight=slots, cycle_boundary=mode, cycle_lookahead=True)
