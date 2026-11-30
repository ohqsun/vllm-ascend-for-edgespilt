# SPDX-License-Identifier: Apache-2.0
import socket
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import zmq

from vllm_ascend.edge_cloud.cloud import Cloud
from vllm_ascend.edge_cloud.protocol import Action, Layout, Message, Work
from vllm_ascend.edge_cloud.transport import pack, unpack
from vllm_ascend.edge_cloud.worker import SegmentWorker


class Socket:
    def __init__(self):
        self.messages = deque()
        self.sent = []

    def recv_multipart(self, flags):
        assert flags == zmq.DONTWAIT
        if not self.messages:
            raise zmq.Again()
        return self.messages.popleft()

    def send_multipart(self, frames):
        self.sent.append(frames)


def setup_cloud(limit, layout=None):
    layout = layout or Layout((1, 3), (4, 8), (3, 6))
    model = SimpleNamespace(hf_text_config=SimpleNamespace(hidden_size=1), dtype=torch.float16)
    rpc = Mock(return_value=[10000])
    service = Cloud(SimpleNamespace(layout=layout, config=SimpleNamespace(model_config=model), rpc=rpc),
                    "weights", ingress_batch=limit)
    sock = Socket()
    for name in ("a", "b", "c"):
        service.open(b"p", Message("open", name, model_key="weights", length=4))
    service.admit(sock)
    rpc.reset_mock()
    return service, rpc, sock


def upload(name):
    unit = Work(name, 0, 0, 0, 1, "prefill", True)
    return [b"p", *pack(Message("work", name, work=unit), (bytes(2), bytes(2)))]


def test_dispatch_before_egress_keeps_rows_owned_and_checks_session_identity():
    cloud, _, sock = setup_cloud(2, Layout((1, 3), (4, 8), (3, 6), dispatch_before_egress=True))
    units = tuple(Work(r, 0, 0, 0, n, "prefill", True) for r, n in (("a", 2), ("b", 1)))
    for unit in units:
        cloud.ledger.begin(unit)
    cloud.inflight[9, 1] = Action(9, 1, units, 2)
    sock.sent.clear()
    cloud.complete(sock, (9, 1), [dict(s_ns=11, e_ns=22, f_ns=23, frames=(b"123456", b"abcdef"))])
    assert not sock.sent and cloud.history_ready["b"] == 22
    cloud.receive(sock, b"p", Message("cancel", "a"), ())
    cloud.open(b"new", Message("open", "a", model_key="weights", length=4))
    cloud.admit(sock)
    sock.sent.clear()
    cloud.dispatch = Mock(side_effect=lambda: sock.sent.append("dispatch"))
    cloud.dispatch_and_send(sock)
    assert len(sock.sent) == 2 and sock.sent[0] == "dispatch" and sock.sent[1][0] == b"p"
    message, frames = unpack(sock.sent[1][1:])
    assert message.work == units[1] and list(map(bytes, frames)) == [b"56", b"ef"]
    assert not cloud.pending_results


def test_admission_and_upload_use_the_per_request_limit():
    layout = Layout((1, 3), (8, 16), (3, 6), upload_tokens=(2, 4))
    cloud, rpc, sock = setup_cloud(2, layout)
    assert cloud.sessions["a"].ingress_bytes == 2 * 2 * cloud.row_bytes
    unit = Work("a", 0, 0, 0, 3, "prefill", False)
    with pytest.raises(ValueError, match="work exceeds entry budget"):
        cloud.receive(sock, b"p", Message("work", "a", work=unit), (bytes(6), bytes(6)))
    rpc.assert_not_called()
    unit = Work("a", 0, 0, 0, 2, "prefill", False)
    frames = (bytes(4), bytes(4))
    cloud.receive(sock, b"p", Message("work", "a", work=unit), frames)
    rpc.assert_called_once_with("put_input", unit, frames)


def test_bounded_drain_records_real_per_request_readiness():
    cloud, rpc, sock = setup_cloud(2)
    sock.messages.extend(map(upload, ("a", "b", "c")))
    cloud.receive_available(sock)
    method, payload = rpc.call_args.args
    assert method == "put_inputs" and [u.request for u, _ in payload] == ["a", "b"]
    assert list(cloud.uploads) == ["a", "b"] and len(sock.messages) == 1
    rpc.return_value = [{"a": 10, "b": 9}, {"b": 12}]
    cloud.ready()
    assert cloud.plan.queued == {"b"} and list(cloud.uploads) == ["a"]
    rpc.reset_mock()
    cloud.receive_available(sock)
    assert rpc.call_args.args[0] == "put_input" and list(cloud.uploads) == ["a", "c"]


def test_cancel_inside_drain_retires_staged_input_before_reuse():
    cloud, rpc, sock = setup_cloud(8)
    sock.messages.extend((upload("a"), [b"p", *pack(Message("cancel", "a"))], upload("b")))
    cloud.receive_available(sock)
    assert [call.args[0] for call in rpc.call_args_list] == ["put_input", "drop_input", "put_input"]
    assert "a" not in cloud.ledger.sessions and list(cloud.uploads) == ["b"]


def test_unrelated_upload_can_follow_dispatch_and_cancel_before_submission():
    cfg = Layout((1, 3), (4, 8), (3, 6), defer_unrelated_uploads=True)
    cloud, rpc, sock = setup_cloud(8, cfg)
    cloud.plan.chain = SimpleNamespace(stage=1)
    sock.messages.append(upload("a"))
    late = cloud.receive_available(sock)
    assert [unit.request for unit, _ in late] == ["a"]
    rpc.assert_not_called()
    cloud.cancelled.add("a")
    cloud.submit_deferred(late)
    assert "a" not in cloud.ledger.sessions and not cloud.uploads
    rpc.assert_called_once_with("drop_input", "a")


def test_overlapped_submission_preserves_order_and_waits_for_each_rank():
    layout = Layout((1, 3), (4, 8), (3, 6), overlap_uploads=True)
    cloud, rpc, sock = setup_cloud(2, layout)
    future = Mock()
    cloud.engine.submit = Mock(return_value=future)
    sock.messages.extend(map(upload, ("a", "b")))
    cloud.receive_available(sock)
    method, payload = cloud.engine.submit.call_args.args
    assert method == "put_inputs" and [u.request for u, _ in payload] == ["a", "b"]
    assert not cloud.plan.queued
    rpc.return_value = [{"a": 10, "b": 20}, {"a": 12}]
    cloud.ready()
    assert list(cloud.uploads) == ["b"] and cloud.plan.queued == {"a"}
    future.result.assert_called_once_with()


def test_cancel_after_async_upload_preserves_tp_command_order():
    layout = Layout((1, 3), (4, 8), (3, 6), overlap_uploads=True)
    cloud, rpc, sock = setup_cloud(2, layout)
    order = []
    cloud.engine.submit = Mock(side_effect=lambda *args: order.append(args[0]) or Mock())
    rpc.side_effect = lambda *args: order.append(args[0]) or []
    sock.messages.extend((upload("a"), [b"p", *pack(Message("cancel", "a"))]))
    cloud.receive_available(sock)
    cloud.ready()
    assert order == ["put_inputs", "drop_input"]
    assert not cloud.uploads and not cloud.upload_futures and "a" not in cloud.sessions


def test_shared_decode_storage_fits_each_members_reserved_ingress():
    layout = Layout((1, 3), (4, 8), (3, 6), upload_tokens=(1, 6))
    worker = SimpleNamespace(layout=layout)
    def can(*units):
        return SegmentWorker._can_pack_uploads(worker, [(u, ()) for u in units])
    def decode(r, entry, start):
        return Work(r, 1, entry, start, 1, "decode", True)
    assert can(decode("a", 1, 8), decode("b", 1, 9))
    assert not can(decode("a", 0, 8), decode("b", 1, 9))
    assert not can(decode("a", 1, 0), decode("b", 1, 9))
    assert not can(decode("a", 1, 8), Work("p", 0, 1, 0, 1, "prefill", True))


def test_b_only_upload_uses_the_latest_action_without_skipping_any_input():
    cfg = Layout((1, 3), (4, 8), (3, 6), overlap_uploads=True,
                 pack_decode_uploads=True, overlap_b_only=True)
    cloud, rpc, sock = setup_cloud(2, cfg)
    cloud.engine.submit = Mock(return_value=Mock())
    cloud.inflight[2, 1] = object()
    sock.messages.append(upload("a"))
    cloud.receive_available(sock)
    cloud.engine.submit.assert_called_once()
    cloud.inflight[3, 0] = object()
    sock.messages.append(upload("b"))
    cloud.receive_available(sock)
    method, items, allow_local = rpc.call_args.args
    assert method == "put_inputs" and not allow_local and items[0][0].request == "b"
    assert list(cloud.uploads) == ["a", "b"]


def test_joint_progress_retains_early_rank_results_until_all_arrive():
    cfg = Layout((1, 3), (4, 8), (3, 6), overlap_uploads=True,
                 pack_decode_uploads=True, fuse_upload_progress=True)
    cloud, rpc, sock = setup_cloud(3, cfg)
    key = (4, 1)
    cloud.inflight[key] = object()
    cloud.complete = Mock(side_effect=lambda sock, k, reports: cloud.inflight.pop(k))
    rpc.return_value = [([(key, "rank0")], {}), ([], {})]
    cloud.ingress_progress(sock)
    cloud.complete.assert_not_called()
    rpc.return_value = [([], {}), ([(key, "rank1")], {})]
    cloud.ingress_progress(sock)
    cloud.complete.assert_called_once_with(sock, key, ["rank0", "rank1"])
    assert not cloud.partial_reports


def test_concurrent_ingress_cannot_launch_again_before_all_ranks_finish_issuing():
    cfg = Layout((1, 3), (4, 8), (3, 6), overlap_uploads=True, pack_decode_uploads=True,
                 fuse_upload_progress=True, concurrent_ingress=True)
    cloud, rpc, sock = setup_cloud(2, cfg)
    cloud.inflight[1, 0] = object()
    cloud.awaiting_launch = True
    rpc.return_value = [([], {}, True), ([], {}, False)]
    cloud.ingress_progress(sock)
    cloud.plan.next_action = Mock(return_value=None)
    cloud.dispatch()
    cloud.plan.next_action.assert_not_called()
    rpc.return_value = [([], {}, True), ([], {}, True)]
    cloud.ingress_progress(sock)
    cloud.dispatch()
    cloud.plan.next_action.assert_called_once()


def test_host_launch_wakes_controller_only_after_future_completion():
    task = Future()
    rank = SimpleNamespace(forward_task=None, forward_pool=Mock(), launch=Mock(),
                           layout=SimpleNamespace(compact_continuations=False))
    rank.forward_pool.submit.return_value = task
    rank._wake_controller = lambda done: SegmentWorker._wake_controller(rank, done)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.settimeout(1)
        peer = SegmentWorker.set_launch_wakeup(rank, listener.getsockname())
        try:
            SegmentWorker.start_launch(rank, object(), ())
            listener.sendto(b"old", peer)
            listener.sendto(b"current", peer)
            SegmentWorker.park_host_launch(rank, b"current")
            with pytest.raises(BlockingIOError):
                rank.launch_wakeup.recv(8)
            task.set_result(None)
            assert listener.recv(8) == b"1" and rank.forward_task.done()
        finally:
            rank.launch_wakeup.close()


def test_worker_surfaces_background_forward_failure_before_retiring_or_reusing_state():
    task = Mock()
    task.done.return_value = True
    task.result.side_effect = RuntimeError("forward failed")
    worker = SimpleNamespace(layout=SimpleNamespace(concurrent_ingress=True), forward_task=task,
                             put_inputs=Mock(), retire=Mock())
    with pytest.raises(RuntimeError, match="forward failed"):
        SegmentWorker.ingress_progress(worker, ["incoming"], [], [(1, 0)])
    worker.put_inputs.assert_called_once_with(["incoming"])
    worker.retire.assert_not_called()


def test_compact_continuation_uses_prepared_prefix_with_late_prefill_addition():
    prefix = Work("a", 1, 0, 1, 1, "decode", True)
    incoming = Work("b", 0, 1, 0, 2, "prefill", True)
    worker = SimpleNamespace(next_descriptor=(6, 1, (prefix,), ((9,),)), start_launch=Mock())
    SegmentWorker.start_continuation(worker, 6, 1, 1, (incoming,), ((11, 12),))
    worker.start_launch.assert_called_once_with(Action(6, 1, (prefix, incoming), 1), ((9,), (11, 12)), ())
    for cycle, stage, count in ((5, 1, 1), (6, 2, 1), (6, 1, 2)):
        with pytest.raises(RuntimeError, match="invalid prepared continuation"):
            SegmentWorker.start_continuation(worker, cycle, stage, count, (), ())


def test_compact_issue_uses_only_appended_rows_and_surfaces_launch_failure():
    layout = Layout((1, 3), (4, 8), (3, 6), overlap_uploads=True, pack_decode_uploads=True,
                    fuse_upload_progress=True, concurrent_ingress=True, decode_workspace="ahead",
                    compact_continuations=True)
    cloud, rpc, sock = setup_cloud(2, layout)
    old = Work("a", 1, 0, 1, 1, "decode", True)
    new = Work("b", 0, 1, 0, 1, "prefill", True)
    cloud.plan.next_action = Mock(side_effect=(Action(3, 0, (old,), 0), Action(3, 1, (old, new), 1)))
    cloud.ledger.table = Mock(side_effect=((1,), (3,), (7,)))
    cloud.engine.submit = Mock(return_value=Mock())
    cloud.observe = Mock()
    cloud.dispatch()
    cloud.engine.submit.assert_called_with("start_launch", Action(3, 0, (old,), 0), ((1,),), ((3,),))
    rpc.return_value = [([], {}, True)]
    cloud.ingress_progress(sock)
    cloud.dispatch()
    cloud.engine.submit.assert_called_with("start_continuation", 3, 1, 1, (new,), ((7,),), ())
    assert cloud.observe.call_args.kwargs["asynchronous"] is True
    assert cloud.ledger.table.call_count == 3 and cloud.next_prefix is None
    cloud.start_receipt.result.side_effect = RuntimeError("rank launch failed")
    with pytest.raises(RuntimeError, match="rank launch failed"):
        cloud.ingress_progress(sock)


@pytest.mark.parametrize("blocked_by", [None, "launch", "slots", "upload", "mixed", "empty"])
def test_early_a2_uses_the_released_slot_without_delaying_the_previous_reply(blocked_by):
    layout = Layout((2, 4, 8), (4, 8, 16), (3, 6, 8), overlap_uploads=True, pack_decode_uploads=True,
                    fuse_upload_progress=True, concurrent_ingress=True, decode_workspace="ahead",
                    compact_continuations=True, early_a2=True)
    cloud, rpc, sock = setup_cloud(2, layout)
    cloud.open(b"p", Message("open", "d", entry=1, model_key="weights", length=4))
    cloud.admit(sock)
    old = Work("a", 0, 0, 0, 1, "decode", True)
    new = Work("d", 0, 1, 0, 1, "prefill" if blocked_by == "mixed" else "decode", True)
    reply = Work("b", 0, 0, 0, 1, "decode", True)
    for u in (old, new, reply):
        cloud.ledger.begin(u)
    cloud.plan.offer(old, 5)
    if blocked_by != "empty":
        cloud.plan.offer(new, 6)
    cloud.engine.submit = Mock(return_value=Mock())
    cloud.dispatch()
    cloud.engine.submit.reset_mock()
    cloud.inflight[-1, 2] = Action(-1, 2, (reply,), 0)
    if blocked_by == "slots":
        cloud.inflight[-1, 1] = Action(-1, 1, (), 0)
    pending_entry = 1 if blocked_by == "upload" else 2
    cloud.uploads["pending"] = Work("pending", 0, pending_entry, 0, 1, "decode", True)
    report = dict(s_ns=1, e_ns=9, f_ns=9, frames=(b"ab", b"cd"))
    rpc.return_value = [([((-1, 2), report)], {}, blocked_by != "launch")]
    order = []
    cloud.engine.submit.side_effect = lambda *args: order.append("submit") or Mock()
    previous_send = cloud.send_result

    def send(*args):
        order.append("send")
        previous_send(*args)

    cloud.send_result = send
    cloud.ingress_progress(sock)
    assert order == (["submit", "send"] if blocked_by is None else ["send"])
    assert not cloud.pending_results and unpack(sock.sent[-1][1:])[0].work == reply
    if blocked_by is None:
        assert cloud.inflight[0, 1] == Action(0, 1, (old, new), 1)
        assert list(cloud.uploads) == ["pending"]


def test_pending_reply_overlaps_ordered_single_thread_rank_launch():
    layout = Layout((1, 3), (4, 8), (3, 6), overlap_uploads=True, pack_decode_uploads=True,
                    fuse_upload_progress=True, dispatch_before_egress=True)
    cloud, rpc, sock = setup_cloud(2, layout)
    work = Work("b", 0, 0, 0, 1, "prefill", True)
    cloud.ledger.begin(work)
    cloud.plan.offer(work, 11)
    reply = Work("a", 0, 1, 0, 1, "prefill", True)
    cloud.pending_results.append((cloud.sessions["a"], reply, (b"ab", b"cd")))
    issued = Mock()
    cloud.engine.submit = Mock(return_value=issued)
    cloud.dispatch_and_send(sock)
    assert cloud.engine.submit.call_args.args[0] == "launch"
    assert unpack(sock.sent[-1][1:])[0].work == reply
    issued.result.assert_not_called()
    rpc.return_value = [([], {})]
    cloud.ingress_progress(sock)
    issued.result.assert_called_once_with()


def test_joint_ready_rechecks_a_missing_rank_at_the_freeze_boundary():
    cfg = Layout((1, 3), (4, 8), (3, 6), overlap_uploads=True,
                 pack_decode_uploads=True, fuse_upload_progress=True)
    cloud, rpc, sock = setup_cloud(2, cfg)
    sock.messages.append(upload("a"))
    cloud.receive_available(sock)
    rpc.return_value = [{"a": 30}, {"a": 35}]
    cloud.ready([{"a": 30}, {}])
    rpc.assert_called_once_with("input_ready", ["a"])
    assert cloud.plan.queued == {"a"}


def test_joint_cancel_before_issue_cannot_upload_stale_session():
    cfg = Layout((1, 3), (4, 8), (3, 6), overlap_uploads=True,
                 pack_decode_uploads=True, fuse_upload_progress=True)
    cloud, rpc, sock = setup_cloud(3, cfg)
    sock.messages.extend((upload("a"), [b"p", *pack(Message("cancel", "a"))]))
    cloud.receive_available(sock)
    assert not cloud.pending_ingress and not cloud.uploads
    assert cloud.ingress_progress(sock) is None
    rpc.assert_called_once_with("drop_input", "a")


def test_rank_rejects_duplicate_batch_before_uploading_any_member():
    worker = SimpleNamespace(inputs={}, put_input=Mock())
    unit = Work("r", 0, 0, 0, 1, "prefill", True)
    with pytest.raises(ValueError, match="duplicate"):
        SegmentWorker.put_inputs(worker, [(unit, ()), (unit, ())])
    worker.put_input.assert_not_called()
