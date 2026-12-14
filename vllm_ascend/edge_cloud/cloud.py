# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Single owner of ingress queues, session reservations and the TP command order."""

import math
import socket
import time
from collections import deque
from dataclasses import dataclass, field

import msgspec
import zmq

from .input_region import create_input, write_group
from .output_region import create_output, planes
from .pages import PageLedger
from .protocol import Action, Message
from .scheduler import FixedAB
from .transport import check_frames, pack, split_frames, unpack


@dataclass
class Admission:
    peer: bytes
    message: Message
    ingress_bytes: int
    last_seen: float = field(default_factory=time.monotonic)


class Cloud:
    def __init__(self, engine, model_key, estimate=None, observe=None, lease_seconds=120, ingress_batch=1):
        self.engine, self.key, self.layout = engine, model_key, engine.layout
        self.ledger = PageLedger(self.layout, tuple(range(self.layout.b + 1)))
        self.plan = FixedAB(self.layout, estimate, self.reserved)
        self.observe = observe or (lambda *a, **kw: None)
        if not math.isfinite(lease_seconds) or lease_seconds <= 0:
            raise ValueError("edge lease must be finite and positive")
        self.lease_seconds = lease_seconds
        if not isinstance(ingress_batch, int) or ingress_batch < 1:
            raise ValueError("ingress batch must be a positive integer")
        self.ingress_batch = ingress_batch
        self.row_bytes = engine.config.model_config.hf_text_config.hidden_size * (
            engine.config.model_config.dtype.itemsize)
        capacities = engine.rpc("capacity")
        self.ranks = len(capacities)
        self.memory = min(capacities)
        self.sessions: dict[str, Admission] = {}
        self.waiting: dict[str, Admission] = {}
        self.uploads = {}
        self.last_upload_batch = ()
        self.upload_futures = []
        self.upload_receipt = None
        self.single_result = None
        self.refill_ack = None
        self.launch_futures = {}
        self.pending_ingress = []
        self.pending_results = []
        self.awaiting_launch = False
        self.next_prefix = None
        self.frozen = deque()
        self.cycle_groups = deque()
        self.cycle_reports = {}
        self.waiter = None
        self.shared_output = None
        self.shared_input = None
        self.input_position = 0
        self.completion_calls = 0
        self.poll_trace = None
        self.start_receipt = None
        self.partial_reports = {}
        self.inflight: dict[tuple[int, int], Action] = {}
        self.cancelled: set[str] = set()
        self.history_ready = {}

    def reserved(self, unit, stage):
        session = self.ledger.sessions[unit.request]
        return session.active == unit and stage in session.tables

    def open(self, peer, msg):
        if msg.model_key != self.key:
            raise ValueError("edge/cloud checkpoint, dtype or partition mismatch")
        if msg.request in self.sessions or msg.request in self.waiting:
            raise ValueError("session ID is already in use")
        if not 0 <= msg.entry <= self.layout.b:
            raise ValueError("unknown cut")
        if not 0 < msg.length <= min(self.layout.max_model_len,
                                     (self.layout.blocks - 1) * self.layout.block_size):
            raise ValueError("session length cannot fit configured KV capacity")
        ingress = min(msg.length, self.layout.entry_upload_limits[msg.entry]) * 2 * self.row_bytes
        if ingress > self.memory:
            raise ValueError("session activation exceeds per-rank memory budget")
        self.waiting[msg.request] = Admission(peer, msg, ingress)
        self.observe("cloud_open", request=msg.request, ns=time.monotonic_ns())

    def admit(self, sock):
        used = sum(s.ingress_bytes for s in self.sessions.values())
        for request, admission in list(self.waiting.items()):
            msg = admission.message
            path = tuple(range(msg.entry, self.layout.b + 1))
            if used + admission.ingress_bytes > self.memory:
                continue
            if self.ledger.open(request, msg.entry, msg.length, path):
                self.sessions[request] = self.waiting.pop(request)
                self.history_ready[request] = time.monotonic_ns()
                used += admission.ingress_bytes
                sock.send_multipart([admission.peer, *pack(Message("accepted", request))])
                self.observe("cloud_admitted", request=request, ns=time.monotonic_ns())

    def release(self, request):
        if self.pending_ingress:
            self.pending_ingress = [item for item in self.pending_ingress if item[0].request != request]
        self.engine.rpc("drop_input", request)
        self.ledger.release(request)
        self.sessions.pop(request, None)
        self.history_ready.pop(request, None)
        self.cancelled.discard(request)

    def expire(self, sock):
        cutoff = time.monotonic() - self.lease_seconds
        for requests in (self.waiting, self.sessions):
            for r, session in list(requests.items()):
                if session.last_seen < cutoff and r not in self.cancelled:
                    self.receive(sock, session.peer, Message("cancel", r), ())

    def receive(self, sock, peer, msg, frames, staged=None):
        r = msg.request
        if msg.kind == "open":
            self.open(peer, msg)
            return
        session = self.sessions.get(r) or self.waiting.get(r)
        if session is not None and session.peer == peer:
            session.last_seen = time.monotonic()
            if msg.kind == "heartbeat":
                return
        if r in self.waiting and self.waiting[r].peer == peer and msg.kind == "cancel":
            del self.waiting[r]
            return
        if r not in self.sessions or self.sessions[r].peer != peer:
            raise ValueError("unknown session or wrong edge")
        if msg.kind in ("close", "cancel"):
            self.cancelled.add(r)
            waiting = self.plan.discard_waiting(r)
            uploading = self.uploads.pop(r, None)
            if waiting or uploading or self.ledger.sessions[r].active is None:
                self.release(r)
            return
        unit = msg.work
        if msg.kind != "work" or unit is None or unit.request != r:
            raise ValueError("expected work for the open session")
        if unit.entry != self.ledger.sessions[r].entry or unit.count > self.layout.entry_upload_limits[unit.entry]:
            raise ValueError("work exceeds entry budget")
        check_frames(frames, unit.count, self.row_bytes, 1)
        self.plan.check_singleton(unit)
        self.ledger.begin(unit)
        self.observe("ingress", unit=unit, received_ns=time.monotonic_ns())
        if staged is None:
            self.engine.rpc("put_input", unit, frames)
            self.uploads[r] = unit
        else:
            staged.append((unit, frames))

    def submit_inputs(self, staged, *, final=False):
        if not staged:
            return
        if self.layout.recheck_before_freeze:
            self.last_upload_batch = tuple(unit for unit, _ in staged)
        if self.layout.fuse_upload_progress:
            self.pending_ingress.extend(staged)
            self.uploads.update((unit.request, unit) for unit, _ in staged)
            staged.clear()
            return
        started = time.monotonic_ns()
        # Leave A-boundary intake on its original synchronous broadcast path.
        # The most recently issued B is a host-side opportunity, not a device fence.
        use_async = self.layout.overlap_uploads
        if self.layout.overlap_b_only:
            last = next(reversed(self.inflight), None)
            use_async = last is not None and last[1] == self.layout.b and not self.plan.chain
        receipt = (self.layout.decode_upload_receipt and self.upload_receipt is None and not self.uploads
                   and not self.plan.queued and len(self.cycle_groups) < 2
                   and self.layout.single_decode_transfer(tuple(u for u, _ in staged)))
        direct = (receipt and final and self.layout.single_graph_upload and not self.inflight
                  and not self.waiting and len(self.sessions) == len(staged) == 1)
        shared_bytes = 0
        if receipt:
            # The socket owner has drained this pass. No other upload or
            # ready session can claim the predicted first row. Selection is
            # still made by the normal planner after all TP receipts arrive.
            if direct:
                future = self.engine.submit("put_single_graph_input", *staged[0])
            else:
                future = self.engine.submit("put_decode_ready", tuple(staged))
            self.upload_receipt = future, {u.request: u for u, _ in staged}
        elif use_async:
            # Keep the isolated/receipt path independent. Reusing the mapped
            # slabs pays off primarily for multi-row MP messages.
            if self.shared_input is not None and (
                any(u.phase == "prefill" for u, _ in staged)
                or (self.layout.shared_decode_input and len(staged) > 1)
            ):
                size = 2 * self.row_bytes * sum(u.count for u, _ in staged)
                if self.input_position + size <= len(self.shared_input):
                    shared_bytes = write_group(self.shared_input, self.input_position, staged, self.row_bytes)
            if shared_bytes:
                future = self.engine.submit("put_shared_inputs", self.input_position, tuple(u for u, _ in staged))
                self.input_position += shared_bytes
            else:
                # A full region never delays a new batch or overwrites bytes
                # which may still have a reader on another local TP rank.
                future = self.engine.submit("put_inputs", tuple(staged))
            self.upload_futures.append(future)
        elif self.layout.overlap_b_only:
            self.engine.rpc("put_inputs", tuple(staged), False)
        elif len(staged) == 1:
            self.engine.rpc("put_input", *staged[0])
        else:
            self.engine.rpc("put_inputs", tuple(staged))
        submitted = time.monotonic_ns()
        self.uploads.update((unit.request, unit) for unit, _ in staged)
        self.observe("ingress_batch", requests=[unit.request for unit, _ in staged],
                     start_ns=started, submitted_ns=submitted, asynchronous=use_async, upload_receipt=receipt,
                     single_graph_upload=direct, shared_input_bytes=shared_bytes)
        staged.clear()

    def receive_available(self, sock):
        stage_inputs = (self.ingress_batch > 1 or self.layout.overlap_uploads
                        or self.layout.trace_upload or self.layout.recheck_before_freeze)
        staged = [] if stage_inputs else None
        spans = [] if self.layout.trace_upload else None
        for _ in range(self.ingress_batch):
            try:
                if spans is not None:
                    begin = time.monotonic_ns()
                peer, *wire = sock.recv_multipart(flags=zmq.DONTWAIT)
            except zmq.Again:
                if spans is not None:
                    spans.append(("socket", begin, time.monotonic_ns()))
                break
            if spans is not None:
                received = time.monotonic_ns()
                spans.append(("socket", begin, received))
            try:
                msg, frames = unpack(wire)
                if spans is not None:
                    spans.append(("unpack", received, time.monotonic_ns()))
            except (ValueError, msgspec.DecodeError) as exc:
                sock.send_multipart([peer, *pack(Message("error", "invalid", detail=str(exc)))])
                continue
            # A close or cancellation must see the same completed submission as
            # it would in single-message mode. No second socket reader owns state.
            if staged and msg.kind != "work":
                self.submit_inputs(staged)
            try:
                if spans is not None:
                    handling = time.monotonic_ns()
                self.receive(sock, peer, msg, frames, staged)
                if spans is not None:
                    spans.append(("validate" if msg.kind == "work" else "control", handling, time.monotonic_ns()))
            except (ValueError, msgspec.DecodeError) as exc:
                sock.send_multipart([peer, *pack(Message("error", msg.request, detail=str(exc)))])
        late = []
        if staged and self.layout.defer_unrelated_uploads and self.plan.chain:
            current = self.plan.chain.stage
            late = [item for item in staged if item[0].entry != current]
            staged = [item for item in staged if item[0].entry == current]
        if staged:
            self.submit_inputs(staged, final=True)
        if spans is not None:
            self.observe("ingress_cpu", spans=spans)
        return late

    def submit_deferred(self, items):
        pending = []
        for item in items:
            request = item[0].request
            if request in self.cancelled:
                self.release(request)
            else:
                pending.append(item)
        self.submit_inputs(pending)

    def ready(self, ranks=None, requests=None):
        direct = False
        if self.upload_receipt is not None:
            future, offered = self.upload_receipt
            self.upload_receipt = None
            stamps = future.result()
            # Control packets can cancel and reuse a request ID in the same
            # drain. Only this exact Work instance owns a returned stamp.
            if self.uploads and all(offered.get(r) is u for r, u in self.uploads.items()):
                if len(stamps) != self.ranks or any(not self.uploads.keys() <= s.keys() for s in stamps):
                    raise RuntimeError("missing TP upload receipt")
                ranks = stamps
                direct = True
        if not self.uploads:
            self.finish_upload_commands()
            return
        method = "input_ready_traced" if self.layout.trace_upload else "input_ready"
        if requests is None:
            requests = list(self.uploads)
        if ranks is None or any(any(r not in rank for rank in ranks) for r in requests):
            ranks = self.engine.rpc(method, requests)
        self.finish_upload_commands()
        for r in requests:
            if all(r in rank for rank in ranks):
                unit = self.uploads.pop(r)
                stamps = [rank[r] for rank in ranks]
                if self.layout.trace_upload:
                    self.observe("upload_ranks", request=r, step=unit.step, entry=unit.entry, ranks=stamps)
                    stamps = [s["ready_ns"] for s in stamps]
                activation_ns = max(stamps)
                ready_ns = max(self.history_ready[r], activation_ns)
                self.plan.offer(unit, ready_ns)
                self.observe("ready", unit=unit, ready_ns=ready_ns, activation_ns=activation_ns,
                             kv_ns=self.history_ready[r],
                             enq_ns=time.monotonic_ns(), upload_receipt=direct)

    def finish_upload_commands(self):
        for future in self.upload_futures:
            future.result()
        self.upload_futures.clear()
        self.input_position = 0

    def recheck_latest_batch(self):
        # Only this controller mutates uploads. Ignore cancelled or replaced steps.
        pending = [u for u in self.last_upload_batch if self.uploads.get(u.request) is u]
        self.last_upload_batch = ()
        if not pending:
            return None
        started = time.monotonic_ns()
        self.ready(requests=[u.request for u in pending])
        ended = time.monotonic_ns()
        return dict(start_ns=started, end_ns=ended, pending=[(u.request, u.step) for u in pending],
                    offered=[(u.request, u.step) for u in pending if u.request not in self.uploads])

    def can_plan_ahead(self):
        if self.single_result is not None:
            return False
        depth = len(self.cycle_groups)
        if not (0 < depth < self.layout.graph_slots and self.plan.queued):
            return False
        if depth == 2:
            # A third capture holds independent graph inputs and output only.
            # Do not skip a prompt, resize eager workspaces, or speculate on
            # the next token of any in-flight request.
            return (all(u.phase == "decode" for keys in self.cycle_groups
                        for u in self.inflight[keys[-1]].members)
                    and all(u.phase == "decode" for q in self.plan.queues for _, _, u in q))
        if self.layout.eager_lookahead:
            # Eager actions own disjoint stage slots and share the same
            # ordered completion queue and compute stream as graph cycles.
            return True
        if self.layout.eager_cycle:
            previous = self.inflight[self.cycle_groups[0][-1]]
            if any(u.phase != "decode" for u in previous.members):
                return False
        return all(u.phase == "decode" for q in self.plan.queues for _, _, u in q)

    def dispatch(self, *, early_a2=False, refill_received_ns=None):
        # Step-by-step execution counts actions. Grouped submission owns a
        # full cycle slot, whether the plan starts at A1 or directly at B.
        ahead = 0 < len(self.cycle_groups) < self.layout.graph_slots
        if self.awaiting_launch or (not ahead and len(self.inflight) >= self.layout.inflight):
            return
        prep_ns = time.monotonic_ns()
        if self.layout.frozen_cycle_graph:
            if not self.frozen:
                if self.inflight and not ahead:
                    return
                check = self.recheck_latest_batch() if self.layout.recheck_before_freeze else None
                if ahead and not self.can_plan_ahead():
                    # Never let a decode bypass a mixed/prefill decision. The
                    # existing eager path owns scratch slots after the drain.
                    return
                plan = self.plan.freeze_cycle()
                frozen = time.monotonic_ns()
                if check is not None:
                    self.observe("freeze_recheck", cycle=plan[-1][0].cycle if plan else None, **check)
                if not plan:
                    return
                graph = all(u.phase == "decode" for u in plan[-1][0].members)
                if graph or self.layout.eager_cycle:
                    commands = [(a, tuple(self.ledger.table(u, a.stage) for u in a.members))
                                for a, _ in plan]
                    single = (self.layout.single_session_result and graph and not self.inflight
                              and not self.waiting and len(self.sessions) == 1)
                    submitted = time.monotonic_ns()
                    queued_ranks = 0
                    if refill_received_ns is not None:
                        if not ahead or not graph or single or self.refill_ack is not None:
                            raise RuntimeError("invalid lookahead refill")
                        if self.layout.queue_eager_successor:
                            self.refill_ack = self.engine.submit("start_ordered_cycle", commands, True)
                        else:
                            self.refill_ack = self.engine.submit("launch_cycle", commands)
                    elif single:
                        # Return to the socket owner immediately. A newly
                        # admitted session uses normal MP dispatch on the next
                        # turn. Never block a known independent stream of work.
                        self.single_result = self.engine.submit("single_cycle_result", commands)
                    elif self.layout.queue_eager_successor:
                        # Keep the MP command readers available even when the
                        # previous mixed batch is still submitting operators.
                        queued_ranks = sum(self.engine.rpc("start_ordered_cycle", commands, graph))
                    elif not graph and self.layout.background_eager:
                        self.engine.rpc("start_eager_cycle", commands)
                    else:
                        self.engine.rpc("launch_cycle" if graph else "launch_eager_cycle", commands)
                    returned = time.monotonic_ns()
                    if self.layout.retire_cycle_together:
                        self.cycle_groups.append(tuple((a.cycle, a.stage) for a, _ in commands))
                    for (a, tables), (_, decision) in zip(commands, plan, strict=True):
                        self.inflight[a.cycle, a.stage] = a
                        self.observe("plan", action=a, prep_ns=prep_ns, freeze_ns=frozen,
                                     pick_ns=frozen, v_ns=submitted, launch_return_ns=returned,
                                     cycle_graph=graph, eager_cycle=not graph, lookahead=ahead,
                                     graph_queue_depth=len(self.cycle_groups) if self.layout.third_decode_slot else None,
                                     single_result=single,
                                     asynchronous=(refill_received_ns is not None or single or bool(queued_ranks)
                                                   or (not graph and self.layout.background_eager)),
                                     refill_received_ns=refill_received_ns,
                                     submission_queue_ranks=queued_ranks,
                                     background_eager=not graph and self.layout.background_eager,
                                     kv_pages=sum(map(len, tables)), **decision)
                    return
                self.frozen.extend((a, d, prep_ns, frozen) for a, d in plan)
            action, decision, prep_ns, frozen = self.frozen.popleft()
        else:
            action = self.plan.next_action()
            if action is None:
                return
            frozen = time.monotonic_ns()
            decision = self.plan.last_decision
        prefix = self.next_prefix
        if prefix is not None and prefix[:2] != (action.cycle, action.stage):
            raise RuntimeError("prepared continuation does not match the next cloud action")
        inherited = action.inherited if prefix is not None else 0
        tables = tuple(self.ledger.table(u, action.stage) for u in action.members[inherited:])
        ahead = ()
        if (self.layout.decode_workspace in ("ahead", "direct") and action.stage < self.layout.b
                and all(u.phase == "decode" and u.count == 1 for u in action.members)):
            ahead = tuple(self.ledger.table(u, action.stage + 1) for u in action.members)
        submitted = time.monotonic_ns()
        # With packed uploads, preserve the normal post-launch socket drain: an
        # earlier freeze can strand newly arriving deep members for a whole chain.
        async_launch = self.layout.overlap_uploads and not self.layout.pack_decode_uploads
        if self.layout.compact_continuations:
            if prefix is None:
                self.start_receipt = self.engine.submit("start_launch", action, tables, ahead)
            else:
                self.start_receipt = self.engine.submit(
                    "start_continuation", action.cycle, action.stage, inherited,
                    action.members[inherited:], tables, ahead)
            self.next_prefix = (action.cycle, action.stage + 1, sum(map(len, ahead))) if ahead else None
            self.awaiting_launch = True
            async_launch = True
        elif self.layout.concurrent_ingress:
            self.engine.rpc("start_launch", action, tables, ahead)
            self.awaiting_launch = True
        elif self.pending_results and self.layout.fuse_upload_progress:
            # Rank-local command execution stays single-threaded. Only the
            # socket owner overlaps sending the previous B with this launch.
            args = (action, tables, ahead) if ahead else (action, tables)
            self.start_receipt = self.engine.submit("launch", *args)
            async_launch = True
        elif async_launch:
            args = (action, tables, ahead) if ahead else (action, tables)
            self.launch_futures[action.cycle, action.stage] = self.engine.submit("launch", *args)
        elif ahead:
            self.engine.rpc("launch", action, tables, ahead)
        else:
            self.engine.rpc("launch", action, tables)
        returned = time.monotonic_ns() if self.layout.trace_prepare else None
        self.inflight[action.cycle, action.stage] = action
        self.observe("plan", action=action, prep_ns=prep_ns, freeze_ns=frozen,
                     v_ns=submitted, pick_ns=frozen, launch_return_ns=returned,
                     asynchronous=async_launch, concurrent_ingress=self.layout.concurrent_ingress,
                     kv_pages=sum(map(len, tables)) + (prefix[2] if prefix is not None else 0),
                     **({"early_a2": True} if early_a2 else {}), **decision)

    def _can_refill(self):
        # The oldest graph is already retired on every rank. Give the
        # existing independent decode queue its normal FCFS decision before
        # the owner formats per-stage reports and sends the previous B.
        if (not self.layout.refill_on_completion or len(self.cycle_groups) != 2
                or self.waiting or self.cancelled or not (self.plan.queued or self.uploads)):
            return False
        finished, active = self.cycle_groups
        if any(u.phase != "decode" for u in self.inflight[active[-1]].members):
            return False
        eager = any(u.phase != "decode" for u in self.inflight[finished[-1]].members)
        if (eager and not self.layout.refill_after_eager) or (self.uploads and not eager):
            return False
        if any(u.phase != "decode" for q in self.plan.queues for _, _, u in q):
            return False
        if self.uploads:
            if any(u.phase != "decode" for u in self.uploads.values()):
                return False
            # A large, already downloaded mixed result can delay sending a
            # second graph. Move one existing readiness pass before egress.
            # Never wait in a loop or issue while any input remains unknown.
            self.ready()
        cutoff = time.monotonic() - self.lease_seconds
        return bool(self.plan.queued) and not self.uploads and all(
            session.last_seen >= cutoff for session in self.sessions.values())

    def retire(self, sock):
        if not self.inflight:
            return
        if self.cycle_groups:
            keys = self.cycle_groups[0]
            if self.layout.trace_cycle_wake:
                now = time.monotonic_ns()
                if self.poll_trace is None:
                    self.poll_trace = dict(first_probe_ns=now, attempt_count=0, rpc_total_ns=0,
                                           confirmed_ns=[None] * self.ranks)
                self.poll_trace["last_probe_ns"] = now
                self.poll_trace["attempt_count"] += 1
            if self.single_result is not None:
                ranks = self.single_result.result()
                self.single_result = None
                if self.poll_trace is not None:
                    self._record_probe(ranks)
                if len(ranks) != self.ranks or any(len(items) != len(keys) for items in ranks):
                    raise RuntimeError("missing single-session TP result")
            elif self.layout.async_cycle:
                # A rank can complete and drop its local references before
                # its peers. Keep the B bytes private until the whole TP group
                # has reported. A poll never waits for a device event.
                self.completion_calls += 1
                updates = self.engine.rpc("poll_cycle", keys)
                if self.poll_trace is not None:
                    self._record_probe(updates)
                for rank, report in enumerate(updates):
                    if report is None:
                        continue
                    if rank in self.cycle_reports or len(report) != len(keys):
                        raise RuntimeError("inconsistent graph completion")
                    self.cycle_reports[rank] = report
                if len(self.cycle_reports) < len(updates):
                    return
                ranks = [self.cycle_reports[i] for i in range(len(updates))]
                self.cycle_reports.clear()
            else:
                ranks = self.engine.rpc("retire_cycle", keys)
            received = time.monotonic_ns() if self.layout.refill_on_completion else None
            refill = self._can_refill()
            if refill:
                self.cycle_groups.popleft()
                # The old actions still own their session reservations. Their
                # steps cannot appear in this new plan or release live KV.
                self.dispatch(refill_received_ns=received)
            for key, reports in zip(keys, zip(*ranks, strict=True), strict=True):
                self.complete(sock, key, reports)
            if not refill:
                self.cycle_groups.popleft()
            elif self.refill_ack is not None:
                # Wait only for submission, after the old output has left.
                ack = self.refill_ack.result()
                self.refill_ack = None
                if len(ack) != self.ranks:
                    raise RuntimeError("missing refill submission acknowledgement")
            return
        keys = list(self.inflight)
        ranks = self.engine.rpc("poll", keys)
        for key in keys:
            future = self.launch_futures.pop(key, None)
            if future is not None:
                future.result()
        for key in keys:
            if not all(key in rank for rank in ranks):
                continue
            self.complete(sock, key, self.engine.rpc("retire", key))

    def ingress_progress(self, sock):
        if not self.inflight and not self.uploads:
            return None
        if self.start_receipt is not None:
            # Ordered executor submission has already allowed the socket owner
            # to drain B replies. Surface launch errors before consuming progress.
            self.start_receipt.result()
            self.start_receipt = None
        items = tuple(self.pending_ingress)
        self.pending_ingress.clear()
        started = time.monotonic_ns()
        ranks = self.engine.rpc("ingress_progress", items, list(self.uploads), list(self.inflight))
        if items:
            self.observe("progress_rpc", requests=[u.request for u, _ in items],
                         start_ns=started, submitted_ns=time.monotonic_ns())
        if self.layout.concurrent_ingress:
            outstanding = not all(report[2] for report in ranks)
            if self.awaiting_launch and not outstanding and self.layout.trace_prepare:
                self.observe("host_launch_completed", ns=time.monotonic_ns(), action=next(reversed(self.inflight)))
            self.awaiting_launch = outstanding
        for i, report in enumerate(ranks):
            finished = report[0]
            for key, report in finished:
                key = tuple(key)
                parts = self.partial_reports.setdefault(key, {})
                parts[i] = report
        # A rank may finish early. Publish bytes and release the session only
        # after every member of the TP group reported the same action.
        for key in list(self.inflight):
            parts = self.partial_reports.get(key, {})
            if len(parts) == len(ranks):
                del self.partial_reports[key]
                self.complete(sock, key, [parts[i] for i in range(len(ranks))])
        if self.layout.early_a2:
            launched = self.try_early_a2()
            if launched or not self.layout.dispatch_before_egress:
                self.send_pending_results(sock)
        return [report[1] for report in ranks]

    def try_early_a2(self):
        # Only a pure decode A1 publishes the continuation descriptor. A2 can
        # now occupy the released slot while the owner sends B and receives
        # deeper entries. The regular progress path handles partial snapshots.
        if (self.next_prefix is None or self.next_prefix[:2] != (self.plan.cycle, 1)
                or self.awaiting_launch or len(self.inflight) >= self.layout.inflight):
            return False
        queue = self.plan.queues[1]
        if (not queue or any(unit.phase != "decode" for _, _, unit in queue)
                or any(unit.entry == 1 for unit in self.uploads.values())):
            return False
        self.dispatch(early_a2=True)
        return True

    def _record_probe(self, ranks):
        trace = self.poll_trace
        now = time.monotonic_ns()
        trace["last_response_ns"] = now
        trace["rpc_total_ns"] += now - trace["last_probe_ns"]
        for i, result in enumerate(ranks):
            if result is not None:
                trace["confirmed_ns"][i] = now

    def complete(self, sock, key, reports):
        action = self.inflight.pop(key)
        frames = reports[0]["frames"]
        if "shared_output_bytes" in reports[0]:
            if action.stage != self.layout.b or frames is not None or not self.layout.shared_eager_output:
                raise RuntimeError("unexpected shared output")
            frames = planes(self.shared_output, reports[0]["shared_output_bytes"], action.rows * self.row_bytes)
        for report in reports:
            del report["frames"]
        start = min(r["s_ns"] for r in reports)
        end = max(r["e_ns"] for r in reports)
        available = max(r["f_ns"] for r in reports)
        progress = {}
        if self.layout.async_cycle and self.cycle_groups and action.stage == self.layout.b:
            progress = dict(completion_calls=self.completion_calls, controller_cpu_ns=time.process_time_ns())
            if self.poll_trace is not None:
                progress["poll_trace"], self.poll_trace = self.poll_trace, None
            if self.waiter is not None:
                progress.update(self.waiter.counters())
        self.observe("completed", action=action, ranks=reports, s_ns=start, e_ns=end,
                     f_ns=available, npu_ms=(end - start) / 1e6, omega_ns=time.monotonic_ns(),
                     layout_bytes=2 * action.rows * self.row_bytes, **progress)
        if action.stage != self.layout.b:
            return
        counts = [u.count for u in action.members]
        for unit, pair in zip(action.members, split_frames(frames, counts, self.row_bytes),
                              strict=True):
            r = unit.request
            self.ledger.finish(unit)
            self.history_ready[r] = end
            if r in self.cancelled:
                self.release(r)
            elif self.layout.dispatch_before_egress or self.layout.early_a2:
                # The immutable frame views own their host bytes after the rank
                # scratch slot is released. Capture the admission to handle a
                # close and reopen of the same request ID during this pass.
                self.pending_results.append((self.sessions[r], unit, pair))
            else:
                self.send_result(sock, self.sessions[r], unit, pair)

    def send_result(self, sock, session, unit, frames):
        # send_multipart defaults to copy=True. The next B retirement may
        # overwrite a shared eager result as soon as all sends have returned.
        sock.send_multipart([session.peer, *pack(Message("result", unit.request, work=unit), frames)])
        self.observe("egress", unit=unit, sent_ns=time.monotonic_ns())

    def dispatch_and_send(self, sock):
        self.dispatch()
        self.send_pending_results(sock)

    def send_pending_results(self, sock):
        # Drain on every pass, even if capacity or the launch gate kept dispatch
        # from issuing an action. Only the owner thread touches the ROUTER.
        for session, unit, frames in self.pending_results:
            if self.sessions.get(unit.request) is session:
                self.send_result(sock, session, unit, frames)
        self.pending_results.clear()

    def serve(self, endpoint):
        ctx = zmq.Context()
        sock = ctx.socket(zmq.ROUTER)
        sock.bind(endpoint)
        wake = None
        try:
            if self.layout.shared_eager_output:
                self.shared_output = create_output(self.engine.rpc, 2 * self.layout.tokens[-1] * self.row_bytes)
            if self.layout.shared_eager_input:
                self.shared_input = create_input(self.engine.rpc, self.ranks, 2 * self.layout.tokens[-1] * self.row_bytes)
            if self.layout.cycle_notify:
                from .cycle_progress import CycleWaiter

                self.waiter = CycleWaiter(sock, probe_ms=min(25, max(1, int(1000 * self.lease_seconds))),
                                          observe=self.observe if self.layout.trace_cycle_wake else None)
                peers = self.engine.rpc("set_cycle_wakeup", self.waiter.wake.getsockname())
                self.waiter.peer = tuple(peers[0])
            if self.layout.concurrent_ingress:
                # A datagram only wakes the owner; actual progress is always
                # verified through ordered TP RPC. Data packets also wake poll.
                wake = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                wake.bind(("127.0.0.1", 0))
                wake.setblocking(False)
                waiter = zmq.Poller()
                waiter.register(sock, zmq.POLLIN)
                waiter.register(wake.fileno(), zmq.POLLIN)
                peers = self.engine.rpc("set_launch_wakeup", wake.getsockname())
                epoch = 0
            while True:
                busy = bool(self.inflight or self.frozen or self.uploads or self.plan.queued or self.plan.chain)
                trace = self.layout.trace_prepare
                if trace:
                    loop_ns = time.monotonic_ns()
                late = None
                check_completion = True
                if self.waiter is not None and self.cycle_groups:
                    # A pending H2D or a partially collected TP cycle must
                    # continue to make progress even without socket input.
                    readable, check_completion = self.waiter.poll(
                        self.cycle_groups, busy=bool(self.uploads) or self.can_plan_ahead(),
                        partial=bool(self.cycle_reports),
                        pressure=self.layout.probe_on_pressure and bool(self.plan.queued))
                elif wake is not None and self.awaiting_launch:
                    epoch += 1
                    stamp = epoch.to_bytes(8, "little")
                    parked = self.engine.submit("park_host_launch", stamp)
                    events = dict(waiter.poll(10))
                    for peer in peers:
                        try:
                            wake.sendto(stamp, peer)
                        except BlockingIOError:
                            pass  # Each rank also leaves its park on timeout.
                    parked.result()
                    if wake.fileno() in events:
                        while True:
                            try:
                                wake.recv(64)
                            except BlockingIOError:
                                break
                    readable = events.get(sock, 0) & zmq.POLLIN
                else:
                    readable = sock.poll(0 if busy else min(1000, max(1, int(1000 * self.lease_seconds))))
                poll_end = time.monotonic_ns() if self.layout.trace_upload else None
                if readable:
                    late = self.receive_available(sock)
                if trace:
                    received_ns = time.monotonic_ns()
                ready_snapshot = None
                if self.layout.fuse_upload_progress:
                    ready_snapshot = self.ingress_progress(sock)
                elif check_completion:
                    self.retire(sock)
                if trace:
                    retired_ns = time.monotonic_ns()
                self.expire(sock)
                self.admit(sock)
                if trace:
                    admitted_ns = time.monotonic_ns()
                self.ready(ready_snapshot)
                if (self.layout.fuse_upload_progress and self.plan.chain
                        and len(self.inflight) < self.layout.inflight and sock.poll(0)):
                    # Pick up bytes that arrived during progress without waiting
                    # for future packets or prioritizing an entry by cut depth.
                    self.receive_available(sock)
                    self.ready(self.ingress_progress(sock))
                if trace and busy:
                    self.observe("control_pass", start_ns=loop_ns, poll_end_ns=poll_end, received_ns=received_ns,
                                 retired_ns=retired_ns, admitted_ns=admitted_ns, ready_ns=time.monotonic_ns())
                if self.layout.dispatch_before_egress:
                    self.dispatch_and_send(sock)
                else:
                    self.dispatch()
                if late:
                    self.submit_deferred(late)
                if self.layout.async_event_writer and not self.sessions and not self.waiting:
                    flush = getattr(self.observe, "flush", None)
                    if flush is not None:
                        flush()
        finally:
            self.shared_output = None
            if self.shared_input is not None:
                self.shared_input.close()
                self.shared_input = None
            if self.waiter is not None:
                self.waiter.close()
            if wake is not None:
                wake.close()
            sock.close(linger=0)
            ctx.term()
