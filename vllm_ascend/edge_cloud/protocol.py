# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Configuration and wire types shared by the edge, cloud and trace client."""

from pathlib import Path
from typing import Literal

import msgspec


class Layout(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    # Public cuts count completed model layers; internal stage indices start at 0.
    cuts: tuple[int, ...]
    tokens: tuple[int, ...]
    sequences: tuple[int, ...]
    reserve_tokens: int = 1
    blocks: int = 256  # Physical KV pages per layer, including scratch page zero.
    block_size: int = 128
    max_model_len: int = 2048
    inflight: int = 2
    gamma_a_ms: float | None = None
    gamma_b_ms: float | None = None
    graph_shapes: tuple[tuple[int, ...], ...] = ()  # Ordered post-step sequence lengths
    upload_tokens: tuple[int, ...] | None = None  # Per-request input rows at each entry.
    decode_tokens: tuple[int, ...] | None = None  # Pure decode row limits inside the physical token budgets.

    trace_prepare: bool = False
    defer_unrelated_uploads: bool = False
    trace_upload: bool = False
    trace_upload_device_events: bool = True
    overlap_uploads: bool = False
    pack_decode_uploads: bool = False
    fuse_upload_progress: bool = False
    overlap_b_only: bool = False
    concurrent_ingress: bool = False
    decode_workspace: Literal["standard", "reuse", "ahead", "direct"] = "standard"
    dispatch_before_egress: bool = False
    compact_continuations: bool = False
    early_a2: bool = False
    frozen_cycle_graph: bool = False
    cycle_boundary: Literal["masked", "exact", "reserved"] = "masked"
    cycle_exact_shapes: tuple[tuple[int, ...], ...] = ()  # Row counts from first stage through B.
    retire_cycle_together: bool = False
    recheck_before_freeze: bool = False
    async_cycle: bool = False
    cycle_lookahead: bool = False
    compact_cycle_inputs: bool = False
    edge_prefix_graph: bool = False
    edge_tail_graph: bool = False
    inline_cycle_anchor: bool = False
    warm_edge_batches: bool = False
    warm_cloud_mixed: bool = False
    cycle_notify: bool = False
    cooperative_cycle_notify: bool = False
    probe_on_pressure: bool = False
    trace_cycle_wake: bool = False
    idle_rpc_reader: bool = False
    trace_controller_pauses: bool = False
    freeze_controller_gc: bool = False
    shared_eager_output: bool = False
    shared_decode_output: bool = False
    shared_eager_input: bool = False
    shared_decode_input: bool = False
    eager_cycle: bool = False
    eager_lookahead: bool = False
    background_eager: bool = False
    queue_eager_successor: bool = False
    decode_upload_receipt: bool = False
    single_session_result: bool = False
    single_graph_upload: bool = False
    single_metadata_lookahead: bool = False
    reuse_cycle_timing: bool = False
    refill_on_completion: bool = False
    refill_after_eager: bool = False
    edge_linked_decode: bool = False
    edge_submit_successor: bool = False
    third_decode_slot: bool = False
    burst_rpc_reader: bool = False
    buffer_rpc_notices: bool = False
    cycle_device_handoff: bool = False
    async_event_writer: bool = False

    def __post_init__(self):
        if self.cycle_device_handoff and (not self.cycle_lookahead or self.inline_cycle_anchor):
            raise ValueError("cycle_device_handoff needs cycle_lookahead and a post-graph clock anchor")
        if self.buffer_rpc_notices and not self.idle_rpc_reader:
            raise ValueError("buffer_rpc_notices requires idle_rpc_reader")
        if self.burst_rpc_reader and not self.idle_rpc_reader:
            raise ValueError("burst_rpc_reader requires idle_rpc_reader")
        if self.third_decode_slot and not self.cycle_lookahead:
            raise ValueError("third_decode_slot requires masked cycle_lookahead")
        if self.refill_after_eager and not (self.refill_on_completion and self.eager_lookahead):
            raise ValueError("refill_after_eager requires refill_on_completion and eager_lookahead")
        if self.refill_on_completion and (not self.cycle_lookahead or self.dispatch_before_egress):
            raise ValueError("refill_on_completion requires lookahead with immediate egress")
        if self.reuse_cycle_timing and not (self.retire_cycle_together and self.frozen_cycle_graph):
            raise ValueError("reuse_cycle_timing requires grouped retirement of frozen graphs")
        if self.single_metadata_lookahead and not (self.single_graph_upload and self.single_session_result):
            raise ValueError("single_metadata_lookahead requires a direct upload and single-session result")
        if self.single_graph_upload and not (self.decode_upload_receipt and self.compact_cycle_inputs
                                             and self.cycle_lookahead and not self.trace_upload):
            raise ValueError("single_graph_upload requires receipts, compact lookahead and untraced uploads")
        if self.edge_submit_successor and not self.edge_linked_decode:
            raise ValueError("edge_submit_successor requires edge_linked_decode")
        if self.edge_linked_decode and not (self.edge_prefix_graph and self.edge_tail_graph):
            raise ValueError("edge_linked_decode requires both edge graph types")
        if self.single_session_result and not self.cycle_notify:
            raise ValueError("single_session_result requires asynchronous completion notifications")
        if self.decode_upload_receipt and not (self.async_cycle and self.pack_decode_uploads):
            raise ValueError("decode_upload_receipt requires packed rank-local uploads and asynchronous cycles")
        if self.queue_eager_successor and not self.background_eager:
            raise ValueError("queue_eager_successor requires background_eager")
        if self.background_eager and not (self.eager_lookahead and self.cycle_notify and not self.concurrent_ingress):
            raise ValueError("background_eager needs eager lookahead, cycle notifications and its own forward queue")
        if self.eager_lookahead and not (self.eager_cycle and self.cycle_lookahead):
            raise ValueError("eager_lookahead requires eager_cycle and two independent cycle slots")
        if self.eager_cycle and (not self.async_cycle or self.decode_workspace != "standard"):
            raise ValueError("eager_cycle requires asynchronous retirement and standard stage inputs")
        if self.shared_eager_output and (not self.async_cycle or self.dispatch_before_egress):
            raise ValueError("shared_eager_output requires ordered cycle retirement and immediate egress")
        if self.shared_decode_output and (not self.shared_eager_output or self.cycle_boundary != "masked"
                                          or self.early_a2):
            raise ValueError("shared_decode_output requires the ordered output region and compact masked rows")
        if self.shared_eager_input and (not self.overlap_uploads or self.overlap_b_only or self.fuse_upload_progress):
            raise ValueError("shared_eager_input requires asynchronous rank-local upload commands")
        if self.shared_decode_input and not (self.shared_eager_input and self.pack_decode_uploads):
            raise ValueError("shared_decode_input requires the shared input region and packed decode uploads")
        if self.cooperative_cycle_notify and not self.cycle_notify:
            raise ValueError("cooperative_cycle_notify requires cycle_notify")
        if self.probe_on_pressure and not (self.cycle_notify and self.cycle_lookahead):
            raise ValueError("probe_on_pressure requires cycle_notify and cycle_lookahead")
        if self.trace_cycle_wake and not self.cycle_notify:
            raise ValueError("trace_cycle_wake requires cycle_notify")
        if self.idle_rpc_reader and not self.cycle_notify:
            raise ValueError("idle_rpc_reader requires cycle_notify")
        if self.cycle_notify and not self.async_cycle:
            raise ValueError("cycle_notify requires asynchronous graph completion")
        if self.inline_cycle_anchor and not self.async_cycle:
            raise ValueError("inline_cycle_anchor requires asynchronous graph completion")
        if self.compact_cycle_inputs and (not self.frozen_cycle_graph or not self.pack_decode_uploads
                                          or self.cycle_boundary != "masked"):
            raise ValueError("compact_cycle_inputs needs packed decode uploads and masked cycle graphs")
        if self.cycle_lookahead and (not self.async_cycle or self.cycle_boundary != "masked" or self.inflight < 2):
            raise ValueError("cycle_lookahead needs async masked graphs and two in-flight slots")
        if self.async_cycle and (not self.retire_cycle_together or not self.overlap_uploads or self.overlap_b_only):
            raise ValueError("async_cycle needs joint retirement and rank-local uploads for every stage")
        if self.recheck_before_freeze and not self.frozen_cycle_graph:
            raise ValueError("pre-freeze readiness checks require frozen_cycle_graph")
        if self.retire_cycle_together and (not self.frozen_cycle_graph or self.fuse_upload_progress):
            raise ValueError("joint cycle retirement requires whole-cycle graphs and separate ingress progress")
        if self.cycle_boundary != "masked" and not self.frozen_cycle_graph:
            raise ValueError("direct cycle boundaries require frozen_cycle_graph")
        if (self.cycle_boundary == "exact") != bool(self.cycle_exact_shapes):
            raise ValueError("supply cycle_exact_shapes only for exact cycle boundaries")
        if self.frozen_cycle_graph:
            if self.graph_shapes or self.early_a2 or self.decode_workspace == "direct":
                raise ValueError("whole-cycle replay owns graph selection and segment boundaries")
            if any(min(n, t) > self.block_size for n, t in zip(self.sequences, self.decode_limits)):
                raise ValueError("cycle padding requires one distinct scratch slot per padded row")
            if self.gamma_a_ms is not None or self.gamma_b_ms is not None:
                raise ValueError("stage-only calibration cannot bound a padded ACL cycle")
        if self.early_a2 and (not self.compact_continuations or len(self.cuts) < 3):
            raise ValueError("early A2 requires compact continuations and a distinct second A stage")
        if self.compact_continuations and (not self.concurrent_ingress or self.decode_workspace != "ahead"):
            raise ValueError("compact continuations require concurrent ingress and the ahead workspace")
        if self.concurrent_ingress and not self.fuse_upload_progress:
            raise ValueError("concurrent worker intake requires fused progress")
        if self.overlap_b_only and (not self.pack_decode_uploads or self.fuse_upload_progress):
            raise ValueError("B-only overlap requires packed uploads and separate progress")
        if self.fuse_upload_progress and not self.pack_decode_uploads:
            raise ValueError("joint ingress progress requires packed uploads")
        if self.pack_decode_uploads and not self.overlap_uploads:
            raise ValueError("packed decode uploads require rank-local overlapped uploads")
        if self.defer_unrelated_uploads and self.overlap_uploads:
            raise ValueError("choose either FCFS overlapped uploads or deferred uploads")
        if not self.cuts or min(self.cuts) < 1 or any(
            b <= a for a, b in zip(self.cuts, self.cuts[1:])
        ):
            raise ValueError("cuts must be strictly increasing positive depths")
        if len(self.tokens) != len(self.cuts) or len(self.sequences) != len(self.cuts):
            raise ValueError("supply one token and sequence limit per cut")
        if min(self.tokens + self.sequences) < 1 or any(
            b <= a for a, b in zip(self.tokens, self.tokens[1:])
        ) or any(b < a for a, b in zip(self.sequences, self.sequences[1:])):
            raise ValueError("invalid per-stage batch limits")
        if len(self.entry_upload_limits) != len(self.cuts) or any(
            not 1 <= upload <= batch for upload, batch in zip(self.entry_upload_limits, self.tokens)
        ):
            raise ValueError("each entry upload limit must fit its stage token budget")
        if self.decode_tokens is not None and (
            len(self.decode_tokens) != len(self.cuts)
            or any(not 1 <= cap <= peak for cap, peak in zip(self.decode_tokens, self.tokens))
            or any(b < a for a, b in zip(self.decode_tokens, self.decode_tokens[1:]))
        ):
            raise ValueError("decode token limits must fit the stage budgets and be nondecreasing")
        if not 1 <= self.reserve_tokens <= self.tokens[-1]:
            raise ValueError("invalid deep-entry reservation")
        if self.blocks < 2 or min(self.block_size, self.inflight, self.max_model_len) < 1:
            raise ValueError("invalid KV or in-flight capacity")
        if self.warm_cloud_mixed and (not self.frozen_cycle_graph or len(self.cuts) < 2
                                      or self.sequences[1] < 2 or self.entry_upload_limits[1] < 2
                                      or min(self.tokens[1], self.block_size, self.max_model_len) < 3):
            raise ValueError("warm_cloud_mixed needs a frozen chain and two rows at its second stage")
        if any(x is not None and not 0 < x < float("inf")
               for x in (self.gamma_a_ms, self.gamma_b_ms)):
            raise ValueError("duration budgets must be positive finite milliseconds")
        for lengths in self.graph_shapes:
            if (not lengths or len(lengths) > min(self.sequences[-1], self.decode_limits[-1])
                    or any(n < 1 or n > self.max_model_len for n in lengths)):
                raise ValueError("decode graph shapes must fit batch and context limits")
        for shape in self.cycle_exact_shapes:
            first = len(self.cuts) - len(shape)
            if (not shape or first < 0 or any(b < a for a, b in zip(shape, shape[1:]))
                    or any(not 1 <= n <= min(self.sequences[s], self.decode_limits[s])
                           for s, n in enumerate(shape, first))):
                raise ValueError("exact cycle shapes must be valid nondecreasing suffix row counts")

    @classmethod
    def load(cls, path: str) -> "Layout":
        return msgspec.json.decode(Path(path).read_bytes(), type=cls)

    @property
    def b(self) -> int:
        return len(self.cuts) - 1

    @property
    def graph_slots(self) -> int:
        """Independent captures per entry. Eager workspace sizing is separate."""
        return 1 + int(self.cycle_lookahead) + int(self.third_decode_slot)

    @property
    def cloud_stage_slots(self) -> int:
        if not self.eager_cycle:
            return self.inflight
        return max(self.inflight, len(self.cuts) * (2 if self.eager_lookahead else 1))

    @property
    def edge_graph_sizes(self) -> tuple[int, ...]:
        if not (self.edge_prefix_graph or self.edge_tail_graph):
            return ()
        size = min(16, self.sequences[-1], self.decode_limits[-1], self.block_size)
        return tuple(n for n in (1, 4, 8) if n < size) + (size,)

    @property
    def entry_upload_limits(self) -> tuple[int, ...]:
        return self.tokens if self.upload_tokens is None else self.upload_tokens

    @property
    def decode_limits(self) -> tuple[int, ...]:
        return self.tokens if self.decode_tokens is None else self.decode_tokens

    def single_decode_transfer(self, units: tuple["Work", ...]) -> bool:
        # Any remaining row may keep the entire packed allocation alive
        # after its peers are cancelled. It must fit each admission claim.
        n = len(units)
        return n > 0 and all(u.phase == "decode" and u.count == 1
                             and n <= min(u.end, self.entry_upload_limits[u.entry]) for u in units)

    def batch_token_limit(self, stage: int, members: tuple["Work", ...]) -> int:
        if self.decode_tokens is None or any(unit.phase == "prefill" for unit in members):
            return self.tokens[stage]
        return self.decode_tokens[stage]

    @property
    def pages_per_full_context(self) -> int:
        return (self.max_model_len + self.block_size - 1) // self.block_size

    def with_resident_sessions(self, sessions: int) -> "Layout":
        """Size each layer for at least this many full contexts plus scratch page zero."""
        if type(sessions) is not int or sessions < 1:
            raise ValueError("KV resident sessions must be a positive integer")
        blocks = 1 + sessions * self.pages_per_full_context
        if blocks <= self.blocks:
            return self
        return msgspec.structs.replace(self, blocks=blocks)

    def layers(self, stage: int, depth: int) -> tuple[int, int]:
        if self.cuts[-1] >= depth - 1 or not -1 <= stage <= self.b + 1:
            raise ValueError("partition must leave a cloud suffix and an edge tail")
        bounds = (0, *self.cuts, depth - 1, depth)
        return bounds[stage + 1], bounds[stage + 2]


class Work(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    request: str
    step: int
    entry: int
    start: int
    count: int
    phase: Literal["prefill", "decode"]
    emit: bool

    def __post_init__(self):
        if not self.request or min(self.step, self.entry, self.start) < 0 or self.count < 1:
            raise ValueError("invalid work unit")
        if self.phase == "decode" and (self.count != 1 or not self.emit):
            raise ValueError("ordinary decode processes one token and emits one token")

    @property
    def end(self) -> int:
        return self.start + self.count


class Action(msgspec.Struct, frozen=True):
    cycle: int
    stage: int
    members: tuple[Work, ...]
    inherited: int

    @property
    def rows(self) -> int:
        return sum(unit.count for unit in self.members)


class Generate(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    request: str
    prompt_ids: tuple[int, ...]
    cut: int
    max_tokens: int
    temperature: float = 0.0
    seed: int = 0
    ignore_eos: bool = False

    def __post_init__(self):
        if not self.request or not self.prompt_ids or self.max_tokens < 1:
            raise ValueError("generation needs input IDs and a positive output limit")
        if not 0 <= self.temperature < float("inf"):
            raise ValueError("invalid sampling temperature")


class Message(msgspec.Struct, frozen=True, forbid_unknown_fields=True, omit_defaults=True):
    """A typed control frame, optionally followed by two contiguous tensor frames."""

    kind: Literal["open", "accepted", "work", "result", "close", "cancel",
                  "generate", "token", "done", "error", "heartbeat"]
    request: str
    version: int = 1
    model_key: str = ""
    entry: int = 0
    length: int = 0
    work: Work | None = None
    generate: Generate | None = None
    token: int | None = None
    detail: str = ""

    def __post_init__(self):
        if self.version != 1 or not self.request:
            raise ValueError("unsupported protocol version or empty request ID")
