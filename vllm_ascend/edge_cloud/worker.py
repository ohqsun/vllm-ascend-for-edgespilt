# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Segment RPCs run in the same persistent vLLM workers on every TP rank."""

import select
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import msgspec
import torch
import torch_npu

from vllm.config import set_current_vllm_config
from vllm.distributed import get_tp_group
from vllm.v1.worker.workspace import init_workspace_manager

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.rotary_embedding import set_cos_and_sin
from vllm_ascend.utils import enable_sp, flashcomm2_enable, set_potential_max_tokens, set_weight_prefetch_method
from vllm_ascend.worker.worker import NPUWorker

from .device import DecodeWorkspace, SegmentAttention, causal_mask
from .input_region import map_input, read_group
from .model import load_partition, local_stages
from .output_region import map_output, publish
from .pages import BatchRows
from .protocol import Action, Layout, Work
from .timing import EventClock, ReplayTiming, graph_end_anchor
from .transport import check_frames

Tables = tuple[tuple[int, ...], ...]


def event():
    return torch.npu.Event(enable_timing=True)


@dataclass
class Running:
    start: torch.npu.Event
    packed: torch.npu.Event
    end: torch.npu.Event
    safe: torch.npu.Event
    host: torch.Tensor | None
    refs: tuple
    slot: int
    mode: str = "eager"
    graph_copies: tuple = ()
    preparation: tuple = ()
    workspace: DecodeWorkspace | None = None
    ahead_timing: tuple = ()
    inherited_prepared: int = 0
    consumed_boundary: torch.Tensor | None = None
    skipped_rows: int = 0
    fence: torch.npu.Event | None = None
    cycle_timing: tuple = ()
    eager_timing: tuple = ()
    output_rows: list[int] | None = None


class SegmentWorker(NPUWorker):
    def init_device(self):
        self.device = self._init_device()
        init_workspace_manager(self.device, 1)
        if enable_sp(self.vllm_config) or flashcomm2_enable():
            raise ValueError("segment boundaries require replicated hidden states; disable FlashComm")
        self.compute = torch.npu.current_stream(self.device)
        self.upload = torch.npu.Stream(device=self.device)
        self.download = torch.npu.Stream(device=self.device)
        self.prepare_stream = torch.npu.Stream(device=self.device)

    @torch.inference_mode()
    def load_model(self, *, load_dummy_weights=False):
        extra = self.vllm_config.additional_config["edge_cloud"]
        self.layout = layout = msgspec.convert(extra["layout"], type=Layout)
        self.stages = local_stages(layout, extra["entries"])
        self.width = self.model_config.hf_text_config.hidden_size
        self.dtype = self.model_config.dtype
        with set_current_vllm_config(self.vllm_config):
            # The stock model runner initializes these before constructing Qwen3.
            # Both RMSNorm and dense TP projections call the prefetch method even
            # when weight prefetching is disabled.
            set_weight_prefetch_method(get_ascend_config().weight_prefetch_config)
            set_potential_max_tokens(self.vllm_config)
            if self.model_config.hf_text_config.model_type == "qwen3_moe":
                from vllm_ascend.ascend_forward_context import set_mc2_mask, set_mc2_tokens_capacity

                set_mc2_tokens_capacity(self.vllm_config, layout.sequences[-1], 1)
                set_mc2_mask(self.vllm_config, self.device)
            self.model = load_partition(self.vllm_config, layout, self.stages, self.device)
            hf = self.model.config
            tp = self.parallel_config.tensor_parallel_size
            rows = layout.tokens[-1]
            row_bytes = self.width * self.dtype.itemsize
            table_width = (layout.max_model_len + layout.block_size - 1) // layout.block_size
            # Room for both boundary tensors of every outstanding output, each
            # action's position/slot/table metadata, and the peak dense Qwen3
            # projections. Weights, native attention workspaces, graphs and the
            # physical KV pool are reflected separately in available device memory.
            intermediate = (hf.intermediate_size + tp - 1) // tp
            if hf.model_type == "qwen3_moe":
                # Reserve room for routed rows, including dispatch and combine.
                routed = hf.num_experts_per_tok * (2 * self.width + 3 * hf.moe_intermediate_size)
                intermediate = max(intermediate, (routed + 2) // 3)
            slots = layout.cloud_stage_slots if extra["entries"] is None else layout.inflight
            self.workspace_reserve = (
                slots * (2 * rows * row_bytes + rows * 32
                                   + layout.sequences[-1] * table_width * 4)
                + rows * (8 * self.width + 3 * intermediate) * self.dtype.itemsize
            )
            owned = sum(hi - lo for lo, hi in self.model.ranges.values())
            required = (owned * 2 * layout.blocks * layout.block_size * self.dtype.itemsize
                        * self.model_config.get_num_kv_heads(self.parallel_config)
                        * self.model_config.get_head_size())
            required += slots * 2 * rows * row_bytes
            if extra["entries"] is None and layout.decode_workspace != "standard":
                n = min(layout.sequences[-1], layout.decode_limits[-1])
                count = layout.inflight + int(layout.decode_workspace in ("ahead", "direct"))
                required += count * (n * (12 + 4 * table_width) + 4 * (n + 1))
                if layout.decode_workspace == "direct":
                    required += count * 2 * n * row_bytes
            if required > self.capacity():
                raise ValueError("configured KV pool and in-flight buffers exceed rank memory")
            self.cache_config.num_gpu_blocks = layout.blocks
            set_cos_and_sin(self.vllm_config, layout.sequences[-1], 1, self.dtype, self.device)
            mask = causal_mask(self.vllm_config, self.device)
            self.attn = {s: SegmentAttention(self.vllm_config, self.model, layout, s,
                                             self.device, mask) for s in self.stages}
        self.scratch = torch.empty(
            (slots, 2, layout.tokens[-1], self.width),
            dtype=self.dtype, device=self.device,
        )
        self.free_slots = list(range(slots))
        self.decode_free = []
        self.decode_prefix = {}
        self.boundary_free = []
        self.boundary_inputs = {}
        if extra["entries"] is None and layout.decode_workspace != "standard":
            self.decode_free = [DecodeWorkspace(layout, self.device) for _ in range(
                layout.inflight + int(layout.decode_workspace in ("ahead", "direct")))]
        if extra["entries"] is None and layout.decode_workspace == "direct":
            if layout.graph_shapes:
                raise ValueError("direct boundary benchmark requires eager execution")
            torch.ops.load_library(str(Path(__file__).with_name("edge_cloud_norm_out.so")))
            capacity = min(layout.decode_limits[-1], layout.sequences[-1])
            self.boundary_free = [self.scratch.new_empty((2, capacity, self.width))
                                  for _ in range(layout.inflight + 1)]
        self.inputs = {}
        self.preplaced = None
        self.prepared_single = None
        self.input_groups = {}
        self.upload_traces = {}
        self.carry = {}
        self.running: dict[tuple[int, int], Running] = {}
        self.generators = {}
        from .graphs import DecodeGraphs

        self.graphs = DecodeGraphs(self)
        self.force_eager = False
        self.edge_graphs = {}
        if extra["entries"] is not None and layout.edge_graph_sizes:
            if self.parallel_config.tensor_parallel_size != 1:
                raise ValueError("edge decode graphs require one rank per edge group")
            from .edge_graph import EdgeGraph

            with set_current_vllm_config(self.vllm_config):
                for n in layout.edge_graph_sizes:
                    if layout.edge_prefix_graph:
                        for entry in extra["entries"]:
                            self.edge_graphs[entry, n] = EdgeGraph(self, entry, n)
                    if layout.edge_tail_graph:
                        self.edge_graphs[None, n] = EdgeGraph(self, None, n)
        torch.npu.synchronize(self.device)
        self.timer = EventClock(self.compute)
        self.forward_task = None
        self.forward_cycle = None
        self.forward_queue = {}
        self.next_descriptor = None
        self.forward_pool = None
        self.launch_wakeup = None
        self.cycle_notifier = None
        self.shared_output = None
        self.shared_input = None
        self.reader_wait = None
        if layout.idle_rpc_reader and extra["entries"] is None:
            from vllm.distributed.device_communicators import shm_broadcast
            from vllm.v1.executor.multiproc_executor import WorkerProc

            from .reader_wait import install_once

            if shm_broadcast.SPINLOOP_EXT_ENABLED or self.parallel_config.nnodes_within_dp != 1:
                raise ValueError("idle_rpc_reader requires vLLM 0.23.0 with a local Python SHM reader")
            install_once(self, WorkerProc)
        if (layout.concurrent_ingress or layout.background_eager) and extra["entries"] is None:
            self.forward_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cloud-forward",
                                                   initializer=torch.npu.set_device, initargs=(self.device,))

    def shutdown(self):
        # A final forward may still record an event for the notifier.
        pool = getattr(self, "forward_pool", None)
        if pool is not None:
            pool.shutdown(wait=True)
        for name in ("shared_input", "shared_output"):
            region = getattr(self, name, None)
            if region is not None:
                region.close()
        notifier = getattr(self, "cycle_notifier", None)
        if notifier is not None:
            notifier.close()
        wake = getattr(self, "launch_wakeup", None)
        if wake is not None:
            wake.close()
        super().shutdown()

    def map_eager_output(self, path, capacity):
        if self.rank != 0:
            return None
        expected = 2 * self.layout.tokens[-1] * self.width * self.dtype.itemsize
        if not self.layout.shared_eager_output or self.shared_output is not None or capacity != expected:
            raise ValueError("unexpected shared B output configuration")
        self.shared_output = map_output(path, capacity)
        return capacity

    def map_eager_input(self, path, capacity):
        expected = 2 * self.layout.tokens[-1] * self.width * self.dtype.itemsize
        if not self.layout.shared_eager_input or self.shared_input is not None or capacity != expected:
            raise ValueError("unexpected shared input configuration")
        self.shared_input = map_input(path, capacity)
        return capacity

    def put_shared_inputs(self, offset, units):
        if not self.layout.shared_eager_input or not (
            any(u.phase == "prefill" for u in units)
            or (self.layout.shared_decode_input and len(units) > 1 and all(u.phase == "decode" for u in units))
        ):
            raise ValueError("expected a prefill or enabled multi-row decode group")
        # put_input joins the planes and pins a private copy on each rank
        # before returning. No reference to the shared bytes survives this RPC.
        self.put_inputs(read_group(self.shared_input, offset, units, self.width * self.dtype.itemsize))

    def set_cycle_wakeup(self, address):
        if self.layout.idle_rpc_reader and self.reader_wait is None:
            raise RuntimeError("vLLM MP reader did not install its bounded idle wait")
        if self.rank != 0:
            return None
        from .cycle_progress import FenceNotifier

        self.cycle_notifier = FenceNotifier(address, torch.npu.set_device, self.device,
                                             cooperative=self.layout.cooperative_cycle_notify,
                                             trace=self.layout.trace_cycle_wake)
        return self.cycle_notifier.sock.getsockname()

    def set_launch_wakeup(self, address):
        self.launch_wakeup = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.launch_wakeup.connect(address)
        self.launch_wakeup.setblocking(False)
        return self.launch_wakeup.getsockname()

    def park_host_launch(self, epoch):
        # Keep the native MP reader out of its Python SHM polling loop while
        # the forward thread is issuing work. Either input or a completed host
        # launch wakes the controller, which releases this wait on every rank.
        until = time.monotonic() + 0.020
        while self.forward_task is not None and not self.forward_task.done():
            left = until - time.monotonic()
            if left <= 0 or not select.select([self.launch_wakeup], [], [], left)[0]:
                break
            if self.launch_wakeup.recv(8) == epoch:
                break

    def _wake_controller(self, _future):
        try:
            self.launch_wakeup.send(b"1")
        except BlockingIOError:
            pass  # The controller also rechecks periodically.

    def start_launch(self, action, tables, next_tables=()):
        if self.forward_task is not None:
            raise RuntimeError("previous host launch still outstanding")
        self.forward_task = self.forward_pool.submit(self.launch, action, tables, next_tables)
        self.forward_task.add_done_callback(self._wake_controller)
        if self.layout.compact_continuations:
            self.next_descriptor = ((action.cycle, action.stage + 1, action.members, next_tables)
                                    if next_tables else None)

    def start_continuation(self, cycle, stage, inherited, additions, tables, next_tables=()):
        prefix = self.next_descriptor
        if (prefix is None or prefix[:2] != (cycle, stage) or len(prefix[2]) != inherited
                or len(prefix[3]) != inherited or len(additions) != len(tables)):
            raise RuntimeError("invalid prepared continuation")
        # The scheduler froze additions at the usual FCFS boundary. Each rank
        # has already received the byte-identical inherited members and pages.
        action = Action(cycle, stage, prefix[2] + additions, inherited)
        self.start_launch(action, prefix[3] + tables, next_tables)

    def clock(self, stamp) -> int:
        return self.timer.time_ns(stamp)

    def _refresh_clock(self):
        if self.forward_task is None and not self.inputs and not self.running and not self.carry:
            self.timer = self.timer.refresh_if_idle(self.compute)

    def capacity(self):
        free, total = torch.npu.mem_get_info(self.device)
        spare = int(total * (1 - self.cache_config.gpu_memory_utilization))
        return max(0, free - spare - self.workspace_reserve)

    def kv_cache_bytes(self):
        layers = self.vllm_config.compilation_config.static_forward_context
        return sum(layers[name].kv_cache.nbytes for attention in self.attn.values() for name in attention.names)

    def hardware(self):
        return (torch.npu.get_device_name(self.device),
                torch_npu.__version__, torch.version.cann if hasattr(torch.version, "cann") else None,
                str(torch.__version__))

    def warm_cloud_mixed(self):
        """Exercise both eager paths before admission, with only scratch KV page zero.

        A client warmup does not guarantee a decode row will meet a prefill
        chunk in the same frozen cycle. In that case the first live mixed
        cycle can pay the one-time initialization cost of both dispatches.
        """
        cfg = self.layout
        if (not cfg.warm_cloud_mixed or self.cycle_serial or self.inputs or self.running or self.carry
                or self.forward_task is not None):
            raise RuntimeError("mixed warmup is only valid on a fresh cloud executor")
        size = min(cfg.tokens[1], cfg.max_model_len, cfg.block_size, cfg.entry_upload_limits[1] + 1)
        # The single decode row writes the last slot. The second member
        # writes the preceding slots, all on the reserved scratch page.
        decode = Work("warm-decode", 1, 0, size - 1, 1, "decode", True)
        prompt = Work("warm-prompt", 0, 1, 0, size - 1, "prefill", True)
        reports = []
        for action in (Action(0, 0, (decode,), 0), Action(0, 1, (decode, prompt), 1)):
            report = self.profile_action(action, ((0,),) * len(action.members), force_eager=True)
            reports.append(dict(stage=action.stage, rows=action.rows, npu_ms=report["npu_ms"]))
        if self.inputs or self.running or self.carry or self.cycle_serial:
            raise RuntimeError("mixed warmup left live work")
        return reports

    @torch.inference_mode()
    def profile_action(self, action, tables, force_eager=False):
        """Seed representative device inputs on an isolated calibration executor."""
        self._refresh_clock()
        chunks = []
        if action.inherited:
            chunks.append((None, sum(u.count for u in action.members[:action.inherited])))
        chunks.extend((u.request, u.count) for u in action.members[action.inherited:])
        with torch.npu.stream(self.compute):
            for request, rows in chunks:
                pair = tuple(torch.zeros((rows, self.width), device=self.device,
                                         dtype=self.dtype) for _ in range(2))
                ready = event()
                ready.record()
                if request is None:
                    self.carry[action.cycle] = (pair, ready)
                else:
                    self.inputs[request] = (pair, ready)
        self.force_eager = force_eager
        try:
            self.launch(action, tables)
        finally:
            self.force_eager = False
        key = (action.cycle, action.stage)
        self.running[key].safe.synchronize()
        report = self.retire(key)
        report.pop("frames")
        self.carry.pop(action.cycle, None)
        return report

    def _from_wire(self, raw, count, trace=None):
        if trace is not None:
            begin = time.monotonic_ns()
        data = torch.frombuffer(raw if isinstance(raw, bytearray) else bytearray(raw), dtype=torch.uint8)
        view = data.view(self.dtype).reshape(count, self.width)
        if trace is not None:
            viewed = time.monotonic_ns()
            trace["host"].append(("wire", begin, viewed))
        measure_device = trace is not None and self.layout.trace_upload_device_events
        pinned = view.pin_memory()
        if trace is not None:
            pinned_ns = time.monotonic_ns()
            trace["host"].append(("pin", viewed, pinned_ns))
        if measure_device:
            first = event()
            first.record()
        device = pinned.to(self.device, non_blocking=True)
        if measure_device:
            end = event()
            end.record()
            trace["device"].append(("h2d", first, end))
        if trace is not None:
            trace["host"].append(("h2d_submit", pinned_ns, time.monotonic_ns()))
        return device

    def _to_host(self, pair):
        host = torch.empty((2, *pair[0].shape), dtype=self.dtype, pin_memory=True)
        for dst, src in zip(host, pair, strict=True):
            dst.copy_(src, non_blocking=True)
        return host

    @staticmethod
    def frames(host):
        return tuple(t.view(torch.uint8).numpy().tobytes() for t in host)

    @torch.inference_mode()
    def put_input(self, unit: Work, frames, *, allow_local=True):
        trace = {"host": [], "device": [], "start_ns": time.monotonic_ns()} if self.layout.trace_upload else None
        self._refresh_clock()
        if unit.request in self.inputs:
            raise ValueError("duplicate activation upload")
        with torch.npu.stream(self.upload):
            if self.layout.overlap_uploads and allow_local:
                # MP collective_rpc has already delivered the same frames to each local TP rank.
                begin = time.monotonic_ns() if trace is not None else None
                raw = bytearray().join(frames)
                if trace is not None:
                    trace["host"].append(("wire", begin, time.monotonic_ns()))
                both = self._from_wire(raw, 2 * unit.count, trace)
                pair = both.split(unit.count)
            else:
                if self.rank == 0:
                    pair = tuple(self._from_wire(f, unit.count, trace) for f in frames)
                else:
                    begin = time.monotonic_ns() if trace is not None else None
                    pair = tuple(torch.empty((unit.count, self.width), device=self.device,
                                             dtype=self.dtype) for _ in range(2))
                    if trace is not None:
                        trace["host"].append(("allocate", begin, time.monotonic_ns()))
                group = get_tp_group()
                measure_device = trace is not None and self.layout.trace_upload_device_events
                if trace is not None:
                    begin = time.monotonic_ns()
                if measure_device:
                    first = event()
                    first.record()
                for tensor in pair:
                    group.broadcast(tensor)
                if measure_device:
                    end = event()
                    end.record()
                    trace["device"].append(("broadcast", first, end))
                if trace is not None:
                    trace["host"].append(("broadcast_submit", begin, time.monotonic_ns()))
            ready = event()
            ready.record()
        self.inputs[unit.request] = (pair, ready)
        if trace is not None:
            trace["issued_ns"] = time.monotonic_ns()
            self.upload_traces[unit.request] = trace

    def put_inputs(self, items, allow_local=True):
        # Validate the entire command before publishing any request.
        requests = {unit.request for unit, _ in items}
        if len(requests) != len(items) or not requests.isdisjoint(self.inputs):
            raise ValueError("duplicate activation upload")
        if allow_local and self.layout.pack_decode_uploads and self._can_pack_uploads(items):
            self._put_decode_group(items)
        else:
            for unit, frames in items:
                self.put_input(unit, frames, allow_local=allow_local)

    def _can_pack_uploads(self, items):
        return len(items) > 1 and self.layout.single_decode_transfer(tuple(u for u, _ in items))

    @torch.inference_mode()
    def put_single_graph_input(self, unit, frames):
        """Prepare one idle graph slot, but do not issue the graph or modify KV."""
        if (not self.layout.single_graph_upload or self.inputs or self.running or self.preplaced is not None
                or not self.layout.single_decode_transfer((unit,))):
            raise RuntimeError("single graph upload requires an idle worker and one decode row")
        check_frames(frames, 1, self.width, self.dtype.itemsize)
        self._refresh_clock()
        cap = self._graph_capture(self.cycle_serial, unit.entry)
        bank = cap.banks[0]
        with torch.npu.stream(self.upload):
            self.single_row.copy(frames, bank)
            ready = event()
            ready.record()
        # This command replaces put_decode_ready. The same four-rank receipt
        # gates FCFS and also makes the pinned staging row safe to reuse.
        ready.synchronize()
        self.inputs[unit.request] = bank.inputs[:, :1].unbind(), ready
        self.preplaced = unit, cap
        return {unit.request: self.clock(ready)}

    def _resolve_preplaced(self, cap=None, commands=()):
        """Consume a verified placement or recover private storage before any other launch."""
        if self.preplaced is None:
            return False
        unit, reserved = self.preplaced
        self.preplaced = None
        pair, _ = self.inputs.pop(unit.request)
        if (cap is reserved and commands and commands[0][0].members == (unit,)
                and commands[-1][0].members == (unit,)):
            return True
        # Normally unreachable: protect the upload if an alternate plan is
        # chosen (for example after a custom admission policy intervenes).
        with torch.npu.stream(self.upload):
            private = tuple(t.clone() for t in pair)
            safe = event()
            safe.record()
        safe.synchronize()
        self.inputs[unit.request] = private, safe
        return False

    @torch.inference_mode()
    def _prepare_single_metadata(self, commands):
        """Compute a hint for the *other*, idle capture. No admission or KV write."""
        self.prepared_single = None
        unit, = commands[-1][0].members
        if unit.end >= self.layout.max_model_len or unit.end % self.layout.block_size == 0:
            return False
        successor = Work(unit.request, unit.step + 1, unit.entry, unit.end, 1, "decode", True)
        target = self._graph_capture(self.cycle_serial, unit.entry)
        tables = tuple(t for _, t in commands)
        with torch.npu.stream(self.prepare_stream):
            for index, mapping in enumerate(tables):
                target.metadata.fill(index, self._rows((successor,), mapping))
            target.metadata.upload()
            done = event()
            done.record()
        # This wait overlaps the current single-session graph on the compute
        # stream. Even a cancelled or replaced plan can safely refill the
        # pinned buffers on the very next call.
        done.synchronize()
        self.prepared_single = (target, successor, tables)
        return True

    def _take_single_metadata(self, cap, commands):
        prepared, self.prepared_single = self.prepared_single, None
        if prepared is None:
            return False
        reserved, expected, tables = prepared
        return (cap is reserved and len(commands) == len(tables)
                and all(action.stage == expected.entry + i and action.members == (expected,)
                        and action.inherited == int(i > 0) and mapping == tables[i]
                        for i, (action, mapping) in enumerate(commands)))

    def put_decode_ready(self, items):
        """Return the completion stamp in the existing upload response.

        Only one transfer is allowed. This worker never waits for another
        entry's independent upload or for the compute/download streams.
        """
        units = tuple(u for u, _ in items)
        if not self.layout.decode_upload_receipt or not self.layout.single_decode_transfer(units):
            raise ValueError("expected one packed decode transfer")
        self.put_inputs(items)
        requests = [u.request for u in units]
        fence = self.inputs[requests[0]][1]
        if any(self.inputs[r][1] is not fence for r in requests):
            raise RuntimeError("expected a single decode upload event")
        fence.synchronize()
        if self.layout.trace_upload:
            return self.input_ready_traced(requests)
        stamp = self.clock(fence)
        return dict.fromkeys(requests, stamp)

    @torch.inference_mode()
    def _put_decode_group(self, items):
        trace = {"host": [], "device": [], "start_ns": time.monotonic_ns()} if self.layout.trace_upload else None
        self._refresh_clock()
        with torch.npu.stream(self.upload):
            begin = time.monotonic_ns() if trace is not None else None
            compact = self.layout.compact_cycle_inputs
            if compact:
                # Preserve arrival order within each entry. The controller still
                # applies FCFS and capacity independently of this memory layout.
                items = sorted(items, key=lambda item: item[0].entry)
                frames = bytearray().join(pair[j] for j in (0, 1) for _, pair in items)
            else:
                frames = bytearray().join(f for _, pair in items for f in pair)
            if trace is not None:
                trace["host"].append(("wire", begin, time.monotonic_ns()))
            values = self._from_wire(frames, 2 * len(items), trace)
            values = values.view(2, len(items), self.width) if compact else values.view(len(items), 2, self.width)
            ready = event()
            ready.record()
            for i, (unit, _) in enumerate(items):
                if compact:
                    self.input_groups[unit.request] = (values, i)
                    self.inputs[unit.request] = (values[:, i:i + 1].unbind(), ready)
                else:
                    self.inputs[unit.request] = ((values[i, :1], values[i, 1:]), ready)
        if trace is not None:
            trace["issued_ns"] = time.monotonic_ns()
            for unit, _ in items:
                self.upload_traces[unit.request] = trace

    def input_ready(self, requests):
        if self.layout.pack_decode_uploads:
            stamps = {}
            ready = {}
            for r in requests:
                if r in self.inputs:
                    stamp = self.inputs[r][1]
                    key = id(stamp)
                    if key not in stamps:
                        stamps[key] = self.clock(stamp) if stamp.query() else None
                    if stamps[key] is not None:
                        ready[r] = stamps[key]
            return ready
        return {r: self.clock(self.inputs[r][1]) for r in requests
                if r in self.inputs and self.inputs[r][1].query()}

    def ingress_progress(self, items, requests, keys):
        """Process one FIFO intake, reap locally finished device work, then sample readiness."""
        if items:
            self.put_inputs(items)
        # While the forward thread builds a segment, this MP thread owns H2D.
        # It only publishes new inputs; retire and the next launch wait for the
        # writer of running/carry/scratch state to finish the current host launch.
        launched = True
        if self.layout.concurrent_ingress and self.forward_task is not None:
            launched = self.forward_task.done()
            if launched:
                self.forward_task.result()
                self.forward_task = None
        completed = [(key, self.retire(key)) for key in (keys if launched else ())
                     if key in self.running and self._ready(key)]
        ready = self.input_ready_traced(requests) if self.layout.trace_upload else self.input_ready(requests)
        return (completed, ready, launched) if self.layout.concurrent_ingress else (completed, ready)

    def input_ready_traced(self, requests):
        reports = {}
        for request, ready in self.input_ready(requests).items():
            trace = self.upload_traces[request]
            reports[request] = {
                "ready_ns": ready, "start_ns": trace["start_ns"], "issued_ns": trace["issued_ns"],
                "host": trace["host"],
                "device": [(kind, self.clock(start), self.clock(end)) for kind, start, end in trace["device"]],
                "clock_error_ns": self.timer.error_ns,
            }
        return reports

    def drop_input(self, request):
        prepared = self.prepared_single
        if prepared is not None and prepared[1].request == request:
            self.prepared_single = None
        # A cancelled transfer may still own device buffers on its upload stream.
        if self.preplaced is not None and self.preplaced[0].request == request:
            self.preplaced = None
        self.inputs.pop(request, None)
        self.input_groups.pop(request, None)
        self.upload_traces.pop(request, None)
        self.generators.pop(request, None)

    def _rows(self, units, tables):
        width = (self.layout.max_model_len + self.layout.block_size - 1) // self.layout.block_size
        return BatchRows.pack(units, tables, self.layout.block_size, width)

    def _cloud_forward(self, action, batch, hidden, residual):
        return self.graphs.forward(action, batch, hidden, residual)

    def graph_candidates(self):
        return self.graphs.candidates()

    def graph_room(self, key):
        _, lengths = key
        size = len(lengths)
        table_width = (self.layout.max_model_len + self.layout.block_size - 1) // self.layout.block_size
        io_bytes = size * (4 * self.width * self.dtype.itemsize + 4 * table_width + 32)
        return self.capacity() >= io_bytes

    @torch.inference_mode()
    def capture_graphs(self, keys):
        with set_current_vllm_config(self.vllm_config):
            self.graphs.capture(keys)

    @torch.inference_mode()
    def launch(self, action: Action, tables: Tables, next_tables: Tables = ()):
        if self.layout.cycle_device_handoff:
            self.handoff.after_eager()
        if self.layout.single_graph_upload:
            self._resolve_preplaced()
        prefix_buffer = self.decode_prefix.pop((action.cycle, action.stage), None)
        trace = self.layout.trace_prepare
        begin_ns = time.monotonic_ns() if trace else 0
        use_workspace = self.layout.decode_workspace != "standard" and all(
            u.phase == "decode" and u.count == 1 for u in action.members)
        workspace = prefix_buffer
        if use_workspace and workspace is None:
            workspace = self.decode_free.pop()
        inherited = action.inherited if use_workspace and prefix_buffer is not None else 0
        rows = self._rows(action.members[inherited:], tables[inherited:])
        rows_ns = time.monotonic_ns() if trace else 0
        with torch.npu.stream(self.prepare_stream):
            if trace:
                prepare_start = event()
                prepare_start.record()
            attention = self.attn[action.stage]
            if not use_workspace:
                batch = attention.prepare(rows)
            else:
                workspace.fill(rows, inherited)
                batch = workspace.batch(attention, action.members)
            prepared = event() if trace else torch.npu.Event()
            prepared.record()
        preparation = (begin_ns, rows_ns, time.monotonic_ns(), prepare_start, prepared) if trace else ()
        slot = self.free_slots.pop()
        start, packed, end = event(), event(), event()
        chunks = []
        if action.inherited:
            chunks.append(self.carry.pop(action.cycle))
        for unit in action.members[action.inherited:]:
            chunks.append(self.inputs.pop(unit.request))
            self.input_groups.pop(unit.request, None)
            if self.layout.trace_upload:
                self.upload_traces.pop(unit.request)
        boundary = self.boundary_inputs.pop(action.cycle, None)
        reuse_prefix = boundary is not None and use_workspace
        target = (boundary if reuse_prefix else self.scratch[slot])[:, :action.rows]
        skipped = action.inherited if reuse_prefix else 0
        with torch.npu.stream(self.compute), set_current_vllm_config(self.vllm_config):
            self.compute.wait_event(prepared)
            for _, ready in chunks:
                self.compute.wait_event(ready)
            start.record()
            offset = skipped
            for (hidden, residual), _ in (chunks[1:] if reuse_prefix else chunks):
                size = hidden.shape[0]
                target[0, offset:offset + size].copy_(hidden)
                target[1, offset:offset + size].copy_(residual)
                offset += size
            packed.record()
            if self.layout.decode_workspace == "direct" and action.stage == 0 and next_tables:
                destination = self.boundary_free.pop()
                output = attention.forward_out(self.model, batch, target[0], target[1], destination[:, :action.rows])
                self.boundary_inputs[action.cycle] = destination
                mode, graph_copies = "eager/direct", ()
            else:
                output, mode, graph_copies = self._cloud_forward(action, batch, target[0], target[1])
            end.record()
        host = None
        safe = end
        if action.stage < self.layout.b:
            self.carry[action.cycle] = (output, end)
        elif self.rank == 0:
            with torch.npu.stream(self.download):
                self.download.wait_event(end)
                host = self._to_host(output)
                safe = event()
                safe.record()
        ahead_timing = ()
        if next_tables:
            # FCFS additions are still chosen by the controller at the next boundary.
            next_buffer = self.decode_free.pop()
            ahead_start = time.monotonic_ns() if trace else 0
            with torch.npu.stream(self.prepare_stream):
                if trace:
                    first = event()
                    first.record()
                next_buffer.fill(self._rows(action.members, next_tables), 0)
                if trace:
                    last = event()
                    last.record()
                    ahead_timing = (time.monotonic_ns() - ahead_start, first, last)
            self.decode_prefix[action.cycle, action.stage + 1] = next_buffer
        self.running[action.cycle, action.stage] = Running(
            start, packed, end, safe, host, (batch, chunks, output), slot, mode, graph_copies, preparation, workspace, ahead_timing, inherited,
            boundary, skipped
        )

    def _finish_eager(self, *, wait):
        task = self.forward_task
        if task is None:
            return True
        if not wait and not task.done():
            return False
        task.result()
        self.forward_task = None
        self.forward_cycle = None
        return True

    def start_eager_cycle(self, commands):
        """Keep the MP reader available while Python submits the eager suffix."""
        if not self.layout.background_eager or not commands:
            raise RuntimeError("expected a background eager suffix")
        # One producer owns the compute stream. Joining here waits for
        # command submission only, never for B's download.
        self._finish_eager(wait=True)
        self.forward_cycle = commands[0][0].cycle
        self.forward_task = self.forward_pool.submit(self.launch_eager_cycle, commands)

    def _advance_submissions(self):
        """The MP reader is the only owner of the submission queue."""
        while self.forward_queue:
            cycle = next(iter(self.forward_queue))
            task = self.forward_queue[cycle]
            if not task.done():
                return
            task.result()  # Propagate errors even if the producer already recorded B.
            del self.forward_queue[cycle]
        self.forward_task = None

    def start_ordered_cycle(self, commands, graph):
        """Accept one frozen cycle in TP order without joining a busy producer.

        Only a mixed cycle or work behind a busy producer needs a thread hop.
        Host completion and device completion remain separate. Even a
        command queued but not yet run consumes a slot.
        """
        if not self.layout.queue_eager_successor or not commands:
            raise RuntimeError("expected a frozen cycle for the ordered producer")
        self._advance_submissions()
        cycle = commands[0][0].cycle
        if (len(self.forward_queue) >= self.layout.graph_slots
                or (self.forward_queue and cycle <= max(self.forward_queue))):
            raise RuntimeError("out-of-order or excess submission")
        previous = self.forward_task
        if graph and previous is None:
            self.launch_cycle(commands)
            return False

        def issue():
            if previous is not None:
                previous.result()  # Never issue a successor of a failed submission.
            if graph:
                self.launch_cycle(commands)
            else:
                self.launch_eager_cycle(commands)

        self.forward_task = self.forward_pool.submit(issue)
        self.forward_queue[cycle] = self.forward_task
        return True

    def launch_eager_cycle(self, commands):
        """Submit a complete frozen prefill or mixed suffix in TP order.

        Every action retains its own input slot and output references until
        the terminal fence. No intermediate boundary needs host retirement.
        """
        if not self.layout.eager_cycle or not commands or len(commands) > len(self.free_slots):
            raise RuntimeError("insufficient slots for frozen eager cycle")
        final = commands[-1][0]
        start = self.layout.b + 1 - len(commands)
        if (start < 0 or any(a.cycle != final.cycle or a.stage != start + i
                             for i, (a, _) in enumerate(commands))
                or all(u.phase == "decode" for u in final.members)):
            raise ValueError("expected one complete eager suffix")
        for action, tables in commands:
            entered = time.monotonic_ns()
            self.launch(action, tables)
            self.running[action.cycle, action.stage].eager_timing = (entered, time.monotonic_ns())
        if self.cycle_notifier is not None:
            self.cycle_notifier.notify(final.cycle, self.running[final.cycle, final.stage].safe)

    @torch.inference_mode()
    def capture_cycles(self):
        from .cycle_graph import CycleGraph, CycleHandoff, expanded_capacities
        with set_current_vllm_config(self.vllm_config):
            mode = self.layout.cycle_boundary
            if mode != "masked":
                torch.ops.load_library(str(Path(__file__).with_name("edge_cloud_norm_out.so")))
            self.cycles = {}
            self.shape_cycles = {}
            self.expanded_cycles = {}
            self.cycle_serial = 0
            if self.layout.single_graph_upload:
                from .graph_inputs import SingleRow
                self.single_row = SingleRow(self.width, self.dtype)
            if self.layout.cycle_device_handoff:
                # Capture in ring order. A repeated wait outside a capture
                # cannot consume a single external record more than once.
                self.handoff = CycleHandoff(self.compute, torch.npu.Stream(device=self.device),
                                            [torch.npu.ExternalEvent() for _ in range(self.layout.graph_slots)])
                self.next_cycles = {}
                captures = [self.cycles, self.next_cycles]
                if self.layout.third_decode_slot:
                    self.third_cycles = {}
                    captures.append(self.third_cycles)
                for first in range(self.layout.b + 1):
                    for slot, group in enumerate(captures):
                        group[first] = CycleGraph(self, first, gates=self.handoff.links(slot))
                self.handoff.prime()
                return
            for s in range(self.layout.b + 1):
                cap = CycleGraph(self, s, boundary="reserved" if mode == "reserved" else "masked")
                self.cycles[s] = cap
                if mode == "reserved" and len(cap.sizes) > 1 and max(cap.sizes[:-1]) > 1:
                    self.expanded_cycles[s] = CycleGraph(self, s, expanded_capacities(cap.sizes), "reserved")
            for shape in sorted(set(self.layout.cycle_exact_shapes)):
                self.shape_cycles[shape] = CycleGraph(self, len(self.cycles) - len(shape), shape, "exact")
            if self.layout.cycle_lookahead:
                # Separate captures own distinct inputs, pinned staging,
                # graph outputs and tick storage. Weights and per-request KV
                # are shared; both replays execute on the same compute stream.
                self.next_cycles = {s: CycleGraph(self, s) for s in self.cycles}
                if self.layout.third_decode_slot:
                    self.third_cycles = {s: CycleGraph(self, s) for s in self.cycles}

    def _graph_capture(self, serial, first):
        slot = serial % self.layout.graph_slots
        if slot == 0:
            return self.cycles[first]
        if slot == 1:
            return self.next_cycles[first]
        return self.third_cycles[first]

    @torch.inference_mode()
    def launch_cycle(self, commands, *, notify=True):
        from .cycle_graph import fits_reserved
        entered_ns = time.monotonic_ns()
        if self.layout.background_eager and not self.layout.queue_eager_successor:
            self._finish_eager(wait=True)
        first = commands[0][0].stage
        slot = self.cycle_serial % self.layout.graph_slots
        cap = self._graph_capture(self.cycle_serial, first)
        if self.layout.cycle_lookahead and any(
            item.cycle_timing and (item.cycle_timing[3] - 1) % self.layout.graph_slots == slot
            for item in tuple(self.running.values())
        ):
            raise RuntimeError("attempted to overwrite a live graph slot")
        if self.layout.cycle_boundary != "masked":
            counts = tuple(a.rows for a, _ in commands)
            if self.layout.cycle_boundary == "exact":
                cap = self.shape_cycles.get(counts, cap)
            elif not fits_reserved(counts, cap.sizes):
                cap = self.expanded_cycles[first]
        # Upload broadcasts and graph collectives use the same TP communicator.
        # Rank-local H2Ds do not: stage() waits only on the selected inputs.
        if not self.layout.async_cycle:
            self.upload.synchronize()
        preplaced = self.layout.single_graph_upload and self._resolve_preplaced(cap, commands)
        metadata_hit = (self.layout.single_metadata_lookahead and self._take_single_metadata(cap, commands)
                        and preplaced)
        upload_fence_ns = time.monotonic_ns()
        stream = self.prepare_stream if self.layout.cycle_lookahead else self.compute
        with torch.npu.stream(stream):
            before, staged, done = event(), event(), event()
            before.record()
            if metadata_hit:
                cap.input_groups = 0
                cap.output_rows = None
                refs = ()
            else:
                refs = (cap.stage(self, commands, stream, preplaced=True) if preplaced
                        else cap.stage(self, commands, stream))
            staged.record()
            staged_ns = time.monotonic_ns()
        if self.layout.cycle_device_handoff:
            # Only the graph envelope may overlap the preceding replay.
            # In-graph wait/reset precedes every model op and every KV write.
            # The post-graph clock anchor avoids charging a predecessor wait
            # to the next graph's first stage.
            self.compute = self.handoff.advance(self.cycle_serial)
        with torch.npu.stream(self.compute):
            actual_start = staged
            if self.layout.cycle_lookahead:
                self.compute.wait_event(staged)
                actual_start = event()
                actual_start.record()
            cap.graph.replay()
            replay_issued_ns = time.monotonic_ns()
            done.record()
            cap.replays += 1
            self.cycle_serial += 1
            if self.layout.inline_cycle_anchor:
                # Keep both hardware markers per stage. The final graph
                # marker can also anchor the host trace. The end event is
                # still the stream dependency for the entire download.
                anchored = done
            else:
                cap.mark(-1)
                anchored = event()
                anchored.record()
        # The download stream waits on this event. Its own fence protects the
        # CPU read, input lifetimes, ticks and graph storage until retirement.
        if not self.layout.async_cycle:
            anchored.synchronize()
        download_begin_ns = time.monotonic_ns()
        host = None
        with torch.npu.stream(self.download):
            self.download.wait_event(anchored)
            cap.host_ticks.copy_(cap.ticks, non_blocking=True)
            if self.rank == 0:
                n = cap.output_rows[-1] + 1 if cap.output_rows else commands[-1][0].rows
                host = self._to_host(tuple(t[:n] for t in cap.output))
            safe = event()
            safe.record()
        if notify and self.cycle_notifier is not None:
            self.cycle_notifier.notify(commands[-1][0].cycle, safe)
        host_stamps = dict(graph_slot=slot, graph_input_groups=cap.input_groups,
                           single_graph_upload=preplaced,
                           single_metadata_hit=metadata_hit,
                           inline_cycle_anchor=self.layout.inline_cycle_anchor,
                           rank_enter_ns=entered_ns, upload_fence_ns=upload_fence_ns,
                           staged_ns=staged_ns, replay_issued_ns=replay_issued_ns,
                           download_begin_ns=download_begin_ns, download_issued_ns=time.monotonic_ns())
        if self.layout.cycle_device_handoff:
            host_stamps["handoff_lane"] = self.handoff.lane
        for i, (a, _) in enumerate(commands):
            final = a.stage == self.layout.b
            self.running[a.cycle, a.stage] = Running(
                actual_start, actual_start, done, safe if final else done, host if final else None,
                tuple(refs) if final else (), -1, "acl/cycle",
                ((before, staged),) if i == 0 else (), fence=safe,
                cycle_timing=(i, cap.host_ticks, anchored, self.cycle_serial, cap.boundary, cap.sizes, host_stamps),
                output_rows=cap.output_rows if final else None)

    def single_cycle_result(self, commands):
        """Collect an isolated request in its original ordered MP command.

        Only the controller can establish that there is no other active
        session. Each worker still waits for the final local fence and only
        the controller can release KV or publish the result.
        """
        if not self.layout.single_session_result or self.running or len(commands[-1][0].members) != 1:
            raise RuntimeError("single_session_result needs an idle worker and one decode member")
        self.launch_cycle(commands, notify=False)
        if self.layout.single_metadata_lookahead:
            started = time.monotonic_ns()
            predicted = self._prepare_single_metadata(commands)
            elapsed = time.monotonic_ns() - started
        result = self.retire_cycle([(a.cycle, a.stage) for a, _ in commands])
        if self.layout.single_metadata_lookahead:
            result[0].update(single_metadata_prepared=predicted, single_metadata_ns=elapsed)
        if self.cycle_notifier is not None:
            self.cycle_notifier.signal(commands[-1][0].cycle)
        return result

    def _ready(self, key):
        item = self.running[key]
        return (item.fence or item.safe).query()

    def poll(self, keys):
        return [key for key in keys if self._ready(key)]

    def retire_cycle(self, keys):
        # launch_cycle gives every stage the same fence, recorded after the
        # graph timestamps and rank-zero B output have reached host memory.
        self.running[keys[-1]].fence.synchronize()
        if self.layout.reuse_cycle_timing:
            return self._read_graph_group(keys)
        return [self.retire(key) for key in keys]

    def poll_cycle(self, keys):
        """Release a complete cycle once. All earlier stages precede B on one stream."""
        if self.layout.queue_eager_successor:
            self._advance_submissions()
            if keys[-1][0] in self.forward_queue:
                return None
        elif self.layout.background_eager and not self._finish_eager(wait=False):
            # The producer can publish B's running entry before it has
            # registered the completion event. Retire only older work until
            # the entire host command is known to have succeeded.
            if self.forward_cycle == keys[-1][0]:
                return None
        if self.cycle_notifier is not None:
            self.cycle_notifier.check()
        final = keys[-1]
        if final not in self.running or not self._ready(final):
            return None
        if self.layout.reuse_cycle_timing and self.running[final].cycle_timing:
            return self._read_graph_group(keys)
        return [self.retire(key) for key in keys]

    def _read_graph_group(self, keys):
        # The final D2H fence protects all markers. A position in the host
        # array is shared only among the actions of this one frozen replay.
        timing = ReplayTiming.read(self.clock, [self.running[k] for k in keys])
        return [self.retire(k, timing=timing) for k in keys]

    def retire(self, key, *, timing=None):
        item = self.running.pop(key)
        if item.slot >= 0:
            self.free_slots.append(item.slot)
        if item.consumed_boundary is not None:
            self.boundary_free.append(item.consumed_boundary)
        if item.workspace is not None:
            self.decode_free.append(item.workspace)
        if timing is None:
            start_ns = self.clock(item.start)
            duration = item.start.elapsed_time(item.end)
            end_ns = start_ns + round(duration * 1e6)
        else:
            start_ns, end_ns = timing.start_ns, timing.end_ns
            duration = (end_ns - start_ns) / 1e6
        metrics = {}
        if item.eager_timing:
            metrics["eager_enter_ns"], metrics["eager_issued_ns"] = item.eager_timing
        available_ns = end_ns + round(item.end.elapsed_time(item.safe) * 1e6) if item.safe is not item.end else end_ns
        if item.cycle_timing:
            i, ticks, anchored, serial, boundary, sizes, host_stamps = item.cycle_timing
            # The 910B system counter runs at 50 MHz. All adjacent graph
            # deltas use unmodified device counters with either reference.
            if timing is not None:
                ref_tick, ref_ns, bracket = timing.anchor_tick, timing.anchor_ns, timing.uncertainty_ns
            elif anchored is item.end:
                ref_tick = int(ticks[-2, 0])
                ref_ns, bracket = graph_end_anchor(start_ns, end_ns, int(ticks[0, 0]), ref_tick)
            else:
                bracket = round(item.end.elapsed_time(anchored) * 1e6)
                ref_ns = end_ns + bracket // 2
                ref_tick = int(ticks[-1, 0])
            if timing is None:
                a, b = int(ticks[2*i, 0]), int(ticks[2*i+1, 0])
            else:
                a, b = timing.stamps[2*i:2*i+2]
            s, e = ref_ns + (a-ref_tick)*20, ref_ns + (b-ref_tick)*20
            if not (0 < a < b <= ref_tick and start_ns-bracket-200000 <= s <= e <= end_ns+bracket+200000):
                raise RuntimeError(f"ACL device stamps outside replay: {a}, {b}, {ref_tick}, {s-start_ns}, {e-end_ns}")
            # Counter deltas between adjacent launches on the same rank are
            # independent of host/device clock skew and floating event times.
            metrics.update(tick_start=a, tick_end=b, tick_anchor=ref_tick,
                           cycle_boundary=boundary, physical_rows=sizes[i],
                           graph_serial=serial, graph_stage_index=i, replay_start_ns=start_ns,
                           replay_end_ns=end_ns, marker_error_ns=bracket//2)
            if i == 0:
                metrics.update(host_stamps)
                metrics["shared_cycle_timing"] = timing is not None
                metrics["worker_cpu_ns"] = time.process_time_ns()
                if getattr(self, "reader_wait", None) is not None:
                    metrics["mp_idle_calls"] = self.reader_wait.calls
                    metrics["mp_idle_ns"] = self.reader_wait.elapsed_ns
                    if self.layout.burst_rpc_reader:
                        metrics["mp_bursts"] = self.reader_wait.bursts
                        metrics["mp_burst_ns"] = self.reader_wait.burst_ns
                metrics.update(stage_device_start_ns=self.clock(item.graph_copies[0][0]),
                               stage_device_end_ns=self.clock(item.graph_copies[0][1]))
            start_ns, end_ns, duration = s, e, (e-s)/1e6
            if item.safe is item.end:
                available_ns = end_ns
        if item.ahead_timing:
            host_ns, first, last = item.ahead_timing
            metrics["ahead_submit_ns"] = host_ns
            # A producer may retire before its independent preparation stream finishes.
            # Read device timing only if complete, without synchronizing the hot path.
            if last.query():
                metrics["ahead_start_ns"] = self.clock(first)
                metrics["ahead_end_ns"] = self.clock(last)
        if item.preparation:
            metrics["inherited_prepared"] = item.inherited_prepared
            metrics["skipped_pack_rows"] = item.skipped_rows
            metrics["peak_allocated_bytes"] = torch.npu.max_memory_allocated(self.device)
            begin, rows, issued, first, last = item.preparation
            metrics.update(rows_cpu_ns=rows-begin, metadata_submit_ns=issued-rows,
                           prepare_stream_ms=first.elapsed_time(last))
        frames = None
        if item.host is not None:
            begin = time.monotonic_ns()
            if self.shared_output is not None and (not item.cycle_timing or self.layout.shared_decode_output):
                if item.output_rows is not None:
                    raise RuntimeError("shared output requires contiguous result rows")
                # D2H completed before retirement. Only rank zero has host
                # outputs. The controller consumes them before retiring the
                # next B, even with an independent graph already in flight.
                metrics["shared_output_bytes"] = publish(self.shared_output, item.host.view(torch.uint8).numpy())
            else:
                frames = self.frames(item.host[:, item.output_rows] if item.output_rows else item.host)
            metrics["frame_pack_ns"] = time.monotonic_ns() - begin
        return {
            **metrics, "s_ns": start_ns, "e_ns": end_ns,
            "f_ns": available_ns,
            "npu_ms": duration,
            "layout_ms": item.start.elapsed_time(item.packed) if timing is None else timing.layout_ms,
            "graph_staging_ms": sum(a.elapsed_time(b) for a, b in item.graph_copies),
            "clock_error_ns": self.timer.error_ns, "mode": item.mode,
            "frames": frames,
        }

    def _edge_units(self, items):
        units = tuple(item[0] for item in items)
        if (not units or len(units) > self.layout.sequences[-1]
                or sum(u.count for u in units) > self.layout.batch_token_limit(-1, units)):
            raise ValueError("edge batch exceeds the configured sequence or token capacity")
        if len({u.request for u in units}) != len(units):
            raise ValueError("edge batch contains multiple steps of a session")
        return units

    @torch.inference_mode()
    def edge_replay(self, entry, size, items):
        torch.npu.set_device(self.device)
        self._refresh_clock()
        with torch.npu.stream(self.compute):
            return self.edge_graphs[entry, size].replay(self, items)

    @torch.inference_mode()
    def edge_linked_step(self, unit, successor, frames, tables):
        """Consume the real greedy sample locally in an already reserved page."""
        if (not self.layout.edge_linked_decode or unit.phase != "decode" or unit.end % self.layout.block_size == 0
                or successor != Work(unit.request, unit.step + 1, unit.entry, unit.end, 1, "decode", True)
                or successor.end > self.layout.max_model_len):
            raise ValueError("invalid linked edge step")
        torch.npu.set_device(self.device)
        self._refresh_clock()
        with torch.npu.stream(self.compute):
            tail = self.edge_graphs[None, 1]
            prefix = self.edge_graphs[unit.entry, 1]
            last = self.layout.b + 1
            if self.layout.edge_submit_successor:
                # The prefix consumes the sampled ID through a stream-ordered
                # D2D copy. Neither graph slot nor its pinned host mirror is
                # touched by another request while this command is running.
                a = tail.enqueue(self, ((unit, frames, tables[last], 0.0, 0),))
                handoff_ns = time.monotonic_ns()
                try:
                    b = prefix.enqueue(self, ((successor, (), tables),), device_token=tail.output)
                    submitted_ns = time.monotonic_ns()
                finally:
                    self.compute.synchronize()
                ready_ns = time.monotonic_ns()
                tokens, tail_trace = tail.collect(self, a)
                pairs, prefix_trace = prefix.collect(self, b)
                tail_trace.update(host_result_ns=ready_ns, linked_host_handoff_ns=handoff_ns)
                prefix_trace.update(linked_submit_ns=submitted_ns, linked_host_handoff_ns=handoff_ns)
                return tokens[0], pairs[0], handoff_ns, tail_trace, prefix_trace
            tokens, tail_trace = tail.replay(self, ((unit, frames, tables[last], 0.0, 0),))
            sampled_ns = time.monotonic_ns()
            # One owner holds both slots for the whole RPC. The cloned
            # prefix ID is read from the tail graph on this NPU, while the
            # materialized CPU token is still returned to the caller.
            pairs, prefix_trace = prefix.replay(self, ((successor, (tokens[0],), tables),),
                                               device_token=tail.output)
        return tokens[0], pairs[0], sampled_ns, tail_trace, prefix_trace

    def _prefix_host(self, units, ids, tables):
        torch.npu.set_device(self.device)
        with torch.npu.stream(self.compute), set_current_vllm_config(self.vllm_config):
            tokens = torch.tensor(ids, dtype=torch.long, device=self.device)
            hidden = residual = None
            for stage in range(-1, units[0].entry):
                batch = self.attn[stage].prepare(self._rows(units, tuple(t[stage] for t in tables)))
                if hidden is None:
                    with self.attn[stage].context(batch):
                        hidden = self.model.embed_input_ids(tokens)
                hidden, residual = self.attn[stage].forward(self.model, batch, hidden, residual)
            # TP projections return replicated hidden states. Only rank zero
            # exports the two boundary frames to the edge service.
            host = self._to_host((hidden, residual)) if self.rank == 0 else None
            self.compute.synchronize()
        return host

    @torch.inference_mode()
    def edge_prefix(self, unit: Work, ids, tables):
        host = self._prefix_host((unit,), ids, (tables,))
        return self.frames(host) if host is not None else None

    @torch.inference_mode()
    def edge_prefix_batch(self, items):
        units = self._edge_units(items)
        if any(u.entry != units[0].entry or len(ids) != u.count for u, ids, _ in items):
            raise ValueError("packed prefixes require one cut and matching token rows")
        tokens = [token for _, ids, _ in items for token in ids]
        host = self._prefix_host(units, tokens, tuple(table for _, _, table in items))
        if host is None:
            return None
        return [self.frames(part) for part in host.split([u.count for u in units], dim=1)]

    def _sample_row(self, logits, request, temperature, seed):
        if temperature == 0:
            return logits.argmax(dim=-1)
        if seed is not None and request not in self.generators:
            self.generators[request] = torch.Generator(device=self.device).manual_seed(seed)
        probs = (logits.float() / temperature).softmax(dim=-1)
        noise = torch.empty_like(probs).exponential_(generator=self.generators.get(request))
        return probs.div_(noise).argmax(dim=-1)

    @torch.inference_mode()
    def edge_tail(self, unit: Work, frames, table, temperature, seed, return_logits=False):
        torch.npu.set_device(self.device)
        stage = self.layout.b + 1
        with torch.npu.stream(self.compute), set_current_vllm_config(self.vllm_config):
            hidden, residual = (self._from_wire(f, unit.count) for f in frames)
            batch = self.attn[stage].prepare(self._rows((unit,), (table,)))
            hidden, residual = self.attn[stage].forward(self.model, batch, hidden, residual)
            if not unit.emit:
                self.compute.synchronize()
                return None
            with self.attn[stage].context(batch):
                logits = self.model.last_logits(hidden[-1:], residual[-1:])
            if self.rank != 0:
                self.compute.synchronize()
                return None
            assert logits is not None
            token = self._sample_row(logits, unit.request, temperature, seed).item()
            return (token, logits.float().cpu().tolist()) if return_logits else token

    @torch.inference_mode()
    def edge_tail_batch(self, items, return_logits=False):
        units = self._edge_units(items)
        for unit, frames, _, _, _ in items:
            check_frames(frames, unit.count, self.width, self.dtype.itemsize)
        stage = self.layout.b + 1
        rows = self._rows(units, tuple(table for _, _, table, _, _ in items))
        emitting = [i for i, unit in enumerate(units) if unit.emit]
        results = [None] * len(units)
        torch.npu.set_device(self.device)
        with torch.npu.stream(self.compute), set_current_vllm_config(self.vllm_config):
            hidden, residual = (self._from_wire(b"".join(item[1][j] for item in items), rows.offsets[-1])
                                for j in range(2))
            batch = self.attn[stage].prepare(rows)
            hidden, residual = self.attn[stage].forward(self.model, batch, hidden, residual)
            if not emitting:
                self.compute.synchronize()
                return results
            last_rows = torch.tensor([rows.offsets[i + 1] - 1 for i in emitting], device=self.device)
            with self.attn[stage].context(batch):
                logits = self.model.last_logits(hidden.index_select(0, last_rows), residual.index_select(0, last_rows))
            if self.rank != 0:
                self.compute.synchronize()
                return None
            assert logits is not None
            if all(items[i][3] == 0 for i in emitting):
                sampled = logits.argmax(dim=-1)
            else:
                sampled = torch.stack([self._sample_row(row, units[i].request, items[i][3], items[i][4])
                                       for row, i in zip(logits, emitting, strict=True)])
            tokens = sampled.cpu().tolist()
            values = logits.float().cpu().tolist() if return_logits else None
            for row, i in enumerate(emitting):
                results[i] = (tokens[row], [values[row]]) if return_logits else tokens[row]
        return results
