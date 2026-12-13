# SPDX-License-Identifier: Apache-2.0
"""Packed TND attention and layer-local paged KV on Ascend A2/A3."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from vllm.forward_context import get_forward_context

from vllm_ascend.ascend_forward_context import set_ascend_forward_context
from vllm_ascend.attention.attention_mask import AttentionMaskBuilder
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionState, AscendMetadata
from vllm_ascend.ops.rotary_embedding import update_cos_sin

from .pages import BatchRows


@dataclass
class DeviceBatch:
    positions: torch.Tensor
    tables: torch.Tensor
    slots: torch.Tensor
    metadata: dict
    layer_slots: dict


class DecodeWorkspace:
    """Exclusive to one outstanding action until its completion event retires."""

    def __init__(self, layout, device):
        capacity = min(layout.sequences[-1], layout.decode_limits[-1])
        self.host = []
        self.device = []
        self.arrays = []
        for shape, dtype in (((capacity,), torch.int64), ((capacity, layout.pages_per_full_context), torch.int32),
                             ((capacity,), torch.int32)):
            host = torch.empty(shape, dtype=dtype, pin_memory=True)
            self.host.append(host)
            self.arrays.append(host.numpy())
            self.device.append(torch.empty(shape, dtype=dtype, device=device))
        self.offsets = torch.arange(capacity + 1, dtype=torch.int32, device=device)
        self.ends = list(range(1, capacity + 1))
        self.lengths = torch.empty(capacity, dtype=torch.int32, pin_memory=True)
        self.length_array = self.lengths.numpy()

    def fill(self, rows, begin):
        if not rows.positions:
            return
        extent = slice(begin, begin + len(rows.positions))
        for values, array, device, host in zip((rows.positions, rows.tables, rows.slots),
                                               self.arrays, self.device, self.host, strict=True):
            array[extent] = values
            device[extent].copy_(host[extent], non_blocking=True)
        self.length_array[extent] = rows.seq_lens

    def batch(self, attention, members):
        n = len(members)
        positions, tables, slots = (tensor[:n] for tensor in self.device)
        return attention.device_batch(positions, tables, slots, self.offsets[:n + 1], self.lengths[:n],
                                      [member.end for member in members], self.ends[:n], 1)


class SegmentAttention:
    def __init__(self, cfg, model, layout, stage, device, mask):
        self.cfg, self.device, self.stage = cfg, device, stage
        self.mask = mask
        lo, hi = model.ranges[stage]
        self.names = [f"model.layers.{i}.self_attn.attn" for i in range(lo, hi)]
        shape = AscendAttentionBackend.get_kv_cache_shape(
            layout.blocks, layout.block_size,
            cfg.model_config.get_num_kv_heads(cfg.parallel_config),
            cfg.model_config.get_head_size(),
        )
        for name in self.names:
            layer = cfg.compilation_config.static_forward_context[name]
            layer.kv_cache = torch.zeros(shape, dtype=cfg.model_config.dtype, device=device)

    def prepare(self, rows: BatchRows) -> DeviceBatch:
        def upload(values, dtype):
            return torch.tensor(values, dtype=dtype, device="cpu", pin_memory=True).to(
                self.device, non_blocking=True
            )

        offsets = upload(rows.offsets, torch.int32)
        positions = upload(rows.positions, torch.int64)
        tables = upload(rows.tables, torch.int32)
        slots = upload(rows.slots, torch.int32)
        lengths = torch.tensor(rows.seq_lens, dtype=torch.int32, device="cpu", pin_memory=True)
        qlens = [b - a for a, b in zip(rows.offsets, rows.offsets[1:])]
        return self.device_batch(positions, tables, slots, offsets, lengths,
                                 list(rows.seq_lens), list(rows.offsets[1:]), max(qlens))

    def device_batch(self, positions, tables, slots, offsets, lengths, seq_lens, ends, max_query):
        # ChunkedPrefill selects paged FIA for both ragged chunks and decode rows.
        # The host length lists are part of the tiling contract of this kernel.
        meta = AscendMetadata(
            attn_mask=self.mask, attn_state=AscendAttentionState.ChunkedPrefill,
            num_actual_tokens=positions.numel(), num_actual_tokens_pcp_padded=positions.numel(),
            num_prefills=len(seq_lens), seq_lens=lengths, seq_lens_cpu=lengths,
            seq_lens_list=seq_lens, actual_seq_lengths_q=ends,
            query_start_loc=offsets, max_query_len=max_query, block_tables=tables, slot_mapping=slots,
            model_runner_type="generate",
        )
        return DeviceBatch(positions, tables, slots, dict.fromkeys(self.names, meta),
                           dict.fromkeys(self.names, slots))

    @contextmanager
    def context(self, batch):
        n = batch.positions.numel()
        with set_ascend_forward_context(batch.metadata, self.cfg, num_tokens=n, num_actual_tokens=n):
            ctx = get_forward_context()
            ctx.slot_mapping = batch.layer_slots
            # vLLM's fast MoE cold start consumes a model-wide list from index
            # zero in every new forward context. A suffix (or the edge tail)
            # can begin at any owned layer. Use each operator's registered
            # checkpoint name, without changing the shared compilation config.
            ctx.all_moe_layers = None
            yield

    def forward_out(self, model, batch, hidden, residual, target):
        with self.context(batch):
            update_cos_sin(batch.positions)
            return model.forward_segment_out(self.stage, batch.positions, hidden, residual, target)

    def forward(self, model, batch, hidden, residual):
        with self.context(batch):
            update_cos_sin(batch.positions)
            return model.forward_segment(self.stage, batch.positions, hidden, residual)


def causal_mask(cfg, device):
    return AttentionMaskBuilder(device).get_attention_mask(True, cfg.model_config)
