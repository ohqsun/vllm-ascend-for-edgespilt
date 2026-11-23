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
        # ChunkedPrefill selects paged FIA for both ragged chunks and decode rows.
        # The host length lists are part of the tiling contract of this kernel.
        meta = AscendMetadata(
            attn_mask=self.mask, attn_state=AscendAttentionState.ChunkedPrefill,
            num_actual_tokens=len(rows.positions), num_actual_tokens_pcp_padded=len(rows.positions),
            num_prefills=len(qlens), seq_lens=lengths, seq_lens_cpu=lengths,
            seq_lens_list=list(rows.seq_lens), actual_seq_lengths_q=list(rows.offsets[1:]),
            query_start_loc=offsets, max_query_len=max(qlens), block_tables=tables, slot_mapping=slots,
            model_runner_type="generate",
        )
        return DeviceBatch(positions, tables, slots, dict.fromkeys(self.names, meta),
                           dict.fromkeys(self.names, slots))

    @contextmanager
    def context(self, batch):
        n = batch.positions.numel()
        with set_ascend_forward_context(batch.metadata, self.cfg, num_tokens=n, num_actual_tokens=n):
            get_forward_context().slot_mapping = batch.layer_slots
            yield

    def forward(self, model, batch, hidden, residual):
        with self.context(batch):
            update_cos_sin(batch.positions)
            return model.forward_segment(self.stage, batch.positions, hidden, residual)


def causal_mask(cfg, device):
    return AttentionMaskBuilder(device).get_attention_mask(True, cfg.model_config)
