# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""A role-local view of Qwen3 with the original checkpoint parameter names."""

from collections.abc import Sequence

import torch
from torch import nn

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.models.qwen2 import Qwen2Model
from vllm.model_executor.models.qwen3 import Qwen3DecoderLayer, Qwen3ForCausalLM
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.utils.torch_utils import set_default_torch_dtype

from .protocol import Layout


def local_stages(layout: Layout, entries: Sequence[int] | None) -> tuple[int, ...]:
    if entries is None:
        return tuple(range(layout.b + 1))
    if not entries or min(entries) < 0 or max(entries) > layout.b:
        raise ValueError("edge entries must refer to configured cuts")
    return (*range(-1, max(entries)), layout.b + 1)


class OwnedBackbone(nn.Module):
    """Keep checkpoint layer indices and let the vLLM loader skip absent weights."""

    def __init__(self, cfg, owned, edge):
        super().__init__()
        hf = cfg.model_config.hf_text_config
        self.embed_tokens = (VocabParallelEmbedding(hf.vocab_size, hf.hidden_size,
                                                     prefix="model.embed_tokens")
                             if edge else PPMissingLayer())
        self.layers = nn.ModuleList([
            Qwen3DecoderLayer(hf, cfg.cache_config, prefix=f"model.layers.{i}")
            if i in owned else PPMissingLayer() for i in range(hf.num_hidden_layers)
        ])
        self.norm = RMSNorm(hf.hidden_size, eps=hf.rms_norm_eps) if edge else PPMissingLayer()

    load_weights = Qwen2Model.load_weights

    def embed_input_ids(self, input_ids):
        return self.embed_tokens(input_ids)


class PartitionedQwen3(Qwen3ForCausalLM):
    """Reuse Qwen's packed weight loader and TP linears, including tied weights."""

    def __init__(self, config: VllmConfig, layout: Layout, stages: tuple[int, ...]):
        nn.Module.__init__(self)
        self.config = hf = config.model_config.hf_text_config
        if hf.model_type != "qwen3" or config.model_config.quantization is not None:
            raise ValueError("edge-cloud requires a dense, unquantized Qwen3 checkpoint")
        self.vllm_config = config
        self.quant_config = config.quant_config
        self.ranges = {s: layout.layers(s, hf.num_hidden_layers) for s in stages}
        edge = -1 in stages
        owned = frozenset(i for lo, hi in self.ranges.values() for i in range(lo, hi))
        self.model = OwnedBackbone(config, owned, edge)
        self.lm_head: nn.Module
        if edge:
            self.lm_head = self.model.embed_tokens if hf.tie_word_embeddings else (
                ParallelLMHead(hf.vocab_size, hf.hidden_size, prefix="lm_head")
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(hf.vocab_size)

    def forward_segment(
        self, stage: int, positions: torch.Tensor, hidden: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lo, hi = self.ranges[stage]
        for index in range(lo, hi):
            hidden, residual = self.model.layers[index](positions, hidden, residual)
        assert residual is not None
        return hidden, residual

    def forward_segment_out(self, stage, positions, hidden, residual, target):
        """Dense Qwen3 eager decode, with both boundary outputs written into the reserved rows."""
        from vllm.distributed import get_tp_group
        from vllm_ascend.utils import enable_custom_op

        lo, hi = self.ranges[stage]
        for idx in range(lo, hi - 1):
            hidden, residual = self.model.layers[idx](positions, hidden, residual)
        layer = self.model.layers[hi - 1]
        hidden, residual = layer.input_layernorm(hidden, residual)
        hidden = layer.self_attn(positions=positions, hidden_states=hidden)
        norm = layer.post_attention_layernorm
        proj = layer.mlp.down_proj
        if norm.bias is not None or proj.bias is not None or not proj.input_is_parallel:
            raise ValueError("direct boundary requires dense bias-free row-parallel Qwen3")
        hidden = torch.ops.edge_cloud_boundary.norm_into(
            hidden, residual, norm.weight, norm.variance_epsilon, enable_custom_op(), target[1])
        gates, _ = layer.mlp.gate_up_proj(hidden)
        local = layer.mlp.act_fn(gates)
        torch.mm(local, proj.weight.t(), out=target[0])
        group = get_tp_group()
        if group.world_size > 1:
            torch.distributed.all_reduce(target[0], group=group.device_group)
        return target[0], target[1]

    def last_logits(self, hidden: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        normed, _ = self.model.norm(hidden, residual)
        logits = self.compute_logits(normed)
        assert logits is not None
        return logits


def load_partition(
    config: VllmConfig, layout: Layout, stages: tuple[int, ...], device: torch.device
) -> PartitionedQwen3:
    with set_current_vllm_config(config), set_default_torch_dtype(config.model_config.dtype):
        with device:
            model = PartitionedQwen3(config, layout, stages)
        get_model_loader(config.load_config).load_weights(model, config.model_config)
        process_weights_after_loading(model, config.model_config, device)
    return model.eval()
