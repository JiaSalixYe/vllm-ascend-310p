# SPDX-License-Identifier: Apache-2.0
# Modified for Qwen4 EP routing of both W8A8 target and floating-point MTP experts.
# Copyright (c) 2024; NVIDIA CORPORATION. All rights reserved.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
# Copyright 2023 DeepSeek-AI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import torch
import torch_npu

from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import MoEAllGatherCombineMetadata, MoETokenDispatchInput
from vllm_ascend.ops.fused_moe.token_dispatcher import MoETokenDispatchOutput, TokenDispatcherWithAllGather


def _local_expert_routes(weights, ids, expert_map):
    """Use a fixed number of slots without sending global IDs to a local GMM."""
    local = expert_map.index_select(0, ids.flatten().long()).view_as(ids)
    remote = local < 0
    # Routing on 310P expects an expert count matching the local group list.
    # Reserve remote slots on an already selected expert (or 0 on an idle
    # rank). Their scores stay zero. All shapes remain static on the NPU.
    filler = local.amax(dim=-1, keepdim=True).clamp_min(0)
    return weights.masked_fill(remote, 0), torch.where(remote, filler, local).to(torch.int32)


class TokenDispatcherWithAllGather310(TokenDispatcherWithAllGather):
    uses_local_expert_ids = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def token_dispatch(
        self,
        token_dispatch_input: MoETokenDispatchInput,
    ):
        hidden_states = token_dispatch_input.hidden_states
        topk_weights = token_dispatch_input.topk_weights
        topk_ids = token_dispatch_input.topk_ids
        expert_map = token_dispatch_input.routing.expert_map
        apply_router_weight_on_input = token_dispatch_input.routing.apply_router_weight_on_input
        restore_shape = hidden_states.shape

        num_tokens = hidden_states.shape[:-1].numel()
        if apply_router_weight_on_input:
            assert topk_weights.dim() == 2, "`topk_weights` should be in shape (num_tokens, topk)"
            _, topk = topk_weights.shape
            assert topk == 1, "Only support topk=1 when `apply_router_weight_on_input` is True"
            hidden_states = hidden_states * topk_weights.to(hidden_states.dtype)
        if expert_map is not None:
            # Both quantization methods reach this boundary. The draft can
            # use floating-point experts even with a W8A8 target. Routing
            # global IDs into a local expert list can fault on 310P.
            if (apply_router_weight_on_input or self.num_experts_local <= 0
                    or self.num_experts % self.num_experts_local
                    or expert_map.shape != (self.num_experts,)
                    or topk_weights.shape != topk_ids.shape or topk_ids.shape != (num_tokens, self.top_k)
                    or expert_map.device != topk_ids.device or topk_weights.device != topk_ids.device
                    or hidden_states.device != topk_ids.device):
                raise ValueError("Qwen4 EP requires an even expert map on the routing device")
            topk_weights, topk_ids = _local_expert_routes(topk_weights, topk_ids, expert_map)
        elif self.num_experts_local != self.num_experts:
            raise ValueError("A sharded expert list requires a global-to-local expert map")

        assert hidden_states.shape[-1] % 16 == 0, (
            f"The last dim of hidden_states {hidden_states.shape[-1]} should be aligned with 16."
        )
        sorted_hidden_states, expanded_row_idx, expert_tokens, _ = torch_npu.npu_moe_init_routing_v2(
            hidden_states,
            topk_ids,
            active_num=num_tokens * self.top_k,
            expert_num=self.num_experts_local,
            # The grouped projections consume cumulative row offsets.
            # With the flag omitted the pinned Meta kernel returns a scalar.
            expert_tokens_num_type=0,
            expert_tokens_num_flag=True,
            drop_pad_mode=0,
            active_expert_range=[0, self.num_experts_local],
            quant_mode=-1,
            row_idx_type=0,
        )
        if expert_tokens.shape != (self.num_experts_local,):
            raise RuntimeError("310P EP routing must return one cumulative offset per local expert")
        expert_tokens = expert_tokens.to(torch.int64)
        group_list_type = 0  # `cumsum` mode

        return MoETokenDispatchOutput(
            hidden_states=sorted_hidden_states,
            group_list=expert_tokens,
            group_list_type=group_list_type,
            combine_metadata=MoEAllGatherCombineMetadata(
                topk_weights=topk_weights,
                expanded_row_idx=expanded_row_idx,
                restore_shape=restore_shape,
            ),
        )
