# Modified for Qwen4 TP2 on Ascend 310P (community fork).
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#
import torch
import torch_npu

from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter


class AscendGroupedTopKRouter310(AscendGroupedTopKRouter):
    """310P router with chunked softmax top-k routing."""

    MAX_TOKENS_PER_GATING_CALL = 1024

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.scoring_func != "softmax" or self.use_grouped_topk or self.e_score_correction_bias is not None:
            return super()._compute_routing(
                hidden_states=hidden_states,
                router_logits=router_logits,
                indices_type=indices_type,
                input_ids=input_ids,
            )

        # Fallback gate paths may still produce FP32 logits.
        # npu_moe_gating_top_k_softmax requires FP16 ND input. This adjusts
        # dtype only; the default FP16 gate path needs no dtype conversion.
        router_logits = router_logits.to(torch.float16)

        if (not torch.compiler.is_compiling() and self.top_k==8 and router_logits.shape[1]==256
                and 1024<=router_logits.shape[0]<=4096 and router_logits.shape[0]%256==0):
            topk_weights,topk_ids=router_logits.float().softmax(-1).half().topk(8,dim=-1)
            topk_ids=topk_ids.int()
        elif router_logits.shape[0] > self.MAX_TOKENS_PER_GATING_CALL:
            topk_results = [
                _qwen4_top8(router_logits_chunk, k=self.top_k)
                for router_logits_chunk in router_logits.split(self.MAX_TOKENS_PER_GATING_CALL, dim=0)
            ]
            topk_weights = torch.cat([result[0] for result in topk_results], dim=0)
            topk_ids = torch.cat([result[1] for result in topk_results], dim=0)
        else:
            topk_weights, topk_ids, _ = _qwen4_top8(router_logits, k=self.top_k)

        topk_weights = self._renormalize_topk_weights(topk_weights)
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_weights, topk_ids.to(torch.int32)


def _qwen4_top8(logits, *, k):
    # 310P3 Qwen4 TP2: the native kernel occasionally corrupts unaligned
    # tail rows. Let it process full tiles, then discard the extra results
    # before renormalization, routing or expert dispatch. Caller chunks at 1024.
    n=logits.shape[0]
    if (k!=8 or logits.ndim!=2 or logits.shape[1]!=256 or logits.dtype!=torch.float16
            or n<=1 or n%32==0):
        return torch_npu.npu_moe_gating_top_k_softmax(logits,k=k)
    if n==2:
        # The router only consumes probabilities and expert IDs. Never use
        # the single-row source-row indices to dispatch the second token.
        a,b=[torch_npu.npu_moe_gating_top_k_softmax(logits[i:i+1],k=8) for i in range(2)]
        return torch.cat((a[0],b[0])),torch.cat((a[1],b[1])),None
    full=torch.cat((logits,logits.new_zeros((-n%32,256))),dim=0)
    p,ids,unused=torch_npu.npu_moe_gating_top_k_softmax(full,k=k)
    return p[:n],ids[:n],unused[:n]
