# SPDX-License-Identifier: Apache-2.0
# Modified for Qwen4 TP2 on Ascend 310P (community fork).
"""Both K=1 rows share a gather. Hide second-row closes from the first query."""
import math
import torch


def scores(q,cache,rows):
    keys=cache.index_select(0,rows).squeeze(1)
    scaled=q.flatten(0,1)*(1/math.sqrt(q.shape[-1]))
    return (scaled @ keys.T).float().view(q.shape[0],4,-1).relu().sum(1)


def choose(values,visible,budget=2048):
    cols=torch.arange(values.shape[-1],device=values.device)
    masked=values.masked_fill(cols>=visible[:,None],float('-inf'))
    # Keep the original per-row TopK order, including exact ties.
    k=budget//4
    return [torch.where(visible[i:i+1]<=k,cols[:k],masked[i].topk(k,sorted=False).indices)
            for i in range(values.shape[0])]
