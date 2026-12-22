"""
alignment.py -- the cross-modal alignment module (our proposed contribution).

IDEA IN ONE SENTENCE
--------------------
Turn each X-ray study into one vector v and its report into one vector t,
then train so that v is closest to ITS OWN report's t and far from the
other reports in the batch (a "matching game", called contrastive learning).

MATH
----
v_i = normalize( g_img( mean of visual tokens of study i ) )
t_j = normalize( g_txt( masked mean of GPT-2 hidden states of report j ) )
s_ij = (v_i . t_j) / tau            (cosine similarity divided by temperature)

Standard CLIP/InfoNCE loss uses "one correct answer per row" (target = i).
IU X-Ray, however, has many IDENTICAL normal reports. If studies i and j
have the exact same report text, punishing the model for matching i with
report j would be wrong (a "false negative"). We therefore use
DUPLICATE-AWARE soft targets:

    y_ij = 1[report_i == report_j] / (number of k with report_k == report_i)

    L_align = 1/2 * [ CE(softmax_row(S), Y) + CE(softmax_row(S^T), Y^T) ]

The full training objective is  L = L_CE + lambda * L_align   (see model.py).

WHERE THE TEXT VECTOR COMES FROM
--------------------------------
We run the GPT-2 decoder a second time on the report WITHOUT giving it the
image (its cross-attention layers are skipped when no image is supplied).
So t_j is a pure-text representation, and the loss forces the decoder's
own language space and the image space to agree -- that is the alignment.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def duplicate_aware_targets(reports, device):
    n = len(reports)
    same = torch.zeros((n, n), device=device)
    for i in range(n):
        for j in range(n):
            if reports[i] == reports[j]:
                same[i, j] = 1.0
    return same / same.sum(dim=1, keepdim=True)


class ContrastiveAligner(nn.Module):
    def __init__(self, img_dim: int, txt_dim: int, dim: int = 256, init_temp: float = 0.07):
        super().__init__()
        self.img_head = nn.Sequential(nn.Linear(img_dim, img_dim), nn.GELU(), nn.Linear(img_dim, dim))
        self.txt_head = nn.Sequential(nn.Linear(txt_dim, txt_dim), nn.GELU(), nn.Linear(txt_dim, dim))
        # learnable temperature, stored as log(1/tau) like CLIP
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temp)))

    def embed(self, vis_tokens, txt_hidden, txt_mask):
        v = vis_tokens.float().mean(dim=1)
        m = txt_mask.unsqueeze(-1).float()
        t = (txt_hidden.float() * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return F.normalize(self.img_head(v), dim=-1), F.normalize(self.txt_head(t), dim=-1)

    def forward(self, vis_tokens, txt_hidden, txt_mask, reports):
        # computed in float32 for numerical stability under mixed precision
        with torch.autocast(device_type=vis_tokens.device.type, enabled=False):
            v, t = self.embed(vis_tokens, txt_hidden, txt_mask)
            scale = self.logit_scale.exp().clamp(max=100.0)
            logits = scale * v @ t.t()
            y = duplicate_aware_targets(reports, logits.device)
            loss_i2t = -(y * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
            loss_t2i = -(y.t() * F.log_softmax(logits.t(), dim=1)).sum(dim=1).mean()
        return 0.5 * (loss_i2t + loss_t2i)
