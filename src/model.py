"""
model.py -- image encoder + projection + GPT-2 decoder with cross-attention.

DATA FLOW (shapes for batch size B, V views, Swin-Tiny)
-------------------------------------------------------
images            [B, V, 3, 224, 224]
  -> encoder      [B*V, 49, 768]    Swin-T: 7x7 grid of patch features
                                     (ResNet-50: 7x7 grid of 2048-d features)
  -> projection   [B*V, 49, 768]    Linear + LayerNorm into GPT-2's 768-d space
  -> + view embed [B, V*49, 768]    tells the decoder which view a token came from
  -> GPT-2 cross-attention: every text position attends to all V*49 image tokens
       Attention(Q,K,V) = softmax(Q K^T / sqrt(d)) V,  Q from text, K,V from image
  -> next-token probabilities -> report

LOSS
----
L = L_CE + lambda * L_align
  L_CE    : cross-entropy of predicting each next word of the true report
  L_align : duplicate-aware contrastive alignment (alignment.py), only if lambda > 0
"""
import timm
import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel

from alignment import ContrastiveAligner

ENCODERS = {
    "swin": "swin_tiny_patch4_window7_224",
    "resnet50": "resnet50",
}


class VisualEncoder(nn.Module):
    """Pretrained CNN/Transformer that returns a sequence of patch features."""

    def __init__(self, name: str, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(ENCODERS.get(name, name), pretrained=pretrained,
                                          num_classes=0, global_pool="")
        self.num_features = self.backbone.num_features
        self.grid = None  # (h, w) of the last forward pass, used by explain.py

    def to_tokens(self, f):
        if f.dim() == 4:
            if f.shape[1] == self.num_features:      # NCHW (ResNet)
                self.grid = (f.shape[2], f.shape[3])
                return f.flatten(2).transpose(1, 2)
            self.grid = (f.shape[1], f.shape[2])     # NHWC (timm Swin)
            return f.flatten(1, 2)
        return f                                     # already [N, L, C]

    def forward(self, x):
        return self.to_tokens(self.backbone.forward_features(x))


class ReportGenerator(nn.Module):
    def __init__(self, encoder="swin", decoder="distilgpt2", n_views=2,
                 use_alignment=True, align_dim=256, pretrained=True):
        super().__init__()
        self.encoder = VisualEncoder(encoder, pretrained=pretrained)
        # add_cross_attention=True inserts a new (randomly initialised)
        # cross-attention layer into every GPT-2 block.
        self.decoder = GPT2LMHeadModel.from_pretrained(
            decoder, add_cross_attention=True, attn_implementation="eager")
        d = self.decoder.config.n_embd
        self.proj = nn.Sequential(nn.Linear(self.encoder.num_features, d), nn.LayerNorm(d))
        self.view_embed = nn.Parameter(torch.randn(n_views, d) * 0.02)
        self.n_views = n_views
        self.aligner = ContrastiveAligner(d, d, align_dim) if use_alignment else None

    # ---------------- image side ----------------
    def project(self, tokens, B, V):
        f = self.proj(tokens)                       # [B*V, L, d]
        L, d = f.shape[1], f.shape[2]
        f = f.view(B, V, L, d) + self.view_embed[:V, None, :]
        return f.reshape(B, V * L, d)

    def encode_images(self, images):
        B, V = images.shape[:2]
        return self.project(self.encoder(images.flatten(0, 1)), B, V)

    # ---------------- training ----------------
    def forward(self, images, input_ids, attention_mask, labels, reports=None):
        vis = self.encode_images(images)
        out = self.decoder(input_ids=input_ids, attention_mask=attention_mask,
                           encoder_hidden_states=vis, labels=labels, use_cache=False)
        loss_align = torch.zeros((), device=vis.device)
        if self.aligner is not None:
            # text-only pass: no encoder_hidden_states -> cross-attention is skipped
            txt = self.decoder.transformer(input_ids=input_ids, attention_mask=attention_mask,
                                           use_cache=False).last_hidden_state
            loss_align = self.aligner(vis, txt, attention_mask, reports)
        return out.loss, loss_align

    # ---------------- inference ----------------
    @torch.no_grad()
    def generate(self, images, max_len=100, no_repeat_ngram=4):
        """Greedy decoding (always pick the most likely next token).
        no_repeat_ngram blocks exact repeats of n-token phrases, a common
        fix for decoders that get stuck repeating one sentence."""
        vis = self.encode_images(images)
        B = vis.shape[0]
        eos = self.decoder.config.eos_token_id
        seq = torch.full((B, 1), eos, dtype=torch.long, device=vis.device)
        done = torch.zeros(B, dtype=torch.bool, device=vis.device)
        for _ in range(max_len):
            logits = self.decoder(input_ids=seq, encoder_hidden_states=vis,
                                  use_cache=False).logits[:, -1, :].float()
            if no_repeat_ngram and seq.shape[1] >= no_repeat_ngram:
                n = no_repeat_ngram
                for b in range(B):
                    if done[b]:
                        continue
                    toks = seq[b].tolist()
                    prefix = tuple(toks[-(n - 1):])
                    banned = [toks[i + n - 1] for i in range(len(toks) - n + 1)
                              if tuple(toks[i:i + n - 1]) == prefix]
                    if banned:
                        logits[b, banned] = float("-inf")
            nxt = logits.argmax(dim=-1)
            nxt = torch.where(done, torch.full_like(nxt, eos), nxt)
            seq = torch.cat([seq, nxt[:, None]], dim=1)
            done |= nxt == eos
            if done.all():
                break
        return seq  # token ids, starting with <eos> as start marker

    def decode(self, seq, tokenizer):
        texts = []
        eos = tokenizer.eos_token_id
        for row in seq.tolist():
            row = row[1:]
            if eos in row:
                row = row[: row.index(eos)]
            texts.append(tokenizer.decode(row).strip())
        return texts


def count_parameters(model):
    return sum(p.numel() for p in model.parameters()), \
           sum(p.numel() for p in model.parameters() if p.requires_grad)
