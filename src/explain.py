"""
explain.py -- explainability: cross-attention maps and Grad-CAM.

1) CROSS-ATTENTION MAPS
   While GPT-2 writes word w, each cross-attention head gives a weight to
   every image token (7x7 grid per view). Averaging over heads and layers
   and reshaping to 7x7 gives a heat-map of "where the decoder looked"
   for that word. Upsampled and overlaid on the X-ray.
   WHAT IT CANNOT PROVE: attention is not a causal explanation; a high
   weight does not guarantee that region caused the word.

2) GRAD-CAM (adapted to report generation)
   Score = log-probability of the whole generated report.
   We take the gradient of that score w.r.t. the encoder's final patch
   features A (one C-dim vector per grid cell), average the gradient per
   channel to get weights alpha_c, and compute
        CAM = ReLU( sum_c alpha_c * A_c )
   which highlights image regions that increased the report's probability.
   WHAT IT CANNOT PROVE: coarse (7x7) resolution; shows sensitivity of the
   whole report, not of one finding; not a clinical validation.
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch

from preprocessing import denormalize

KEYWORDS = {"heart", "cardiomegaly", "lungs", "lung", "effusion", "pneumothorax", "opacity",
            "consolidation", "atelectasis", "mediastinum", "pleural", "edema", "spine",
            "diaphragm", "enlarged", "granuloma", "nodule", "airspace"}


def _overlay(gray, cam):
    cam = cv2.resize(cam.astype(np.float32), gray.shape[::-1], interpolation=cv2.INTER_CUBIC)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam


@torch.no_grad()
def cross_attention_maps(model, images, seq):
    """images [1,V,3,H,W]; seq [1,T] generated ids (with start token).
    Returns maps [T-1, V, h, w] -- the map used to PREDICT token t+1."""
    model.eval()
    vis = model.encode_images(images)
    out = model.decoder(input_ids=seq, encoder_hidden_states=vis, output_attentions=True, use_cache=False)
    att = torch.stack(out.cross_attentions)          # [layers, 1, heads, T, V*L]
    att = att.mean(dim=(0, 2))[0]                    # [T, V*L]
    h, w = model.encoder.grid
    V = images.shape[1]
    return att[:-1].reshape(-1, V, h, w).float().cpu().numpy()


def gradcam(model, images, seq):
    """Grad-CAM of the generated report's log-likelihood. Returns [V, h, w]."""
    model.eval()
    B, V = images.shape[:2]
    feats = model.encoder.backbone.forward_features(images.flatten(0, 1))
    tokens = model.encoder.to_tokens(feats)          # [V, L, C]
    tokens.retain_grad()
    vis = model.project(tokens, B, V)
    labels = seq.clone()
    out = model.decoder(input_ids=seq, encoder_hidden_states=vis, labels=labels, use_cache=False)
    model.zero_grad(set_to_none=True)
    (-out.loss).backward()
    A, G = tokens.detach(), tokens.grad.detach()     # [V, L, C]
    alpha = G.mean(dim=1, keepdim=True)              # [V, 1, C]
    cam = torch.relu((A * alpha).sum(-1))            # [V, L]
    h, w = model.encoder.grid
    return cam.reshape(V, h, w).cpu().numpy()


def explain_example(model, tok, batch_item, device, save_path=None, max_words=3):
    """Figure: views | Grad-CAM | attention for key words, plus GT vs generated text."""
    images = batch_item["images"].unsqueeze(0).to(device)
    seq = model.generate(images)
    eos = tok.eos_token_id
    ids = seq[0].tolist()
    end = ids.index(eos, 1) + 1 if eos in ids[1:] else len(ids)
    seq = seq[:, :end]
    pred = tok.decode(seq[0, 1:].tolist()).replace(tok.eos_token, "").strip()
    att = cross_attention_maps(model, images, seq)   # att[t] predicts token t+1
    with torch.enable_grad():
        cam = gradcam(model, images, seq)

    words = []
    for t in range(1, seq.shape[1]):
        wtxt = tok.decode([seq[0, t].item()]).strip().lower()
        if wtxt in KEYWORDS and wtxt not in [x[1] for x in words]:
            words.append((t - 1, wtxt))
    words = words[:max_words]

    V = images.shape[1]
    ncol = 2 + len(words)
    fig, axes = plt.subplots(V, ncol, figsize=(3 * ncol, 3 * V + 1.4), squeeze=False)
    for v in range(V):
        gray = denormalize(images[0, v])
        axes[v, 0].imshow(gray, cmap="gray"); axes[v, 0].set_title(f"view {v + 1}")
        axes[v, 1].imshow(gray, cmap="gray")
        axes[v, 1].imshow(_overlay(gray, cam[v]), cmap="jet", alpha=0.4); axes[v, 1].set_title("Grad-CAM (report)")
        for k, (t, wtxt) in enumerate(words):
            axes[v, 2 + k].imshow(gray, cmap="gray")
            axes[v, 2 + k].imshow(_overlay(gray, att[t, v]), cmap="jet", alpha=0.4)
            axes[v, 2 + k].set_title(f'attention: "{wtxt}"')
    for a in axes.ravel():
        a.axis("off")
    fig.text(0.01, 0.01, "GT: " + batch_item["report"][:230] + "\nGEN: " + pred[:230],
             fontsize=8, wrap=True, va="bottom")
    plt.tight_layout(rect=(0, 0.12, 1, 1))
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, pred
