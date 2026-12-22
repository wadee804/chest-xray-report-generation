"""
figures.py -- figures for the report/paper (all saved at 300 dpi).

* data_summary_grid : 5 studies -> raw image | CLAHE | augmented | original vs cleaned report
* dataset_stats     : report length histogram + images per study
* training_curves   : loss and validation BLEU-4 per epoch for each run
* block_diagram     : architecture diagram of the implemented model
"""
import os
import textwrap

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from preprocessing import get_transforms, open_cached, denormalize


def data_summary_grid(df, raw_dir, cache_dir, save_path, n=5, seed=3):
    sample = df.sample(n, random_state=seed)
    aug = get_transforms(train=True)
    fig, axes = plt.subplots(n, 4, figsize=(16, 3.4 * n),
                             gridspec_kw={"width_ratios": [1, 1, 1, 2.2]})
    for r, (_, row) in enumerate(sample.iterrows()):
        raw = cv2.imread(os.path.join(raw_dir, row["view1"] + ".png"), cv2.IMREAD_GRAYSCALE)
        cl = open_cached(cache_dir, row["view1"])
        au = denormalize(aug(cl))
        for c, (img, title) in enumerate([(raw, "original"), (np.array(cl), "CLAHE + resize 256"),
                                          (au, "augmented 224 (train)")]):
            axes[r, c].imshow(img, cmap="gray"); axes[r, c].axis("off")
            axes[r, c].set_title(f"{title}" + (f"\nstudy {row['study_id']}" if c == 0 else ""), fontsize=9)
        txt = ("ORIGINAL FINDINGS:\n" + textwrap.fill(str(row["findings_raw"]), 70) +
               "\n\nPROCESSED FINDINGS:\n" + textwrap.fill(str(row["findings"]), 70))
        axes[r, 3].text(0, 1, txt, va="top", fontsize=8.5, family="monospace")
        axes[r, 3].axis("off")
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def dataset_stats(df, save_path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].hist(df["findings"].str.split().str.len(), bins=40, color="#3b6ea5")
    ax[0].set_xlabel("words in processed findings"); ax[0].set_ylabel("studies")
    vc = df["n_images"].value_counts().sort_index()
    ax[1].bar(vc.index.astype(str), vc.values, color="#3b6ea5")
    ax[1].set_xlabel("images per study"); ax[1].set_ylabel("studies")
    plt.tight_layout(); fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def training_curves(results_dir, runs, save_path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, label in runs.items():
        p = os.path.join(results_dir, name, "history.csv")
        if not os.path.exists(p):
            continue
        h = pd.read_csv(p)
        ax[0].plot(h.epoch, h.val_ce, marker="o", ms=3, label=label)
        ax[1].plot(h.epoch, h["val_BLEU-4"], marker="o", ms=3, label=label)
    ax[0].set_title("validation cross-entropy"); ax[1].set_title("validation BLEU-4")
    for a in ax:
        a.set_xlabel("epoch"); a.grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    plt.tight_layout(); fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def block_diagram(save_path):
    fig, ax = plt.subplots(figsize=(15, 6.2))
    ax.set_xlim(0, 15); ax.set_ylim(0, 6.2); ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=color, ec="#333", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    def arrow(x1, y1, x2, y2, text=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.4))
        if text:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.15, text, ha="center", fontsize=7.5, color="#444")

    box(0.2, 3.7, 1.8, 1.6, "Frontal +\nlateral X-ray\n2 x 224x224", "#e8eef7")
    box(2.5, 3.7, 2.1, 1.6, "Preprocessing\nCLAHE, resize,\naugmentation", "#e8eef7")
    box(5.1, 3.7, 2.2, 1.6, "Swin-T encoder\n(shared weights)\n2 x 7x7x768", "#cfe0f5")
    box(7.8, 3.7, 2.1, 1.6, "Projection\nLinear+LayerNorm\n+ view embedding\n98 x 768", "#cfe0f5")
    box(10.5, 3.2, 2.4, 2.6, "DistilGPT-2 decoder\n6 blocks:\nmasked self-attn\n+ CROSS-ATTENTION\n(Q=text, K,V=image)\n+ feed-forward", "#fde7c8")
    box(13.3, 3.7, 1.5, 1.6, "Generated\nfindings\nreport", "#e3f2e1")
    box(7.8, 0.4, 2.1, 1.5, "Image head g_img\nmean-pool -> MLP\n-> v (256-d)", "#f6d5d5")
    box(10.5, 0.4, 2.4, 1.5, "Text head g_txt\nGPT-2 text-only pass\nmean-pool -> MLP -> t", "#f6d5d5")
    box(4.6, 0.4, 2.7, 1.5, "Duplicate-aware\ncontrastive loss\nL_align (InfoNCE)", "#f6d5d5")
    box(0.2, 0.4, 3.8, 1.5, "L = L_CE + lambda * L_align\n(lambda = 0 -> no alignment)", "#eeeeee")

    arrow(2.0, 4.5, 2.5, 4.5); arrow(4.6, 4.5, 5.1, 4.5); arrow(7.3, 4.5, 7.8, 4.5)
    arrow(9.9, 4.5, 10.5, 4.5, "visual tokens"); arrow(12.9, 4.5, 13.3, 4.5)
    arrow(8.85, 3.7, 8.85, 1.9); arrow(11.7, 3.2, 11.7, 1.9)
    arrow(7.8, 1.15, 7.3, 1.15, "v"); arrow(10.5, 0.75, 7.3, 0.75, "t")
    arrow(4.6, 1.15, 4.0, 1.15)
    ax.text(11.7, 6.0, "report tokens (teacher forcing) -> L_CE", ha="center", fontsize=8.5)
    arrow(11.7, 5.85, 11.7, 5.8)
    ax.text(7.5, 2.55, "cross-modal alignment module (proposed)", fontsize=9, color="#a33", ha="center")
    plt.tight_layout(); fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig
