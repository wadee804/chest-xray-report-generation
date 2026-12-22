"""
inference.py -- generate a findings report for new X-ray image(s).

Usage (in Colab or any machine with the requirements installed):
    python src/inference.py --ckpt weights/M3_swin_align.pt --images frontal.png lateral.png
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import load_clahe, get_transforms  # noqa: E402
from model import ReportGenerator  # noqa: E402
from train import get_tokenizer  # noqa: E402
from PIL import Image  # noqa: E402


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = ReportGenerator(encoder=cfg["encoder"], decoder=cfg["decoder"], n_views=cfg["n_views"],
                            use_alignment=cfg["lambda_align"] > 0, pretrained=False)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg


def prepare(paths, n_views):
    tf = get_transforms(train=False)
    paths = (list(paths) * n_views)[:n_views] if len(paths) < n_views else paths[:n_views]
    views = [tf(Image.fromarray(load_clahe(p))) for p in paths]
    return torch.stack(views).unsqueeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.ckpt, device)
    tok = get_tokenizer(cfg["decoder"])
    seq = model.generate(prepare(args.images, cfg["n_views"]).to(device),
                         max_len=cfg["gen_max_len"], no_repeat_ngram=cfg["no_repeat_ngram"])
    print(model.decode(seq, tok)[0])


if __name__ == "__main__":
    main()
