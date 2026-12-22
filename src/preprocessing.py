"""
preprocessing.py -- image and text preprocessing for IU X-Ray.

WHAT THIS FILE DOES (simple version)
------------------------------------
Images:
  1. Read the X-ray as a grayscale picture.
  2. Resize it to 256x256 so every image has the same size.
  3. Apply CLAHE (Contrast Limited Adaptive Histogram Equalization):
     it boosts local contrast so faint structures (lung markings, small
     effusions) become easier to see. "Limited" means it does not
     over-amplify noise.
  4. Save the result once ("cache") so training does not repeat this work.
  5. During training, apply small random changes ("augmentation") so the
     model does not memorise exact pixels: small crop, small rotation,
     small brightness/contrast change. NO left-right flip, because the
     heart is on the left side -- flipping would create fake anatomy.
  6. Copy the gray channel to 3 channels and normalise with ImageNet
     statistics, because our encoders were pretrained on ImageNet.

Text:
  The reports were anonymised: private words were replaced by "XXXX".
  These tokens carry no medical meaning, so we remove them, lower-case
  the text, remove odd symbols, and tidy punctuation.
"""
import os
import re
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CACHE_SIZE = 256   # size stored on disk
INPUT_SIZE = 224   # size given to the network


# ----------------------------------------------------------------------
# Text
# ----------------------------------------------------------------------
def clean_report(text: str) -> str:
    """Clean one findings paragraph. Returns '' if nothing useful is left."""
    if not text:
        return ""
    t = text.lower()
    t = t.replace("x-xxxx", "x-ray")              # "chest x-XXXX" -> "chest x-ray"
    t = re.sub(r"\bx{3,}\b", " ", t)               # anonymisation tokens
    t = re.sub(r"(^|\s)\d+\.\s", " ", t)           # list numbering "1. ", "2. "
    t = re.sub(r"[^a-z0-9.,/%\- ]", " ", t)        # keep letters, digits, basic punctuation
    t = re.sub(r"\s+", " ", t)                     # collapse spaces
    t = re.sub(r"\s+([.,])", r"\1", t)             # "word ." -> "word."
    t = re.sub(r"([.,])(\s*[.,])+", ".", t)        # ". ." or ", ." -> "."
    t = t.strip(" ,.-")
    if not t:
        return ""
    if not t.endswith("."):
        t += "."
    return t


def tokenize_for_metrics(text: str):
    """Word tokens used by BLEU/ROUGE (punctuation removed)."""
    return re.sub(r"[.,]", " ", text.lower()).split()


# ----------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------
def load_clahe(path: str, size: int = CACHE_SIZE, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """Grayscale -> resize -> CLAHE. Returns uint8 array (size, size)."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    return clahe.apply(img)


def cache_images(image_ids, raw_dir: str, cache_dir: str, workers: int = 8) -> int:
    """Preprocess every image once and store it as PNG in cache_dir."""
    os.makedirs(cache_dir, exist_ok=True)

    def _one(iid):
        out = os.path.join(cache_dir, iid + ".png")
        if os.path.exists(out):
            return 0
        cv2.imwrite(out, load_clahe(os.path.join(raw_dir, iid + ".png")))
        return 1

    with ThreadPoolExecutor(workers) as ex:
        return sum(ex.map(_one, sorted(set(image_ids))))


def get_transforms(train: bool):
    """Augmentation for training, deterministic resize for val/test."""
    if train:
        return T.Compose([
            T.RandomResizedCrop(INPUT_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            T.RandomRotation(7),
            T.ColorJitter(brightness=0.15, contrast=0.15),
            T.Grayscale(num_output_channels=3),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([
        T.Resize((INPUT_SIZE, INPUT_SIZE)),
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def denormalize(t):
    """Tensor (3,H,W) normalised -> numpy (H,W) in [0,1], for plotting."""
    x = t[0].cpu().numpy() * IMAGENET_STD[0] + IMAGENET_MEAN[0]
    return np.clip(x, 0, 1)


def open_cached(cache_dir: str, image_id: str) -> Image.Image:
    return Image.open(os.path.join(cache_dir, image_id + ".png")).convert("L")
