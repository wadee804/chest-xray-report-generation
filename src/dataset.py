"""
dataset.py -- read IU X-Ray, pair images with reports, split, and serve batches.

STRUCTURE OF IU X-RAY (verified by inspecting the files on 13 Dec 2026)
-----------------------------------------------------------------------
* NLMCXR_reports.tgz -> folder "ecgen-radiology/" with 3,955 XML files.
  One XML file = one radiology study (one report).
  Inside each XML:
     <AbstractText Label="FINDINGS">  ... the text we want to generate
     <AbstractText Label="IMPRESSION"> ... short conclusion (not used)
     <parentImage id="CXR1_1_IM-0001-3001"> ... one entry per image
     <MeSH><major>normal</major> ... manual tags (used only for statistics
                                    and for a stratified split)
* NLMCXR_png.tgz -> 7,470 PNG files named "<parentImage id>.png".
* Licence: CC BY-NC-ND 4.0 (non-commercial; do not redistribute modified
  images). We therefore never upload the images to GitHub.

PAIRING
-------
image <-> report pairing comes from the <parentImage> tags of each XML.
Most studies have 2 images (frontal + lateral). The XML does not say which
image is which view, so -- like the widely used R2Gen setup -- we take the
first two images in XML order. Studies with one image reuse that image as
the second view.

SPLIT (80/10/10) WITHOUT LEAKAGE
--------------------------------
IU X-Ray does not publish patient IDs; each XML is one study. We split by
STUDY, never by image, so the two views of one study are always in the
same split. The split is stratified by the "normal" MeSH tag so train,
val and test have the same share of normal studies.
"""
import glob
import os
import xml.etree.ElementTree as ET

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

from preprocessing import clean_report, get_transforms, open_cached


# ----------------------------------------------------------------------
# 1. Parse the XML reports
# ----------------------------------------------------------------------
def parse_reports(report_dir: str) -> pd.DataFrame:
    rows = []
    def _key(p):
        stem = os.path.splitext(os.path.basename(p))[0]
        return (0, int(stem), "") if stem.isdigit() else (1, 0, stem)

    for path in sorted(glob.glob(os.path.join(report_dir, "*.xml")), key=_key):
        root = ET.parse(path).getroot()
        sections = {}
        for node in root.iter("AbstractText"):
            sections[node.get("Label", "").upper()] = (node.text or "").strip()
        image_ids = [n.get("id") for n in root.findall("parentImage")]
        mesh = [m.text for m in root.iter("major") if m.text]
        rows.append({
            "study_id": os.path.splitext(os.path.basename(path))[0],
            "findings_raw": " ".join(sections.get("FINDINGS", "").split()),
            "impression_raw": " ".join(sections.get("IMPRESSION", "").split()),
            "image_ids": image_ids,
            "n_images": len(image_ids),
            "mesh": "|".join(mesh),
            "is_normal": int(mesh == ["normal"]),
        })
    return pd.DataFrame(rows)


def build_dataframe(report_dir: str, image_dir: str) -> pd.DataFrame:
    """Keep studies that have FINDINGS text and at least one existing image."""
    df = parse_reports(report_dir)
    n_total = len(df)
    df["image_ids"] = df["image_ids"].apply(
        lambda ids: [i for i in ids if os.path.exists(os.path.join(image_dir, i + ".png"))])
    df["findings"] = df["findings_raw"].apply(clean_report)
    df = df[(df["findings"].str.len() > 0) & (df["image_ids"].str.len() > 0)].copy()
    df["view1"] = df["image_ids"].str[0]
    df["view2"] = df["image_ids"].apply(lambda ids: ids[1] if len(ids) > 1 else ids[0])
    print(f"Studies in XML: {n_total} | kept (findings + image): {len(df)}")
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------
# 2. Split 80 / 10 / 10 by study
# ----------------------------------------------------------------------
def split_dataframe(df: pd.DataFrame, seed: int = 42):
    train, temp = train_test_split(df, test_size=0.2, random_state=seed, stratify=df["is_normal"])
    val, test = train_test_split(temp, test_size=0.5, random_state=seed, stratify=temp["is_normal"])
    for name, part in (("train", train), ("val", val), ("test", test)):
        print(f"{name:5s}: {len(part):5d} studies | normal = {part['is_normal'].mean():.1%}")
    # leakage check: no study and no image may appear in two splits
    sets = [set(p["study_id"]) for p in (train, val, test)]
    imgs = [set(p["view1"]) | set(p["view2"]) for p in (train, val, test)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), "study leakage!"
    assert not (imgs[0] & imgs[1] or imgs[0] & imgs[2] or imgs[1] & imgs[2]), "image leakage!"
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def save_splits(train, val, test, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cols = ["study_id", "view1", "view2", "n_images", "is_normal", "mesh", "findings_raw", "findings"]
    for name, part in (("train", train), ("val", val), ("test", test)):
        part[cols].to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)


def load_splits(split_dir):
    return [pd.read_csv(os.path.join(split_dir, f"{n}.csv"), dtype={"study_id": str})
            for n in ("train", "val", "test")]


# ----------------------------------------------------------------------
# 3. PyTorch Dataset + DataLoader
# ----------------------------------------------------------------------
class IUXrayDataset(Dataset):
    """Returns (views tensor [V,3,224,224], token ids, cleaned report, study id)."""

    def __init__(self, df, cache_dir, tokenizer, train=False, n_views=2, max_len=128):
        self.df = df.reset_index(drop=True)
        self.cache_dir = cache_dir
        self.tok = tokenizer
        self.tf = get_transforms(train)
        self.n_views = n_views
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        ids = [row["view1"], row["view2"]][: self.n_views]
        views = torch.stack([self.tf(open_cached(self.cache_dir, v)) for v in ids])
        eos = self.tok.eos_token_id
        # GPT-2 has no separate <bos>; we use <eos> as start and end marker
        tokens = [eos] + self.tok.encode(row["findings"])[: self.max_len - 2] + [eos]
        return {"images": views, "input_ids": tokens,
                "report": row["findings"], "study_id": str(row["study_id"])}


def make_collate(pad_id):
    def collate(batch):
        L = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for k, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[k, :n] = torch.tensor(b["input_ids"])
            mask[k, :n] = 1
        labels = ids.masked_fill(mask == 0, -100)  # -100 = "ignore" in the loss
        return {"images": torch.stack([b["images"] for b in batch]),
                "input_ids": ids, "attention_mask": mask, "labels": labels,
                "reports": [b["report"] for b in batch],
                "study_ids": [b["study_id"] for b in batch]}
    return collate


def make_loader(df, cache_dir, tokenizer, train, n_views, batch_size, max_len=128, workers=2):
    ds = IUXrayDataset(df, cache_dir, tokenizer, train=train, n_views=n_views, max_len=max_len)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, drop_last=train,
                      num_workers=workers, pin_memory=True,
                      collate_fn=make_collate(tokenizer.eos_token_id))
