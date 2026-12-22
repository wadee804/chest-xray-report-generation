"""
session.py -- shared settings for the three Colab notebooks.

Part 1 stores the preprocessed images as ONE zip file on Drive.
Parts 2 and 3 only unzip it, so no session downloads or preprocesses again.
"""
import os
import shutil
import tempfile
import zipfile
from types import SimpleNamespace

import pandas as pd

RUNS = {
    "M1_resnet50_baseline": dict(encoder="resnet50", lambda_align=0.0),
    "M2_swin_noalign":      dict(encoder="swin", lambda_align=0.0),
    "M3_swin_align":        dict(encoder="swin", lambda_align=0.5),
    "A1_swin_align_l0.1":   dict(encoder="swin", lambda_align=0.1),
    "A2_swin_align_l1.0":   dict(encoder="swin", lambda_align=1.0),
    "A3_swin_align_1view":  dict(encoder="swin", lambda_align=0.5, n_views=1),
}


def get_paths(project):
    p = SimpleNamespace(
        project=project, data="/content/data", cache="/content/cache",
        splits=f"{project}/data_splits", results=f"{project}/results",
        weights=f"{project}/weights", figs=f"{project}/figures",
        tables=f"{project}/paper/tables", zip=f"{project}/prepared/cache_images.zip")
    for d in (p.data, p.cache, p.splits, p.results, p.weights, p.figs, p.tables, os.path.dirname(p.zip)):
        os.makedirs(d, exist_ok=True)
    return p


def splits_exist(p):
    return all(os.path.exists(f"{p.splits}/{n}.csv") for n in ("train", "val", "test"))


def needed_images(splits):
    df = pd.concat(splits)
    return sorted(set(df.view1) | set(df.view2))


def is_prepared(p, splits):
    """True if the zip on Drive is complete."""
    try:
        with zipfile.ZipFile(p.zip) as z:
            return set(i + ".png" for i in needed_images(splits)) <= set(z.namelist())
    except (FileNotFoundError, zipfile.BadZipFile):
        return False


def save_cache(p, splits):
    tmp = os.path.join(tempfile.gettempdir(), "cache_images.zip")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for i in needed_images(splits):
            z.write(os.path.join(p.cache, i + ".png"), i + ".png")
    shutil.copyfile(tmp, p.zip)
    os.remove(tmp)


def restore_cache(p):
    """Load splits and unzip the preprocessed images. Returns (train, val, test)."""
    from dataset import load_splits
    if not splits_exist(p):
        raise RuntimeError("Run notebook Part1_prepare_data first.")
    splits = load_splits(p.splits)
    missing = [i for i in needed_images(splits) if not os.path.exists(f"{p.cache}/{i}.png")]
    if missing:
        if not is_prepared(p, splits):
            raise RuntimeError("Prepared images are missing or incomplete. Run notebook Part1_prepare_data first.")
        tmp = os.path.join(tempfile.gettempdir(), "cache_images.zip")
        shutil.copyfile(p.zip, tmp)
        with zipfile.ZipFile(tmp) as z:
            z.extractall(p.cache)
        os.remove(tmp)
    print("data ready:", {n: len(s) for n, s in zip(("train", "val", "test"), splits)})
    return splits


def finished(p, name):
    return os.path.exists(f"{p.results}/{name}/test_metrics.json")
