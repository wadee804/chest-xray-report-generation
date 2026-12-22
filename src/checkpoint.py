"""
checkpoint.py -- safe saving and resuming when Colab may stop at any time.

WHY THIS FILE EXISTS
--------------------
Colab copies files to Google Drive in the BACKGROUND. If the GPU limit hits
during that copy, the newest file may never arrive. So we:
  * write each checkpoint on Colab's own disk first, then copy it to Drive;
  * keep TWO slots (slot_a, slot_b) and always overwrite the OLDER one, so a
    complete older checkpoint exists even if the newest one is broken;
  * overwrite files in place, so old versions do not fill the Drive trash.

A slot holds everything needed to continue: model, optimizer, learning-rate
schedule, epoch number and history.
"""
import json
import os
import shutil
import tempfile

import pandas as pd
import torch

SLOTS = ("slot_a", "slot_b")


def local_dir(name):
    d = os.path.join(tempfile.gettempdir(), "ckpt_local", name)
    os.makedirs(d, exist_ok=True)
    return d


def copy_to_drive(src, dst):
    shutil.copyfile(src, dst)  # overwrites in place
    if os.path.getsize(src) != os.path.getsize(dst):
        raise OSError(f"Copy to {dst} is incomplete. Is your Google Drive full?")


def _slot_epoch(out_dir, slot):
    """Epoch written in the small .json file next to a slot (-1 = empty slot)."""
    try:
        with open(os.path.join(out_dir, slot + ".json")) as f:
            return int(json.load(f)["epoch"])
    except Exception:
        return -1


def save_slot(out_dir, name, state):
    """Save `state` into the older of the two slots."""
    slot = min(SLOTS, key=lambda s: _slot_epoch(out_dir, s))
    tmp = os.path.join(local_dir(name), "slot.pt")
    torch.save(state, tmp)
    copy_to_drive(tmp, os.path.join(out_dir, slot + ".pt"))
    with open(os.path.join(out_dir, slot + ".json"), "w") as f:
        json.dump({"epoch": state["epoch"]}, f)
    os.remove(tmp)


def load_best_file(path):
    """Return the best-weights checkpoint, or None if missing/broken."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"   (ignoring unreadable file {path}: {type(e).__name__})")
        return None


def load_newest_slot(out_dir):
    """Newest readable checkpoint, or None. Also understands the old last.pt."""
    candidates = sorted(((_slot_epoch(out_dir, s), s + ".pt") for s in SLOTS), reverse=True)
    candidates.append((None, "last.pt"))
    newest = None
    for expected, fname in candidates:
        path = os.path.join(out_dir, fname)
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            continue
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:
            print(f"   ({fname} is incomplete, trying the other copy: {type(e).__name__})")
            continue
        if newest is None or ck["epoch"] > newest["epoch"]:
            newest = ck
        if expected is not None and ck["epoch"] == expected:
            break  # the file is exactly what its .json promises -> newest one
    return newest


def delete_slots(out_dir):
    """Free Drive space when a run is finished (empty files first, then delete,
    so the Drive trash does not keep gigabytes)."""
    for fname in [s + ".pt" for s in SLOTS] + [s + ".json" for s in SLOTS] + ["last.pt"]:
        path = os.path.join(out_dir, fname)
        if os.path.exists(path):
            open(path, "wb").close()
            os.remove(path)


def progress_table(results_dir, runs, epochs=15):
    """One line per run: not started / paused at epoch k / finished."""
    rows = []
    for name in runs:
        out_dir = os.path.join(results_dir, name)
        done = os.path.join(out_dir, "test_metrics.json")
        saved = max(_slot_epoch(out_dir, s) for s in SLOTS) + 1
        if os.path.exists(done):
            with open(done) as f:
                status = f"FINISHED (test BLEU-4 = {json.load(f)['BLEU-4']:.4f})"
        elif saved > 0:
            status = f"paused, {saved} of max {epochs} epochs saved"
        elif os.path.exists(os.path.join(out_dir, "last.pt")):
            status = "has an old checkpoint, will try to continue from it"
        else:
            status = "not started"
        rows.append({"run": name, "status": status})
    return pd.DataFrame(rows)
