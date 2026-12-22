"""
train.py -- training / validation loop with checkpointing and resume.

ONE TRAINING STEP (what happens to every batch)
-----------------------------------------------
1. Forward pass: images + true report go in, the model predicts each next
   word (teacher forcing) -> L_CE.  If lambda > 0 we also compute L_align.
2. Total loss L = L_CE + lambda * L_align.
3. Backward pass: compute gradients; clip them to length 1.0 (stability).
4. AdamW optimiser updates the weights. The pretrained encoder gets a
   smaller learning rate than the rest so we don't destroy what it already knows.
5. Mixed precision (float16) halves memory use and speeds up the T4 GPU.

AFTER EACH EPOCH
----------------
* Validation: generate reports for the validation set and compute BLEU-4.
* Keep the weights with the best validation BLEU-4 ("best.pt").
* Every few minutes save a full resumable checkpoint to Drive (checkpoint.py).
* If the session's time budget is nearly used up, save and PAUSE. The next
  session continues from the saved epoch.
* Early stopping: stop if validation BLEU-4 has not improved for `patience` epochs.
At the end the best weights are evaluated ONCE on the test set.
"""
import gc
import json
import os
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
from transformers import GPT2TokenizerFast, get_cosine_schedule_with_warmup

from checkpoint import (copy_to_drive, delete_slots, load_best_file, load_newest_slot, local_dir,
                        progress_table, save_slot)
from dataset import make_loader
from evaluate import compute_metrics
from model import ReportGenerator, count_parameters

DEFAULTS = dict(
    encoder="swin", decoder="distilgpt2", n_views=2, lambda_align=0.0,
    epochs=15, batch_size=16, lr_encoder=5e-5, lr_other=1e-4, weight_decay=0.01,
    warmup_frac=0.05, max_len=128, gen_max_len=100, no_repeat_ngram=4,
    patience=4, seed=42, workers=2,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_tokenizer(name="distilgpt2"):
    tok = GPT2TokenizerFast.from_pretrained(name)
    tok.pad_token = tok.eos_token
    return tok


def build_model(cfg):
    return ReportGenerator(encoder=cfg["encoder"], decoder=cfg["decoder"], n_views=cfg["n_views"],
                           use_alignment=cfg["lambda_align"] > 0)


@torch.no_grad()
def generate_for_loader(model, loader, tok, cfg, device):
    model.eval()
    ids, refs, preds = [], [], []
    for batch in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            seq = model.generate(batch["images"].to(device), max_len=cfg["gen_max_len"],
                                 no_repeat_ngram=cfg["no_repeat_ngram"])
        preds += model.decode(seq, tok)
        refs += batch["reports"]
        ids += batch["study_ids"]
    return pd.DataFrame({"study_id": ids, "reference": refs, "prediction": preds})


@torch.no_grad()
def validation_loss(model, loader, device):
    model.eval()
    tot, n = 0.0, 0
    for batch in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            ce, _ = model(batch["images"].to(device), batch["input_ids"].to(device),
                          batch["attention_mask"].to(device), batch["labels"].to(device), batch["reports"])
        tot += ce.item()
        n += 1
    return tot / max(n, 1)


def _restore(name, out_dir, best_path, local_best, model, opt, sched, scaler):
    """Load the newest checkpoint. Returns (start_epoch, best, bad, history, finished)."""
    ck = load_newest_slot(out_dir)
    if ck is None:
        return 0, -1.0, 0, [], False
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"])
    scaler.load_state_dict(ck["scaler"])
    start, best, bad, history = ck["epoch"] + 1, ck["best"], ck["bad"], ck["history"]
    finished = ck.get("finished", False)
    del ck
    best_ck = load_best_file(best_path)
    if best_ck is None:
        # best weights never reached Drive: use the current weights as "best so far"
        torch.save({"model": model.state_dict(), "cfg": None, "epoch": start,
                    "best": history[-1]["val_BLEU-4"]}, local_best)
        best, bad = history[-1]["val_BLEU-4"], 0
    else:
        shutil.copyfile(best_path, local_best)
        if "best" in best_ck:  # trust the file that really exists on Drive
            best, bad = best_ck["best"], max(0, start - best_ck["epoch"])
    print(f"[{name}] CONTINUING: {start} epochs already done, best val BLEU-4 so far = {best:.4f}")
    return start, best, bad, history, finished


def train(name, splits, cache_dir, results_dir, weights_dir, deadline=None, save_every_min=8, **overrides):
    """Train one model. Returns "done" or "paused".
    deadline       : time.time() value; we save and pause before passing it.
    save_every_min : minutes between checkpoints on Drive = the most training
                     you can lose if Colab stops without warning (plus the
                     time Drive needs to upload the file)."""
    cfg = {**DEFAULTS, **overrides, "name": name}
    out_dir = os.path.join(results_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(weights_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "test_metrics.json")):
        print(f"[{name}] already finished -- skipping")
        return "done"
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = get_tokenizer(cfg["decoder"])
    train_df, val_df, test_df = splits
    mk = lambda df, tr, bs: make_loader(df, cache_dir, tok, tr, cfg["n_views"], bs, cfg["max_len"], cfg["workers"])
    train_dl, val_dl, test_dl = mk(train_df, True, cfg["batch_size"]), mk(val_df, False, 32), mk(test_df, False, 32)

    model = build_model(cfg).to(device)
    total, trainable = count_parameters(model)
    print(f"[{name}] parameters: {total / 1e6:.1f}M (trainable {trainable / 1e6:.1f}M)")
    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    other = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": cfg["lr_encoder"]},
                             {"params": other, "lr": cfg["lr_other"]}], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * len(train_dl)
    sched = get_cosine_schedule_with_warmup(opt, int(cfg["warmup_frac"] * steps), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    best_path = os.path.join(weights_dir, f"{name}.pt")            # on Drive
    local_best = os.path.join(local_dir(name), "best.pt")          # on Colab's disk
    start_epoch, best, bad, history, finished = _restore(
        name, out_dir, best_path, local_best, model, opt, sched, scaler)

    best_unsaved = False
    last_save = time.time()
    epoch = start_epoch
    while not finished and epoch < cfg["epochs"] and bad < cfg["patience"]:
        # a fixed seed per epoch gives the same shuffling with or without a pause
        set_seed(cfg["seed"] + epoch)
        model.train()
        t0, sums, n = time.time(), {"ce": 0.0, "align": 0.0}, 0
        for step, batch in enumerate(train_dl):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                ce, al = model(batch["images"].to(device, non_blocking=True), batch["input_ids"].to(device),
                               batch["attention_mask"].to(device), batch["labels"].to(device), batch["reports"])
                loss = ce + cfg["lambda_align"] * al
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            sums["ce"] += ce.item()
            sums["align"] += al.item()
            n += 1
            if step % 50 == 0:
                print(f"  epoch {epoch + 1} step {step}/{len(train_dl)} ce={ce.item():.3f} align={al.item():.3f}")
        val_ce = validation_loss(model, val_dl, device)
        val_pred = generate_for_loader(model, val_dl, tok, cfg, device)
        vm = compute_metrics(list(val_pred.reference), list(val_pred.prediction))
        epoch_sec = time.time() - t0
        history.append({"epoch": epoch + 1, "train_ce": sums["ce"] / n, "train_align": sums["align"] / n,
                        "val_ce": val_ce, "val_BLEU-4": vm["BLEU-4"], "val_ROUGE-L": vm["ROUGE-L"],
                        "minutes": epoch_sec / 60})
        print(f"[{name}] epoch {epoch + 1}: train_ce={sums['ce'] / n:.3f} val_ce={val_ce:.3f} "
              f"val BLEU-4={vm['BLEU-4']:.4f} ({epoch_sec / 60:.1f} min)")
        print("   example:", val_pred.prediction.iloc[0][:200])
        if vm["BLEU-4"] > best:
            best, bad, best_unsaved = vm["BLEU-4"], 0, True
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch + 1, "best": best}, local_best)
            print(f"   new best val BLEU-4 = {best:.4f}")
        else:
            bad += 1
        epoch += 1

        finished = epoch >= cfg["epochs"] or bad >= cfg["patience"]
        pause = deadline is not None and time.time() + 1.2 * epoch_sec > deadline
        if finished or pause or time.time() - last_save > save_every_min * 60:
            if best_unsaved:
                copy_to_drive(local_best, best_path)
                best_unsaved = False
            save_slot(out_dir, name, {
                "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "scaler": scaler.state_dict(), "epoch": epoch - 1, "best": best, "bad": bad,
                "history": history, "finished": finished})
            pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)
            last_save = time.time()
            print(f"   checkpoint saved ({epoch} epochs done)")
        if pause and not finished:
            print(f"[{name}] PAUSED after epoch {epoch}: session time is used up. Run Part 2 again to continue.")
            return "paused"

    # ---------- final test evaluation with the best weights ----------
    ck = torch.load(local_best, map_location="cpu", weights_only=False)
    if ck["cfg"] is None or not os.path.exists(best_path):  # rebuilt after a lost upload
        ck["cfg"] = cfg
        torch.save(ck, local_best)
        copy_to_drive(local_best, best_path)
    model.load_state_dict(ck["model"])
    test_pred = generate_for_loader(model, test_dl, tok, cfg, device)
    test_pred.to_csv(os.path.join(out_dir, "test_predictions.csv"), index=False)
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)
    tm = compute_metrics(list(test_pred.reference), list(test_pred.prediction))
    tm.update({"best_epoch": ck["epoch"], "best_val_BLEU-4": best,
               "params_M": total / 1e6, "cfg": cfg})
    with open(os.path.join(out_dir, "test_metrics.json"), "w") as f:
        json.dump(tm, f, indent=2)
    print(f"[{name}] FINISHED. TEST:", {k: round(v, 4) for k, v in tm.items() if isinstance(v, float)})
    delete_slots(out_dir)
    os.remove(local_best)
    return "done"


def train_session(runs, splits, cache_dir, results_dir, weights_dir, max_minutes=40):
    """Train as many runs as fit in max_minutes, always continuing the first
    unfinished one. Call it again in the next Colab session to go on."""
    deadline = time.time() + max_minutes * 60
    for name, cfg in runs.items():
        if time.time() > deadline - 4 * 60:
            print("Session time is used up. Run Part 2 again to continue.")
            break
        status = train(name, splits, cache_dir, results_dir, weights_dir, deadline=deadline, **cfg)
        gc.collect()
        torch.cuda.empty_cache()
        if status == "paused":
            break
    return progress_table(results_dir, runs, DEFAULTS["epochs"])
