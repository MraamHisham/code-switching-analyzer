# -*- coding: utf-8 -*-
"""
05_model2b_model3.py
  MODEL 2b : mBERT sequence classifier for 5-class toxicity (separately trained)
  MODEL 3  : ONE shared mBERT encoder + two heads (language-ID tokens + toxicity), trained jointly

Fixes vs the old notebook
  * ALL layers are fine-tuned (the old version froze embeddings + 10 of 12 layers and trained 2 epochs on
    800 / 600 examples -> that is why toxicity macro-F1 was 0.28 / 0.11)
  * Model 2b and Model 3 use the SAME toxicity data, epochs, LR and batch size  -> controlled comparison
  * Model 3 language task uses the same data as Model 2a-mixed; both tasks are trained in every step
  * class-weighted loss for the imbalanced toxicity classes
  * train/val loss + macro-F1 are logged per epoch and plotted; best epoch is restored before testing
  * Model 3 results are computed from predictions (no hard-coded numbers)
Needs a GPU for the full data. On CPU set TOX_MAX_TRAIN=1500 EPOCHS=2.
"""
import os, time, json
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, classification_report

from cs_common import (get_root, set_seed, get_device, load_context, load_tox, lang_metrics, plot_curves,
                       log_run, LABELS)
from cs_hf import SubwordDataset, ToxDataset, MultiTaskModel, predict_words, predictions_to_df, MODEL_NAME

SEED, EPOCHS, LR, BATCH, TOX_LEN, LANG_LEN = 42, int(os.environ.get("EPOCHS", 4)), 3e-5, 16, 128, 96
K_GOLD = 3
ROOT, DEVICE = get_root(), get_device()
RES, MODELS, FIG = ROOT / "reports" / "results", ROOT / "models", ROOT / "reports" / "figures"
print("Device:", DEVICE)

MAX_WEAK = int(os.environ["MAX_WEAK"]) if os.environ.get("MAX_WEAK") else None
ctx = load_context(ROOT, max_weak=MAX_WEAK)
tox_tr, tox_va, tox_te, TOX_LABELS = load_tox(ROOT)
if os.environ.get("TOX_MAX_TRAIN"):
    tox_tr = tox_tr.sample(n=min(int(os.environ["TOX_MAX_TRAIN"]), len(tox_tr)), random_state=SEED).reset_index(drop=True)
NT = len(TOX_LABELS)
print("toxicity labels:", TOX_LABELS, "| train/val/test:", len(tox_tr), len(tox_va), len(tox_te))
print(tox_tr["label"].value_counts().to_string())

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
cnt = Counter(tox_tr["label_id"])
tox_w = torch.tensor([(len(tox_tr) / (NT * max(cnt.get(i, 1), 1))) ** 0.5 for i in range(NT)]).float().to(DEVICE)  # sqrt-inverse freq


def mk_tox_loader(df, shuffle=False, bs=BATCH):
    return DataLoader(ToxDataset(df, tok, TOX_LEN), batch_size=bs, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(SEED) if shuffle else None)


def tox_eval(forward, loader):
    """forward(ids, am) -> logits (b, NT). Returns macro-F1, preds, labels, mean unweighted loss."""
    preds, labels, tot, n = [], [], 0.0, 0
    with torch.no_grad():
        for b in loader:
            lg = forward(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE))
            tot += F.cross_entropy(lg, b["labels"].to(DEVICE)).item(); n += 1
            preds += lg.argmax(-1).cpu().tolist(); labels += b["labels"].tolist()
    return f1_score(labels, preds, average="macro", zero_division=0), preds, labels, tot / max(n, 1)


def save_tox_preds(df, preds, num_col, lab_col, fname):
    out = df.copy()
    out[num_col] = preds
    out[lab_col] = [TOX_LABELS[p] for p in preds]
    out.to_csv(RES / fname, index=False)


# =============================================================== MODEL 2b : toxicity only
print("\n" + "=" * 70 + "\nMODEL 2b - mBERT toxicity (5-class), all layers fine-tuned\n" + "=" * 70)
set_seed(SEED)
ld_tr, ld_va, ld_te = mk_tox_loader(tox_tr, True), mk_tox_loader(tox_va, bs=64), mk_tox_loader(tox_te, bs=64)
m2b = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NT).to(DEVICE)
opt = torch.optim.AdamW(m2b.parameters(), lr=LR, weight_decay=0.01)
total = len(ld_tr) * EPOCHS
sch = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
fwd = lambda i, a: m2b(input_ids=i, attention_mask=a).logits
hist, best, best_state, t0 = {"train_loss": [], "val_loss": [], "val_f1": []}, -1, None, time.time()
for ep in range(EPOCHS):
    m2b.train(); tl = 0.0
    for b in ld_tr:
        opt.zero_grad()
        loss = F.cross_entropy(fwd(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE)), b["labels"].to(DEVICE), weight=tox_w)
        loss.backward(); torch.nn.utils.clip_grad_norm_(m2b.parameters(), 1.0)
        opt.step(); sch.step(); tl += loss.item()
    m2b.eval()
    vf1, _, _, vl = tox_eval(fwd, ld_va)
    hist["train_loss"].append(tl / len(ld_tr)); hist["val_loss"].append(vl); hist["val_f1"].append(vf1)
    print(f"[2b] epoch {ep+1} | train {hist['train_loss'][-1]:.4f} | val_loss {vl:.4f} | val_macro_f1 {vf1:.4f}")
    if vf1 > best:
        best, best_state = vf1, {k: v.detach().cpu().clone() for k, v in m2b.state_dict().items()}
min_2b = (time.time() - t0) / 60
m2b.load_state_dict(best_state); m2b.eval()
f1_2b, p_2b, y_2b, _ = tox_eval(fwd, ld_te)
print(f"\n>>> Model 2b TEST macro-F1 = {f1_2b:.4f} | {min_2b:.1f} min")
print(classification_report(y_2b, p_2b, target_names=TOX_LABELS, digits=3, zero_division=0))
torch.save(best_state, MODELS / "model2b_tox.pt")
save_tox_preds(tox_te, p_2b, "pred_mbert_tox", "pred_mbert_tox_label", "pred_model2b_tox_test.csv")
plot_curves(hist, FIG / "model2b_curves.png", "Model 2b (toxicity)")
log_run(ROOT, "Model 2b mBERT toxicity", params=sum(p.numel() for p in m2b.parameters()),
        train_minutes=round(min_2b, 2), device=str(DEVICE), test_macro_f1=round(f1_2b, 4), seed=SEED)
del m2b, opt, best_state
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()

# =============================================================== MODEL 3 : multitask (shared encoder)
print("\n" + "=" * 70 + "\nMODEL 3 - shared mBERT encoder + language head + toxicity head\n" + "=" * 70)
set_seed(SEED)
lang_train = ctx.weak + ctx.gold_train * K_GOLD                       # same data as Model 2a-mixed
mk_lang = lambda ss, shuf=False: DataLoader(SubwordDataset(ss, tok, LANG_LEN), batch_size=BATCH, shuffle=shuf,
                                            generator=torch.Generator().manual_seed(SEED) if shuf else None)
ld_lang_tr, ld_lang_va = mk_lang(lang_train, True), mk_lang(ctx.gold_val)
ld_tox_tr = mk_tox_loader(tox_tr, True)
ld_tox_va, ld_tox_te = mk_tox_loader(tox_va, bs=64), mk_tox_loader(tox_te, bs=64)

mt = MultiTaskModel(NT).to(DEVICE)
lcnt = Counter(g for s in lang_train for g in s[2])
lang_w = torch.tensor([min(sum(lcnt.values()) / (len(LABELS) * max(lcnt.get(l, 1), 1)), 20.0) for l in LABELS]).float().to(DEVICE)
opt = torch.optim.AdamW(mt.parameters(), lr=LR, weight_decay=0.01)
steps_per_epoch = len(ld_tox_tr)                                        # tox loader defines an epoch, lang loader cycles
total = steps_per_epoch * EPOCHS
sch = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)


def cycle(loader):
    while True:
        for b in loader:
            yield b


def lang_fwd(i, a):
    return mt(i, a, task="lang")


def lang_val():
    mt.eval(); tot, n = 0.0, 0
    with torch.no_grad():
        for b in ld_lang_va:
            lg = lang_fwd(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE))
            tot += F.cross_entropy(lg.view(-1, len(LABELS)), b["labels"].to(DEVICE).view(-1), ignore_index=-100).item(); n += 1
    df = predictions_to_df(ctx.gold_val, predict_words(lang_fwd, tok, [s[1] for s in ctx.gold_val], DEVICE, LANG_LEN), "pred")
    return lang_metrics(df.gold_tag, df.pred)["macro_f1"], tot / max(n, 1)


lang_iter = cycle(ld_lang_tr)
hist3 = {"train_loss": [], "val_loss": [], "val_f1": [], "val_f1_lang": [], "val_f1_tox": [], "lang_loss": [], "tox_loss": []}
best, best_state, t0 = -1, None, time.time()
tox_fwd = lambda i, a: mt(i, a, task="tox")
for ep in range(EPOCHS):
    mt.train(); sl = st = 0.0
    for tb in ld_tox_tr:
        lb = next(lang_iter)
        opt.zero_grad()
        l_lang = F.cross_entropy(lang_fwd(lb["input_ids"].to(DEVICE), lb["attention_mask"].to(DEVICE)).view(-1, len(LABELS)),
                                 lb["labels"].to(DEVICE).view(-1), weight=lang_w, ignore_index=-100)
        l_tox = F.cross_entropy(tox_fwd(tb["input_ids"].to(DEVICE), tb["attention_mask"].to(DEVICE)),
                                tb["labels"].to(DEVICE), weight=tox_w)
        (l_lang + l_tox).backward()
        torch.nn.utils.clip_grad_norm_(mt.parameters(), 1.0)
        opt.step(); sch.step(); sl += l_lang.item(); st += l_tox.item()
    mt.eval()
    lf1, lloss = lang_val()
    tf1, _, _, tloss = tox_eval(tox_fwd, ld_tox_va)
    hist3["lang_loss"].append(sl / steps_per_epoch); hist3["tox_loss"].append(st / steps_per_epoch)
    hist3["train_loss"].append((sl + st) / steps_per_epoch); hist3["val_loss"].append(lloss + tloss)
    hist3["val_f1_lang"].append(lf1); hist3["val_f1_tox"].append(tf1); hist3["val_f1"].append((lf1 + tf1) / 2)
    print(f"[MT] epoch {ep+1} | lang_loss {hist3['lang_loss'][-1]:.4f} | tox_loss {hist3['tox_loss'][-1]:.4f} | "
          f"val lang_f1 {lf1:.4f} | val tox_f1 {tf1:.4f}")
    if hist3["val_f1"][-1] > best:
        best, best_state = hist3["val_f1"][-1], {k: v.detach().cpu().clone() for k, v in mt.state_dict().items()}
min_3 = (time.time() - t0) / 60
mt.load_state_dict(best_state); mt.eval()
torch.save(best_state, MODELS / "model3_multitask.pt")

# ---- test: language ID (gold-test) ----
lang_df = predictions_to_df(ctx.gold_test, predict_words(lang_fwd, tok, [s[1] for s in ctx.gold_test], DEVICE, LANG_LEN),
                            "pred_multitask_lang")
lang_df.to_csv(RES / "pred_model3_lang_gold_test.csv", index=False)
mL = lang_metrics(lang_df.gold_tag, lang_df.pred_multitask_lang)
# ---- test: toxicity ----
f1_3, p_3, y_3, _ = tox_eval(tox_fwd, ld_tox_te)
save_tox_preds(tox_te, p_3, "pred_multitask_tox", "pred_multitask_tox_label", "pred_model3_tox_test.csv")

print("\n" + "=" * 70)
print(f"MODEL 3  lang gold-TEST macro-F1 = {mL['macro_f1']:.4f} | tox TEST macro-F1 = {f1_3:.4f} | {min_3:.1f} min")
print(f"MODEL 2  lang (see 04)           | tox (2b) = {f1_2b:.4f}")
print("=" * 70)
print(classification_report(lang_df.gold_tag, lang_df.pred_multitask_lang, labels=LABELS, zero_division=0))
print(classification_report(y_3, p_3, target_names=TOX_LABELS, digits=3, zero_division=0))
plot_curves({"train_loss": hist3["train_loss"], "val_loss": hist3["val_loss"], "val_f1": hist3["val_f1"]},
            FIG / "model3_curves.png", "Model 3 (sum of both tasks)")
pd.DataFrame(hist3).to_csv(RES / "model3_history.csv", index=False)
log_run(ROOT, "Model 3 multitask mBERT", params=sum(p.numel() for p in mt.parameters()), train_minutes=round(min_3, 2),
        device=str(DEVICE), test_macro_f1_lang=round(mL["macro_f1"], 4), test_macro_f1_tox=round(f1_3, 4), seed=SEED)
