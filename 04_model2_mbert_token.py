# -*- coding: utf-8 -*-
"""
04_model2_mbert_token.py  -  MODEL 2a: fine-tuned mBERT for token-level language identification.

Two controlled variants, SAME hyper-parameters, SAME gold val/test as Model 1:
  mixed      : weak sentences + gold-train (oversampled)  -> pred_model2_gold_test.csv   (column pred_mbert)
  gold_only  : gold-train only                            -> pred_model2gold_test.csv   (column pred_mbert_gold)
Set FRANCO=1 to feed Franco-normalised words to mBERT (extra ablation; files get a _franco suffix).
Use a GPU runtime in Colab (Runtime > Change runtime type > T4). On CPU set MAX_WEAK=800 to stay fast.
"""
import os, time, json
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForTokenClassification, get_linear_schedule_with_warmup

from cs_common import (get_root, set_seed, get_device, load_context, lang_metrics, bootstrap_macro_f1,
                       make_normalizer, plot_curves, log_run, LABELS, LABEL2ID, ID2LABEL)
from cs_hf import SubwordDataset, predict_words, predictions_to_df, fragmentation_report, MODEL_NAME, DEMO_WORDS

SEED, EPOCHS, LR, BATCH, MAX_LEN = 42, int(os.environ.get("EPOCHS", 4)), 3e-5, 16, 96
K_GOLD = 3                                                    # gold oversampling in the mixed variant
FRANCO = os.environ.get("FRANCO") == "1"
SUF = "_franco" if FRANCO else ""
MAX_WEAK = int(os.environ["MAX_WEAK"]) if os.environ.get("MAX_WEAK") else None

ROOT, DEVICE = get_root(), get_device()
RES, MODELS = ROOT / "reports" / "results", ROOT / "models"
ctx = load_context(ROOT, max_weak=MAX_WEAK)
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
norm = make_normalizer("smart" if FRANCO else None, ctx.lex)
print("Device:", DEVICE, "| Franco normalisation:", FRANCO)

# ------------------------------------------------------------------ tokenizer analysis (required by the brief)
print("\nHow mBERT's WordPiece splits Arabic-script vs Arabizi (Franco) vs English words:")
for w in DEMO_WORDS:
    print(f"  {w:8s} -> {tok.tokenize(w)}")
all_tokens = [t for s in ctx.gold_sents for t in s[1]]
all_tags = [g for s in ctx.gold_sents for g in s[2]]
frag = fragmentation_report(tok, all_tokens, all_tags)
print("\nWordPieces per word on the gold sample:\n", frag.to_string(index=False))
frag.to_csv(RES / "mbert_fragmentation.csv", index=False)


def fwd(model):
    return lambda ids, am: model(input_ids=ids, attention_mask=am).logits


def val_loss(model, loader):
    model.eval(); tot, n = 0.0, 0
    with torch.no_grad():
        for b in loader:
            lg = model(input_ids=b["input_ids"].to(DEVICE), attention_mask=b["attention_mask"].to(DEVICE)).logits
            tot += F.cross_entropy(lg.view(-1, len(LABELS)), b["labels"].to(DEVICE).view(-1), ignore_index=-100).item()
            n += 1
    return tot / max(n, 1)


def train_variant(name, train_sents, epochs, pred_col, pred_file, ckpt):
    set_seed(SEED)
    ds_tr = SubwordDataset(train_sents, tok, MAX_LEN, norm)
    ds_va = SubwordDataset(ctx.gold_val, tok, MAX_LEN, norm)
    ld_tr = DataLoader(ds_tr, batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    ld_va = DataLoader(ds_va, batch_size=32)
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID).to(DEVICE)
    cnt = Counter(g for s in train_sents for g in s[2])
    w = torch.tensor([min(sum(cnt.values()) / (len(LABELS) * max(cnt.get(l, 1), 1)), 20.0) for l in LABELS]).float().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total = len(ld_tr) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    hist = {"train_loss": [], "val_loss": [], "val_f1": []}
    best, best_state, bad, best_ep, t0 = -1, None, 0, 0, time.time()
    for ep in range(epochs):
        model.train(); tl = 0.0
        for b in ld_tr:
            opt.zero_grad()
            lg = model(input_ids=b["input_ids"].to(DEVICE), attention_mask=b["attention_mask"].to(DEVICE)).logits
            loss = F.cross_entropy(lg.view(-1, len(LABELS)), b["labels"].to(DEVICE).view(-1), weight=w, ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tl += loss.item()
        model.eval()
        vdf = predictions_to_df(ctx.gold_val, predict_words(fwd(model), tok, [s[1] for s in ctx.gold_val], DEVICE,
                                                            MAX_LEN, normalizer=norm), "pred")
        vf1 = lang_metrics(vdf.gold_tag, vdf.pred)["macro_f1"]
        hist["train_loss"].append(tl / len(ld_tr)); hist["val_loss"].append(val_loss(model, ld_va)); hist["val_f1"].append(vf1)
        print(f"[{name}] epoch {ep+1} | train {hist['train_loss'][-1]:.4f} | val_loss {hist['val_loss'][-1]:.4f} | gold_val_f1 {vf1:.4f}")
        if vf1 > best:
            best, best_ep, bad = vf1, ep + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 2:
                print("early stopping"); break
    minutes = (time.time() - t0) / 60
    model.load_state_dict(best_state); model.eval()
    torch.save(best_state, MODELS / ckpt)

    out = {}
    for split, sents in [("val", ctx.gold_val), ("test", ctx.gold_test)]:
        df = predictions_to_df(sents, predict_words(fwd(model), tok, [s[1] for s in sents], DEVICE, MAX_LEN, normalizer=norm), pred_col)
        df.to_csv(RES / pred_file.replace("test", split), index=False)
        out[split] = df
    m = lang_metrics(out["test"].gold_tag, out["test"][pred_col])
    lo, hi = bootstrap_macro_f1(out["test"], pred_col=pred_col)
    print(f"\n{'=' * 64}\n{name}: gold-TEST macro-F1 = {m['macro_f1']:.4f} [95% CI {lo:.3f}-{hi:.3f}] | acc {m['accuracy']:.4f}"
          f" | best epoch {best_ep} | {minutes:.1f} min\n{'=' * 64}")
    from sklearn.metrics import classification_report
    print(classification_report(out["test"].gold_tag, out["test"][pred_col], labels=LABELS, zero_division=0))
    return hist, m, minutes, sum(p.numel() for p in model.parameters())


mixed_train = ctx.weak + ctx.gold_train * K_GOLD
h, m, mins, n_par = train_variant("Model 2a mixed (weak+gold)", mixed_train, EPOCHS, "pred_mbert",
                                  f"pred_model2{SUF}_gold_test.csv", f"model2_mbert{SUF}.pt")
plot_curves(h, ROOT / "reports" / "figures" / f"model2_curves{SUF}.png", "Model 2a")
pd.DataFrame(h).to_csv(RES / f"model2_history{SUF}.csv", index=False)
log_run(ROOT, f"Model 2a mBERT lang-ID{SUF}", params=n_par, train_minutes=round(mins, 2), device=str(DEVICE),
        test_macro_f1=round(m["macro_f1"], 4), seed=SEED)

h, m, mins, n_par = train_variant("Model 2a gold-only", ctx.gold_train, max(EPOCHS, 8), "pred_mbert_gold",
                                  f"pred_model2gold{SUF}_test.csv", f"model2_mbert_gold{SUF}.pt")
plot_curves(h, ROOT / "reports" / "figures" / f"model2gold_curves{SUF}.png", "Model 2a gold-only")
log_run(ROOT, f"Model 2a mBERT gold-only{SUF}", params=n_par, train_minutes=round(mins, 2), device=str(DEVICE),
        test_macro_f1=round(m["macro_f1"], 4), seed=SEED)
