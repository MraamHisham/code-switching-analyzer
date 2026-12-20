# -*- coding: utf-8 -*-
"""
03_model1_scratch.py  -  MODEL 1: Transformer encoder written from scratch (see cs_torch.py).

Fixes vs the old notebook
  * gold labels come from gold_final.csv itself (the old sent_id/pos merge onto arzen_train was misaligned)
  * a fixed gold train/val/test SENTENCE split shared with every other model
  * weak data from BOTH code-mixed columns, punctuation/emoji kept as OTHER, Franco-aware weak labels
  * predictions are saved with a per-token alignment (no index drift)
  * decoder + masks are implemented and unit-tested (cs_torch.selftest) because the assignment lists them
"""
import json
import pandas as pd

from cs_common import (get_root, load_context, lang_metrics, bootstrap_macro_f1, plot_curves, log_run, LABELS)
from cs_torch import run_tagger_experiment, selftest, DEFAULT_CFG
from sklearn.metrics import classification_report

selftest()                                              # proves attention / causal mask / padding mask work

ROOT = get_root()
ctx = load_context(ROOT)
CFG = {**DEFAULT_CFG}                                   # d_model=128, 4 heads, 2 layers, d_ff=256, dropout .2
SEED = 42

res = run_tagger_experiment(CFG, ctx.weak, ctx.gold_train, ctx.gold_val, ctx.gold_test, lex=ctx.lex, seed=SEED)
m, t_df, v_df = res["test_metrics"], res["test_df"], res["val_df"]

print("\n" + "=" * 64)
print(f"MODEL 1  gold-TEST macro-F1 = {m['macro_f1']:.4f}   (macro over classes present in gold)")
print(f"         gold-VAL  macro-F1 = {res['val_f1']:.4f} | accuracy {m['accuracy']:.4f} | tokens {m['n_tokens']}")
lo, hi = bootstrap_macro_f1(t_df)
print(f"         95% bootstrap CI (resampling sentences): [{lo:.3f}, {hi:.3f}]")
print(f"         params {res['params']:,} | {res['minutes']:.1f} min | device {res['device']} | best epoch {res['best_epoch']}")
print("=" * 64)
print(classification_report(t_df.gold_tag, t_df.pred, labels=LABELS, zero_division=0))

# ---- artifacts: weights + vocab + config (needed by the Streamlit app) ----
import torch
torch.save(res["state"], ROOT / "models" / "model1_scratch.pt")
(ROOT / "models" / "model1_vocab.json").write_text(json.dumps(
    {"vocab": res["vocab"], "char_vocab": res["char_vocab"], "cfg": {k: v for k, v in res["cfg"].items()}},
ensure_ascii=False), encoding="utf-8")
RES = ROOT / "reports" / "results"
t_df.rename(columns={"pred": "pred_scratch"}).to_csv(RES / "pred_model1_gold_test.csv", index=False)
v_df.rename(columns={"pred": "pred_scratch"}).to_csv(RES / "pred_model1_gold_val.csv", index=False)
plot_curves(res["history"], ROOT / "reports" / "figures" / "model1_curves.png", "Model 1")
pd.DataFrame(res["history"]).to_csv(RES / "model1_history.csv", index=False)
log_run(ROOT, "Model 1 (scratch Transformer)", params=res["params"], train_minutes=round(res["minutes"], 2),
        device=res["device"], test_macro_f1=round(m["macro_f1"], 4), seed=SEED)
print("saved: model1_scratch.pt, model1_vocab.json, pred_model1_gold_*.csv, model1_curves.png")
