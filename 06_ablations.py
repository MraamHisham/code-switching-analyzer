# -*- coding: utf-8 -*-
"""
06_ablations.py - required ablations on the from-scratch Transformer (Model 1)

  A. with / without Franco normalisation      B. with / without character-level features

Controlled: SAME architecture (cs_torch.DEFAULT_CFG = Model 1), SAME data, SAME splits, SAME budget; only the
ablated switch changes. Every condition is run with 3 seeds and reported as mean +- std, because on a gold
test set of a few hundred tokens a single-seed difference of 0.005 is noise.
Extra row `franco_naive` normalises EVERY Latin token (incl. English words) and shows why English must be
protected by the lexicon in the "smart" normaliser.
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from cs_common import get_root, load_context, lang_metrics, log_run, LABELS
from cs_torch import run_tagger_experiment, DEFAULT_CFG

SEEDS = [42, 43, 44]
ROOT = get_root()
RES = ROOT / "reports" / "results"
ctx = load_context(ROOT)

CONDITIONS = {                                   # name: (franco mode, use_chars)
    "baseline":      (None, False),
    "franco_norm":   ("smart", False),
    "char_features": (None, True),
    "franco_char":   ("smart", True),
    "franco_naive":  ("naive", False),           # extra: shows the cost of normalising English words
}

raw_rows, preds_keep = [], {}
for name, (franco, chars) in CONDITIONS.items():
    for seed in SEEDS:
        r = run_tagger_experiment({**DEFAULT_CFG, "franco": franco, "use_chars": chars},
                                  ctx.weak, ctx.gold_train, ctx.gold_val, ctx.gold_test,
                                  lex=ctx.lex, seed=seed, verbose=False)
        m = r["test_metrics"]
        raw_rows.append({"condition": name, "franco": franco or "off", "char_features": chars, "seed": seed,
                         "val_macro_f1": round(r["val_f1"], 4), "test_macro_f1": round(m["macro_f1"], 4),
                         "test_accuracy": round(m["accuracy"], 4), "f1_AR": round(m["f1_AR"], 4),
                         "f1_EN": round(m["f1_EN"], 4), "f1_NE": round(m["f1_NE"], 4), "f1_OTHER": round(m["f1_OTHER"], 4),
                         "params": r["params"], "minutes": round(r["minutes"], 2), "best_epoch": r["best_epoch"]})
        print(f"[{name:13s} seed {seed}] test macro-F1 {m['macro_f1']:.4f} | val {r['val_f1']:.4f} | {r['minutes']:.1f} min")
        if seed == SEEDS[0]:
            preds_keep[name] = r["test_df"]

raw = pd.DataFrame(raw_rows)
raw.to_csv(RES / "ablation_results_raw.csv", index=False)
agg = (raw.groupby("condition", sort=False)
          .agg(franco=("franco", "first"), char_features=("char_features", "first"),
               val_f1_mean=("val_macro_f1", "mean"), test_f1_mean=("test_macro_f1", "mean"),
               test_f1_std=("test_macro_f1", "std"), acc_mean=("test_accuracy", "mean"),
               f1_AR=("f1_AR", "mean"), f1_EN=("f1_EN", "mean"), f1_NE=("f1_NE", "mean"), f1_OTHER=("f1_OTHER", "mean"),
               params=("params", "first"), minutes=("minutes", "mean")).round(4).reset_index())
base = agg.loc[agg.condition == "baseline", "test_f1_mean"].iloc[0]
agg["delta_vs_baseline"] = (agg["test_f1_mean"] - base).round(4)
agg.to_csv(RES / "ablation_results.csv", index=False)
print("\nABLATION SUMMARY (mean over seeds, gold-test macro-F1)\n", agg.to_string(index=False))

# is any difference bigger than seed noise?
noise = raw[raw.condition == "baseline"]["test_macro_f1"].std()
print(f"\nseed-to-seed std of the baseline = {noise:.4f}. Differences smaller than ~2x this are NOT evidence of an effect.")

for name, df in preds_keep.items():
    print(f"\n--- per-class report: {name} (seed {SEEDS[0]}) ---")
    print(classification_report(df.gold_tag, df.pred, labels=LABELS, zero_division=0))
    df.rename(columns={"pred": f"pred_{name}"}).to_csv(RES / f"pred_ablation_{name}_gold_test.csv", index=False)
log_run(ROOT, "Ablations (Model 1 arch)", conditions=list(CONDITIONS), seeds=SEEDS)
