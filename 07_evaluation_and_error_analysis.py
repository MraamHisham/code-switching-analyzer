# -*- coding: utf-8 -*-
"""
07_evaluation_and_error_analysis.py
Builds the final comparison tables DIRECTLY from the prediction files (nothing is typed in by hand) and runs
the error analysis required by the brief:
  * token-level language ID  : macro-F1 (+ bootstrap 95% CI), weighted-F1, accuracy, per-class F1
  * toxicity                 : macro-F1, weighted-F1, accuracy, per-class report
  * by switch point          : tokens AT a language switch vs. tokens inside a run
  * by sentence type         : code-switched sentences vs. monolingual sentences (intra- vs inter-sentential)
  * by script                : Arabic script vs. Latin Franco (gold=AR) vs. Latin English vs. punctuation/digits
  * toxicity by script mix   : Arabic-only texts vs. texts containing Latin/Franco tokens
  * qualitative examples     : best / worst sentences, and wrong toxicity predictions
  * cost table               : parameters + training time per model (from run_info.jsonl)
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, classification_report, confusion_matrix, accuracy_score

from cs_common import (get_root, lang_metrics, bootstrap_macro_f1, add_switch_info, tokenize, ARABIC_RE, LATIN_RE,
                       is_franco_like, LABELS)

ROOT = get_root()
RES, FIG = ROOT / "reports" / "results", ROOT / "reports" / "figures"

LANG_MODELS = [  # display name, file, prediction column
    ("Model 1 (scratch Transformer)", "pred_model1_gold_test.csv", "pred_scratch"),
    ("Model 2a (mBERT weak+gold)", "pred_model2_gold_test.csv", "pred_mbert"),
    ("Model 2a (mBERT gold-only)", "pred_model2gold_test.csv", "pred_mbert_gold"),
    ("Model 2a (mBERT + Franco norm)", "pred_model2_franco_gold_test.csv", "pred_mbert"),
    ("Model 3 (multitask, shared enc.)", "pred_model3_lang_gold_test.csv", "pred_multitask_lang"),
]
TOX_MODELS = [("Model 2b (mBERT tox)", "pred_model2b_tox_test.csv", "pred_mbert_tox_label"),
              ("Model 3 (multitask, shared enc.)", "pred_model3_tox_test.csv", "pred_multitask_tox_label")]


def read(fname):
    p = RES / fname
    if not p.exists():
        print("MISSING (skipped):", fname)
        return None
    return pd.read_csv(p)


# ------------------------------------------------------------------ 1. language-ID table
rows, lang_dfs = [], {}
for name, f, col in LANG_MODELS:
    df = read(f)
    if df is None:
        continue
    df = df[df["gold_tag"].isin(LABELS)].copy()
    df["pred"] = df[col].astype(str).str.strip()
    lang_dfs[name] = df
    m = lang_metrics(df.gold_tag, df.pred)
    lo, hi = bootstrap_macro_f1(df)
    rows.append({"Model": name, "Task": "lang_id (token)", "Macro-F1": round(m["macro_f1"], 4),
                 "CI95": f"[{lo:.3f}, {hi:.3f}]", "Weighted-F1": round(m["weighted_f1"], 4),
                 "Accuracy": round(m["accuracy"], 4), "F1_AR": round(m["f1_AR"], 3), "F1_EN": round(m["f1_EN"], 3),
                 "F1_NE": round(m["f1_NE"], 3), "F1_OTHER": round(m["f1_OTHER"], 3), "N_eval": m["n_tokens"]})

# ------------------------------------------------------------------ 2. toxicity table
tox_dfs = {}
for name, f, col in TOX_MODELS:
    df = read(f)
    if df is None:
        continue
    g, p = df["label"].astype(str).str.strip(), df[col].astype(str).str.strip()
    tox_dfs[name] = (df, g, p)
    rows.append({"Model": name, "Task": "toxicity (5-class)", "Macro-F1": round(f1_score(g, p, average="macro", zero_division=0), 4),
                 "CI95": "", "Weighted-F1": round(f1_score(g, p, average="weighted", zero_division=0), 4),
                 "Accuracy": round(accuracy_score(g, p), 4), "N_eval": len(g)})

summary = pd.DataFrame(rows)
print("\n=== FINAL COMPARISON TABLE ===\n", summary.to_string(index=False))
summary.to_csv(RES / "final_model_comparison.csv", index=False)

# ------------------------------------------------------------------ 3. ablation + cost tables
ab = read("ablation_results.csv")
if ab is not None:
    print("\n=== ABLATIONS (Model 1 architecture, mean over seeds) ===\n", ab.to_string(index=False))
ri = RES / "run_info.jsonl"
if ri.exists():
    cost = pd.DataFrame([json.loads(l) for l in ri.read_text(encoding="utf-8").splitlines() if l.strip()])
    cost = cost.drop_duplicates("name", keep="last")
    keep = [c for c in ["name", "params", "train_minutes", "device"] if c in cost.columns]
    print("\n=== COMPUTE COST ===\n", cost[keep].to_string(index=False))
    cost[keep].to_csv(RES / "compute_cost.csv", index=False)

# ------------------------------------------------------------------ 4. language-ID error analysis
tables = []
for name, df in lang_dfs.items():
    d = add_switch_info(df)
    d["correct"] = (d["gold_tag"] == d["pred"]).astype(int)
    print(f"\n{'=' * 78}\nERROR ANALYSIS: {name}\n{'=' * 78}")
    for title, key in [("by switch point (token is where the language changes)", "is_switch"),
                       ("by sentence type (code-switched vs monolingual)", "sentence_type"),
                       ("by script", "script_group"), ("by gold tag", "gold_tag")]:
        t = d.groupby(key)["correct"].agg(n="count", accuracy="mean").round(3).reset_index()
        t.insert(0, "model", name); t.insert(1, "analysis", title.split(" (")[0]); t = t.rename(columns={key: "group"})
        t["group"] = t["group"].astype(str)
        tables.append(t)
        print(f"\n{title}\n", t[["group", "n", "accuracy"]].to_string(index=False))
    cm = confusion_matrix(d["gold_tag"], d["pred"], labels=LABELS)
    print("\nconfusion matrix (rows=gold, cols=pred)\n", pd.DataFrame(cm, index=LABELS, columns=LABELS).to_string())

    # qualitative: best and worst sentences with >=4 tokens
    q = []
    for sid, g in d.groupby("sent_id"):
        if len(g) < 4:
            continue
        q.append({"sent_id": sid, "sentence": " ".join(g.token.astype(str)), "gold": " ".join(g.gold_tag),
                  "pred": " ".join(g.pred), "token_acc": round(g.correct.mean(), 2), "n": len(g)})
    q = pd.DataFrame(q).sort_values("token_acc")
    tag = "".join(ch if ch.isalnum() else "_" for ch in name)
    q.head(8).to_csv(RES / f"qual_wrong_{tag}.csv", index=False)
    q.tail(8).to_csv(RES / f"qual_correct_{tag}.csv", index=False)
    print("\nworst sentences:\n", q.head(4)[["sentence", "gold", "pred", "token_acc"]].to_string(index=False))

pd.concat(tables).to_csv(RES / "error_analysis_lang.csv", index=False)

# confusion-matrix figure
if lang_dfs:
    fig, axes = plt.subplots(1, len(lang_dfs), figsize=(4.2 * len(lang_dfs), 4))
    axes = np.atleast_1d(axes)
    for ax, (name, d) in zip(axes, lang_dfs.items()):
        cm = confusion_matrix(d.gold_tag, d.pred, labels=LABELS)
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(4)); ax.set_xticklabels(LABELS); ax.set_yticks(range(4)); ax.set_yticklabels(LABELS)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9)
        ax.set_title(name, fontsize=8); ax.set_xlabel("pred"); ax.set_ylabel("gold")
    plt.tight_layout(); plt.savefig(FIG / "lang_confusion_matrices.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ 5. toxicity error analysis
def script_mix(text):
    toks = tokenize(text)
    has_lat = any(LATIN_RE.search(t) for t in toks)
    has_fr = any(is_franco_like(t) for t in toks)
    has_ar = any(ARABIC_RE.search(t) for t in toks)
    return "contains_franco" if has_fr else "mixed_AR+Latin" if (has_ar and has_lat) else "latin_only" if has_lat else "arabic_only"


for name, (df, g, p) in tox_dfs.items():
    print(f"\n{'=' * 78}\nTOXICITY ERROR ANALYSIS: {name}\n{'=' * 78}")
    print(classification_report(g, p, digits=3, zero_division=0))
    labs = sorted(set(g) | set(p))
    print(pd.DataFrame(confusion_matrix(g, p, labels=labs), index=labs, columns=labs).to_string())
    d = df.assign(gold=g, pred=p, correct=(g == p).astype(int), script_mix=df["text"].map(script_mix))
    t = d.groupby("script_mix")["correct"].agg(n="count", accuracy="mean").round(3)
    print("\naccuracy by script mix of the text\n", t.to_string())
    tag = "".join(ch if ch.isalnum() else "_" for ch in name)
    d[d.correct == 0].sample(min(15, int((d.correct == 0).sum())), random_state=1)[["text", "gold", "pred"]].to_csv(RES / f"qual_tox_wrong_{tag}.csv", index=False)
    d[d.correct == 1].sample(min(15, int(d.correct.sum())), random_state=1)[["text", "gold", "pred"]].to_csv(RES / f"qual_tox_correct_{tag}.csv", index=False)

# ------------------------------------------------------------------ 6. model comparison bar chart
if len(summary):
    fig, ax = plt.subplots(figsize=(9, 4))
    s = summary.copy(); s["label"] = s["Model"].str.replace(r"\s*\(.*\)", "", regex=True) + "\n" + s["Task"].str.split(" ").str[0]
    ax.bar(range(len(s)), s["Macro-F1"], color=["tab:blue" if "lang" in t else "tab:red" for t in s["Task"]])
    ax.set_xticks(range(len(s))); ax.set_xticklabels(s["label"], fontsize=7); ax.set_ylabel("macro-F1")
    ax.set_title("Model comparison (blue = language ID, red = toxicity)")
    plt.tight_layout(); plt.savefig(FIG / "model_comparison.png", dpi=150); plt.close(fig)
print("\nDone. Tables and examples saved in", RES)
