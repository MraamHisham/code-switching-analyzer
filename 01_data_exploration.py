# -*- coding: utf-8 -*-
"""
01_data_exploration.py
Loads the three public datasets, checks quality (missing / duplicate / malformed), draws the required
visualisations, discusses limitations, and writes the splits with the SAME file names that scripts 02-10 read:

  arzen_train/dev/test.csv   (group-aware: paraphrases of the same sentence never cross splits)
  tox_train/dev/tox_test_orig.csv
  translit_train/test.csv

If the split files already exist they are NOT regenerated (re-splitting would invalidate every result
you already have). Set FORCE_SPLITS=1 to overwrite on purpose.
"""
import os, re, warnings
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cs_common import (SEED, ensure, get_root, set_seed, tokenize, token_script, ARABIC_RE, LATIN_RE, OTHER_RE,
                       is_franco_like)

ensure("datasets", ("scikit-learn", "sklearn"))
from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit, train_test_split

warnings.filterwarnings("ignore")
set_seed(SEED)
ROOT = get_root()
SPLIT_DIR, FIG_DIR, RES_DIR = ROOT / "data" / "splits", ROOT / "reports" / "figures", ROOT / "reports" / "results"
FORCE = os.environ.get("FORCE_SPLITS") == "1"


def show(df, n=3):
    try:
        display(df.head(n))  # noqa  (Colab / Jupyter)
    except NameError:
        print(df.head(n).to_string())


# ----------------------------------------------------------------------------- 1. load
print("Loading datasets ...")
arzen = load_dataset("taha-alnasser/ArzEn-CodeMixed")["train"].to_pandas()
tox = load_dataset("IbrahimAmin/egyptian-arabic-hate-speech")
tox_train, tox_test = tox["train"].to_pandas(), tox["test"].to_pandas()
translit = load_dataset("arbml/Arabizi_Transliteration")["train"].to_pandas()

raw = {"ArzEn": arzen, "Toxicity train": tox_train, "Toxicity test": tox_test, "Arabizi": translit}
for name, df in raw.items():
    print("\n" + "=" * 70, f"\n{name}: shape={df.shape} columns={df.columns.tolist()}")
    show(df)

# ----------------------------------------------------------------------------- 2. quality checks
required = {"ArzEn": ["CodeMixed_Arabic", "CodeMixed_English", "GroundTruth_Arabic"],
            "Toxicity train": ["text", "label"], "Toxicity test": ["text", "label"],
            "Arabizi": ["Arabize", "Arabic"]}
quality = []
for name, df in raw.items():
    miss = [c for c in required[name] if c not in df.columns]
    assert not miss, f"{name} is missing columns {miss}"
    text_cols = [c for c in required[name] if c != "label"]
    empty = int(sum((df[c].astype("string").str.strip().fillna("").str.len() == 0).sum() for c in text_cols))
    quality.append({"dataset": name, "rows": len(df), "missing_cells": int(df[required[name]].isna().sum().sum()),
                    "empty_strings": empty, "duplicate_rows": int(df.duplicated().sum()),
                    "duplicate_on_text": int(df.duplicated(subset=text_cols).sum())})
quality = pd.DataFrame(quality)
print("\nDATA QUALITY\n", quality.to_string(index=False))
quality.to_csv(RES_DIR / "data_quality.csv", index=False)

# toxicity-specific: label conflicts + train/test leakage
conf = tox_train.groupby("text")["label"].nunique()
conflicting = set(conf[conf > 1].index)
leak = set(tox_train["text"]) & set(tox_test["text"])
print(f"\nToxicity: {len(conflicting)} train texts have CONFLICTING labels | {len(leak)} texts occur in train AND test")
print("Toxicity label distribution (train):\n", tox_train["label"].value_counts(dropna=False).to_string())

# ----------------------------------------------------------------------------- 3. cleaning
def clean_text(df, cols):
    df = df.copy()
    for c in cols:
        df[c] = df[c].astype("string").str.strip()
        df = df[df[c].notna() & (df[c].str.len() > 0)]
    return df.reset_index(drop=True)

arzen_c = clean_text(arzen, ["CodeMixed_Arabic", "CodeMixed_English", "GroundTruth_Arabic"])
arzen_c = arzen_c.drop_duplicates(subset=["CodeMixed_Arabic", "CodeMixed_English"]).reset_index(drop=True)

tox_train_c = clean_text(tox_train, ["text"])
tox_test_c = clean_text(tox_test, ["text"])                       # official test is NOT filtered further
tox_train_c = tox_train_c[~tox_train_c["text"].isin(conflicting)]  # ambiguous labels carry no signal
tox_train_c = tox_train_c.drop_duplicates(subset=["text"])
tox_train_c = tox_train_c[~tox_train_c["text"].isin(set(tox_test_c["text"]))].reset_index(drop=True)  # no leakage

translit_c = clean_text(translit, ["Arabize", "Arabic"]).drop_duplicates(subset=["Arabize", "Arabic"]).reset_index(drop=True)
print(f"\nAfter cleaning -> ArzEn {len(arzen_c)} | tox train {len(tox_train_c)} | tox test {len(tox_test_c)} | Arabizi {len(translit_c)}")

# ----------------------------------------------------------------------------- 4. visualisations
def token_stats(series):
    """share of Arabic-script / Latin / digit+punct tokens + Franco-like share among Latin tokens"""
    c = Counter()
    for t in series.dropna():
        for tok in tokenize(t):
            if ARABIC_RE.search(tok): c["arabic_script"] += 1
            elif LATIN_RE.search(tok): c["latin_franco_like" if is_franco_like(tok) else "latin"] += 1
            else: c["digits_punct_emoji"] += 1
    tot = sum(c.values()) or 1
    return {k: v / tot for k, v in c.items()}

fig, ax = plt.subplots(2, 3, figsize=(17, 9))
lab_tr = tox_train_c["label"].value_counts().sort_index()
lab_te = tox_test_c["label"].value_counts().sort_index()
pd.DataFrame({"train": lab_tr, "test": lab_te}).plot.bar(ax=ax[0, 0], rot=30)
ax[0, 0].set_title("Toxicity: class distribution (imbalance!)")

for col, color in [("CodeMixed_English", "tab:blue"), ("CodeMixed_Arabic", "tab:orange")]:
    ax[0, 1].hist(arzen_c[col].map(lambda s: len(tokenize(s))), bins=30, alpha=.6, label=col, color=color)
ax[0, 1].set_title("ArzEn: tokens per sentence"); ax[0, 1].legend()

stats = pd.DataFrame({c: token_stats(arzen_c[c]) for c in ["CodeMixed_English", "CodeMixed_Arabic"]}
                     | {"Toxicity text": token_stats(tox_train_c["text"])}).fillna(0).T
stats.plot.bar(stacked=True, ax=ax[0, 2], rot=15)
ax[0, 2].set_title("Token script composition"); ax[0, 2].set_ylabel("share of tokens")

ax[1, 0].hist(tox_train_c["text"].map(lambda s: len(tokenize(s))).clip(upper=100), bins=40, color="tab:green")
ax[1, 0].set_title("Toxicity: tokens per text (clipped at 100)")

digit_counts = Counter(ch for w in translit_c["Arabize"].astype(str) for ch in w if ch in "23456789")
ax[1, 1].bar(sorted(digit_counts), [digit_counts[k] for k in sorted(digit_counts)], color="tab:red")
ax[1, 1].set_title("Arabizi: chat-digit usage (3=ع 7=ح 5=خ ...)")

ax[1, 2].hist(translit_c["Arabize"].astype(str).str.len(), bins=20, color="tab:purple")
ax[1, 2].set_title("Arabizi: word length")
plt.tight_layout(); plt.savefig(FIG_DIR / "data_exploration.png", dpi=150); plt.close(fig)
stats.to_csv(RES_DIR / "script_composition.csv")
print("\nSaved figure data_exploration.png and script_composition.csv")
print(stats.round(3).to_string())

# ----------------------------------------------------------------------------- 5. limitations / biases
LIMITS = """# Dataset limitations and biases
* ArzEn: parallel-style corpus from speech transcripts (interviews); informal *social-media* Franco, emoji and
  hashtags are under-represented. Several rows are paraphrases of one ground-truth sentence -> split by group.
* ArzEn has NO token-level language labels: weak labels come from script + lexicons (noisy, esp. Franco,
  named entities and OTHER). Reported numbers use the hand-annotated GOLD sample only.
* The gold sample is small (a few hundred sentences) -> wide confidence intervals; NE and OTHER are rare.
* Toxicity data: Egyptian Arabic only, strongly imbalanced classes, mostly Arabic script (little Franco) ->
  robustness on code-mixed text must be tested separately (see 08). Label noise / conflicting labels exist.
* Arabizi lookup: one-to-many mappings, spelling variation, mostly single words without context.
* Annotator / dialect bias: single dialect (Egyptian); results do not transfer automatically to other dialects.
"""
(RES_DIR / "dataset_limitations.md").write_text(LIMITS, encoding="utf-8")
print(LIMITS)

# ----------------------------------------------------------------------------- 6. splits
need = ["arzen_train.csv", "arzen_dev.csv", "arzen_test.csv", "tox_train.csv", "tox_dev.csv",
        "tox_test_orig.csv", "translit_train.csv", "translit_test.csv"]
if all((SPLIT_DIR / f).exists() for f in need) and not FORCE:
    print("\nSplit files already exist -> NOT regenerating (set FORCE_SPLITS=1 to overwrite).")
else:
    a = arzen_c.copy()
    a["group"] = a["GroundTruth_Arabic"].factorize()[0]
    i_tr, i_tmp = next(GroupShuffleSplit(1, test_size=0.20, random_state=SEED).split(a, groups=a["group"]))
    tr, tmp = a.iloc[i_tr].reset_index(drop=True), a.iloc[i_tmp].reset_index(drop=True)
    i_dev, i_te = next(GroupShuffleSplit(1, test_size=0.50, random_state=SEED).split(tmp, groups=tmp["group"]))
    dev, te = tmp.iloc[i_dev].reset_index(drop=True), tmp.iloc[i_te].reset_index(drop=True)
    assert not (set(tr.group) & set(dev.group)) and not (set(tr.group) & set(te.group)) and not (set(dev.group) & set(te.group))

    t_tr, t_dev = train_test_split(tox_train_c, test_size=0.10, random_state=SEED, stratify=tox_train_c["label"])
    assert not (set(t_tr["text"]) & set(tox_test_c["text"]))

    tz = translit_c.copy()
    tz["group"] = tz["Arabize"].astype(str).str.lower()
    j_tr, j_te = next(GroupShuffleSplit(1, test_size=0.10, random_state=SEED).split(tz, groups=tz["group"]))

    out = {"arzen_train.csv": tr, "arzen_dev.csv": dev, "arzen_test.csv": te,
           "tox_train.csv": t_tr.reset_index(drop=True), "tox_dev.csv": t_dev.reset_index(drop=True),
           "tox_test_orig.csv": tox_test_c, "translit_train.csv": tz.iloc[j_tr].reset_index(drop=True),
           "translit_test.csv": tz.iloc[j_te].reset_index(drop=True)}
    for f, d in out.items():
        d.to_csv(SPLIT_DIR / f, index=False, encoding="utf-8")
        print(f"saved {f}: {len(d)} rows")
print("\nDone.")
