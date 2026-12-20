"""Toxicity baselines: majority class and TF-IDF + Logistic Regression (word and char n-grams).
Evaluated on the SAME val/test splits as Model 2b and Model 3 (see 05_model2b_model3.py)."""
import os
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, accuracy_score

from cs_common import get_root, SEED, set_seed, load_tox

ROOT = get_root()
RES = ROOT / "reports" / "results"
set_seed()

tr_full, va, te, LABELS = load_tox(ROOT)
n_small = min(int(os.environ.get("TOX_MAX_TRAIN", 1500)), len(tr_full))
tr_small = tr_full.sample(n=n_small, random_state=SEED).reset_index(drop=True)   # same subsample as 05

systems = {
    "majority class": lambda: DummyClassifier(strategy="most_frequent"),
    "TF-IDF word 1-2gram + LogReg": lambda: make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced")),
    "TF-IDF char 2-5gram + LogReg": lambda: make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced")),
}

rows = []
for train_name, tr in [(f"train={len(tr_small)} (same as neural runs)", tr_small),
                       (f"train={len(tr_full)} (full)", tr_full)]:
    for name, make in systems.items():
        clf = make().fit(tr["text"], tr["label_id"])
        row = {"system": name, "train_data": train_name}
        for split_name, df in [("val", va), ("test", te)]:
            pred = clf.predict(df["text"])
            row[f"{split_name}_macro_f1"] = round(f1_score(df["label_id"], pred, average="macro", zero_division=0), 4)
            row[f"{split_name}_acc"] = round(accuracy_score(df["label_id"], pred), 4)
        rows.append(row)
        print(row)

out = pd.DataFrame(rows)
out.to_csv(RES / "baseline_tox.csv", index=False, encoding="utf-8")
print("\n", out.to_string(index=False))
print("\nsaved:", RES / "baseline_tox.csv")
