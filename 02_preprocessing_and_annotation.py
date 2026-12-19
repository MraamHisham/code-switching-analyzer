# -*- coding: utf-8 -*-
"""
02_preprocessing_and_annotation.py   (replaces the long debugging notebook)

What it does
  1. Validates gold_final.csv (schema, labels, duplicate keys, contiguous positions, empty tokens)
  2. DIAGNOSES the sent_id alignment problem: are gold (sent_id,pos) rows really the tokens of arzen_train[sent_id]?
  3. Finds which ArzEn split/column every gold sentence really comes from (no leakage into weak training)
  4. Measures how good the weak (heuristic) labels are against gold
  5. Builds + saves the lexicons (English vocab, Arabizi lookup) and reports Franco-normalisation coverage
  6. Saves gold_clean.csv + the fixed gold train/val/test split used by EVERY later script
  7. Optional: inter-annotator agreement (Cohen's kappa) if gold_annotator2.csv exists
"""
import re, json
from collections import Counter
import pandas as pd
import numpy as np

from cs_common import (get_root, set_seed, tokenize, sentence_key, build_lexicons, make_normalizer, weak_tag,
                       load_gold, gold_to_sentences, get_gold_splits, token_script, LABELS, is_franco_like)

set_seed()
ROOT = get_root()
SP, GD, RES = ROOT / "data" / "splits", ROOT / "data" / "gold", ROOT / "reports" / "results"

arzen = {k: pd.read_csv(SP / f"arzen_{k}.csv") for k in ["train", "dev", "test"]}
translit_train = pd.read_csv(SP / "translit_train.csv")
raw_gold = pd.read_csv(GD / "gold_final.csv")
print("gold_final.csv:", raw_gold.shape, raw_gold.columns.tolist())

# ----------------------------------------------------------------------------- 1. validation
problems = []
if raw_gold.duplicated(["sent_id", "pos"]).any():
    problems.append(f"{int(raw_gold.duplicated(['sent_id', 'pos']).sum())} duplicate (sent_id,pos) keys")
bad_lab = set(raw_gold["gold_tag"].dropna().astype(str).str.strip().str.upper()) - set(LABELS)
if bad_lab:
    problems.append(f"unexpected labels: {bad_lab}")
n_missing = int(raw_gold["gold_tag"].isna().sum())
if n_missing:
    problems.append(f"{n_missing} rows without gold_tag (they are dropped)")
gold = load_gold(GD / "gold_final.csv")
for sid, g in gold.groupby("sent_id"):
    if g["pos"].tolist() != list(range(len(g))):
        problems.append(f"sentence {sid}: positions are not contiguous 0..n-1"); break
print("validation problems:", problems or "none")
print("\nGold token labels:\n", gold["gold_tag"].value_counts().to_string())
print("gold sentences:", gold["sent_id"].nunique(), "| tokens:", len(gold))

# ----------------------------------------------------------------------------- 2. legacy alignment test
OLD = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)*|[\u0621-\u064A\u0671-\u06D3]+")
hit = tot = 0
for _, r in gold.iterrows():
    sid, pos = int(r.sent_id), int(r.pos)
    if sid >= len(arzen["train"]):
        tot += 1; continue
    row = arzen["train"].iloc[sid]
    src = row["CodeMixed_English"] if pd.notna(row.get("CodeMixed_English")) else row["CodeMixed_Arabic"]
    toks = OLD.findall(str(src).lower())
    tot += 1
    hit += int(pos < len(toks) and toks[pos] == str(r.token).lower())
rate = hit / max(tot, 1)
print(f"\n[ALIGNMENT TEST] gold token == arzen_train.iloc[sent_id] token at same pos: {rate:.1%} ({hit}/{tot})")
if rate < 0.9:
    print("  -> gold sent_ids do NOT index the current arzen_train. The old scripts glued gold tags onto the WRONG\n"
          "     sentences, which makes every reported F1 unreliable. All new scripts use gold_final.csv as a\n"
          "     standalone token table (tokens come from the gold file itself) -> no dependence on arzen indices.")

# ----------------------------------------------------------------------------- 3. where do gold sentences come from?
index = {}
for split, df in arzen.items():
    for col in ["CodeMixed_English", "CodeMixed_Arabic", "GroundTruth_English", "GroundTruth_Arabic"]:
        if col not in df.columns:
            continue
        for i, t in df[col].dropna().items():
            index.setdefault(sentence_key(tokenize(t)), []).append((split, col, i))
src_rows, found = [], Counter()
for sid, toks, _tags in gold_to_sentences(gold):
    hits = index.get(sentence_key(toks), [])
    splits_hit = sorted({h[0] for h in hits})
    found["unmatched" if not hits else "+".join(splits_hit)] += 1
    src_rows.append({"sent_id": sid, "n_tokens": len(toks), "matches": len(hits), "splits": "+".join(splits_hit),
                     "columns": "+".join(sorted({h[1] for h in hits}))})
pd.DataFrame(src_rows).to_csv(RES / "gold_alignment_report.csv", index=False)
print("\nGold sentence provenance:", dict(found))
print("(sentences found in dev/test are excluded from weak training automatically via sentence_key)")

# ----------------------------------------------------------------------------- 4. weak labels vs gold
lex = build_lexicons(arzen["train"], translit_train)
lex.to_json(ROOT / "models" / "lexicons.json")
print(f"\nLexicons saved: English vocab {len(lex.en_vocab)} words | Arabizi lookup {len(lex.franco)} entries")
gold["weak_tag"] = [weak_tag(t, p, lex) for t, p in zip(gold["token"], gold["pos"])]
print("\nWeak-vs-gold agreement: {:.1%}".format((gold["weak_tag"] == gold["gold_tag"]).mean()))
print(pd.crosstab(gold["gold_tag"], gold["weak_tag"], margins=True).to_string())

# ----------------------------------------------------------------------------- 5. suspicious gold rows (manual review list)
gold["script"] = gold["token"].map(token_script)
susp = gold[((gold.script == "arabic_script") & (gold.gold_tag == "EN")) |
            ((gold.script == "other") & gold.gold_tag.isin(["AR", "EN"])) |
            ((gold.script == "latin") & (gold.gold_tag == "EN") & gold.token.str.lower().map(lambda w: is_franco_like(w)))]
susp.to_csv(RES / "gold_suspicious.csv", index=False)
print(f"\n{len(susp)} gold rows look suspicious (e.g. Arabic-script token tagged EN) -> review reports/results/gold_suspicious.csv")

# ----------------------------------------------------------------------------- 6. Franco normalisation report
latin = gold[gold.script == "latin"].copy()
smart, naive = make_normalizer("smart", lex), make_normalizer("naive", lex)
latin["smart"], latin["naive"] = latin["token"].map(smart), latin["token"].map(naive)
changed_smart = (latin["smart"] != latin["token"])
changed_naive = (latin["naive"] != latin["token"])
print("\nFranco normalisation on gold LATIN tokens")
print(" gold=AR (true Franco): normalised by smart rule {:.1%}".format(changed_smart[latin.gold_tag == "AR"].mean()))
print(" gold=EN (English)    : wrongly changed by smart {:.1%} | by naive {:.1%}".format(
    changed_smart[latin.gold_tag == "EN"].mean(), changed_naive[latin.gold_tag == "EN"].mean()))
print(latin[latin.gold_tag == "AR"][["token", "smart"]].drop_duplicates().head(15).to_string(index=False))
demo = ["el movie كانت gamda gedan", "3ayez 7aga fel Cairo 2026 !!!", "ana mesh 3arf keda"]
for s in demo:
    toks = tokenize(s)
    print(s, "->", " ".join((smart(t) if smart else t) for t in toks))

# ----------------------------------------------------------------------------- 7. save clean gold + fixed split
gold[["sent_id", "pos", "token", "gold_tag"]].to_csv(GD / "gold_clean.csv", index=False)
sents = gold_to_sentences(gold)
split = get_gold_splits(ROOT, sents)
lab = {k: Counter(t for s in sents if s[0] in v for t in s[2]) for k, v in split.items()}
print("\nGold split (sentences):", {k: len(v) for k, v in split.items()})
print(pd.DataFrame(lab).fillna(0).astype(int).to_string())

# ----------------------------------------------------------------------------- 8. inter-annotator agreement
a2 = GD / "gold_annotator2.csv"
if a2.exists():
    from sklearn.metrics import cohen_kappa_score
    g2 = load_gold(a2)
    m = gold.merge(g2[["sent_id", "pos", "gold_tag"]], on=["sent_id", "pos"], suffixes=("_a1", "_a2"))
    kappa = cohen_kappa_score(m.gold_tag_a1, m.gold_tag_a2)
    print(f"\nInter-annotator agreement on {len(m)} tokens: Cohen's kappa = {kappa:.3f} | raw agreement = "
          f"{(m.gold_tag_a1 == m.gold_tag_a2).mean():.1%}")
    (RES / "iaa.json").write_text(json.dumps({"n_tokens": len(m), "kappa": kappa}))
else:
    print("\nIAA: put a SECOND annotator's labels for ~15-20% of the sentences in data/gold/gold_annotator2.csv "
          "(same columns) and re-run this script to get Cohen's kappa. Do NOT invent this number.")
