# -*- coding: utf-8 -*-
"""
08_bonus_research.py   (Research bonus, Option 1)

A. Robustness study  - swap words with their TRANSLATIONS at controlled rates and measure the degradation.
   Fixes vs the old bonus: the old code replaced Arabic words by the constant "the" (not a translation) and kept
   the OLD gold label, so the metric was meaningless. Here a swapped word becomes its real translation AND its gold
   tag is updated (AR->EN or EN->AR). The effective swap ratio is reported because lexicon coverage is limited.
B. Toxicity robustness - same swapping applied to the toxicity test texts (Model 2b and Model 3).
C. Zero-shot transfer  - models trained on Arabic-English are tested on Hindi-English / Spanish-English (LinCE
   validation split; LinCE test labels are hidden). "AR" slot = the non-English language (L2).
D. Dataset release     - see ANNOTATION_GUIDELINES.md and the Cohen's-kappa hook at the end of script 02.
Each part is skipped with a message when its model files are missing.
"""
import json, os, random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from cs_common import (get_root, set_seed, get_device, load_context, load_tox, lang_metrics, make_normalizer, tokenize,
                       ARABIC_RE, LATIN_RE, LABELS, LABEL2ID, ID2LABEL)

ROOT, DEVICE = get_root(), get_device()
RES, MODELS, FIG = ROOT / "reports" / "results", ROOT / "models", ROOT / "reports" / "figures"
RATES, SEEDS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0], [42, 43, 44]
ctx = load_context(ROOT, verbose=False)

# ------------------------------------------------------------------ small AR<->EN lexicon (extend it for better coverage)
_PAIRS = """كتاب book|بيت house|عربية car|مدرسة school|شغل work|فلوس money|صاحبي friend|صديق friend|ولد boy|بنت girl
ماما mom|بابا dad|اكل food|مية water|ماء water|شمس sun|قمر moon|يوم day|ليل night|صباح morning|مساء evening|سنة year
شهر month|اسبوع week|ساعة hour|وقت time|مكان place|ناس people|حب love|حرب war|سلام peace|كبير big|صغير small
جديد new|قديم old|حلو nice|وحش bad|كويس good|جميل beautiful|سريع fast|بطيء slow|سهل easy|صعب hard|غالي expensive
رخيص cheap|مدينة city|بلد country|شارع street|محل shop|مطعم restaurant|سوق market|فيلم movie|اغنية song|لعبة game
كورة ball|مباراة match|تليفون phone|كمبيوتر computer|رسالة message|صورة picture|حكومة government|رئيس president
مدرس teacher|طالب student|دكتور doctor|مستشفى hospital|دواء medicine|قهوة coffee|شاي tea|عيش bread|لحمة meat
فراخ chicken|سمك fish|فاكهة fruit|خضار vegetables|اسود black|ابيض white|احمر red|ازرق blue|اخضر green|راح went
جه came|قال said|شاف saw|عمل did|كل eat|شرب drink|نام sleep|كتب wrote|فهم understand|عرف know|اسم name|سؤال question
جواب answer|مشكلة problem|فكرة idea|حاجة thing|كلمة word|قصة story|رحلة trip|سفر travel|مطار airport|فندق hotel"""
AR2EN = {p.split()[0]: p.split()[1] for p in _PAIRS.replace("\n", "|").split("|") if len(p.split()) == 2}
EN2AR = {v: k for k, v in AR2EN.items()}
print(f"swap lexicon: {len(AR2EN)} pairs")


def swap_tokens(toks, tags, rate, rng, direction="both"):
    nt, ng, n = [], [], 0
    for t, g in zip(toks, tags):
        if direction in ("ar2en", "both") and g == "AR" and ARABIC_RE.search(t) and t in AR2EN and rng.random() < rate:
            nt.append(AR2EN[t]); ng.append("EN"); n += 1
        elif direction in ("en2ar", "both") and g == "EN" and LATIN_RE.search(t) and t.lower() in EN2AR and rng.random() < rate:
            nt.append(EN2AR[t.lower()]); ng.append("AR"); n += 1
        else:
            nt.append(t); ng.append(g)
    return nt, ng, n


# ------------------------------------------------------------------ predictors  (list[list[str]] -> list[list[str]])
def load_model1():
    p, v = MODELS / "model1_scratch.pt", MODELS / "model1_vocab.json"
    if not (p.exists() and v.exists()):
        return None
    from cs_torch import TransformerTagger, TagDataset, evaluate
    import torch.nn as nn
    meta = json.loads(v.read_text(encoding="utf-8")); cfg = meta["cfg"]
    model = TransformerTagger(len(meta["vocab"]), 4, char_vocab_size=len(meta["char_vocab"]) if meta["char_vocab"] else None, **cfg).to(DEVICE)
    model.load_state_dict(torch.load(p, map_location=DEVICE)); model.eval()
    norm = make_normalizer(cfg.get("franco"), ctx.lex)

    def predict(sents):
        ds = TagDataset([(i, t, ["EN"] * len(t)) for i, t in enumerate(sents)], meta["vocab"], meta["char_vocab"],
                        cfg["max_len"], cfg["max_chars"], norm)
        _, df = evaluate(model, DataLoader(ds, batch_size=64), ds, nn.CrossEntropyLoss(ignore_index=-100), DEVICE)
        return [g["pred"].tolist() for _, g in df.groupby("sent_id", sort=True)]
    return predict


def load_mbert_lang(ckpt="model2_mbert.pt"):
    p = MODELS / ckpt
    if not p.exists():
        return None
    from transformers import AutoTokenizer, AutoModelForTokenClassification
    from cs_hf import predict_words, MODEL_NAME
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME, num_labels=4).to(DEVICE)
    model.load_state_dict(torch.load(p, map_location=DEVICE)); model.eval()
    return lambda sents: [[t for t, _ in r] for r in predict_words(lambda i, a: model(input_ids=i, attention_mask=a).logits, tok, sents, DEVICE)]


# ------------------------------------------------------------------ A. language-ID robustness
held_out = ctx.gold_val + ctx.gold_test                  # never used for training
rows = []
for mname, loader in [("Model 1 (scratch)", load_model1), ("Model 2a (mBERT)", load_mbert_lang)]:
    predict = loader()
    if predict is None:
        print(f"[A] skipping {mname}: model files not found"); continue
    for direction in ["ar2en", "en2ar", "both"]:
        for rate in RATES:
            for seed in SEEDS if rate not in (0.0,) else SEEDS[:1]:
                rng = random.Random(seed)
                toks, golds, nsw, ntot = [], [], 0, 0
                for _, t, g in held_out:
                    a, b, n = swap_tokens(t, g, rate, rng, direction)
                    toks.append(a); golds.append(b); nsw += n; ntot += len(t)
                preds = predict(toks)
                yt = [x for g in golds for x in g]; yp = [x for p in preds for x in p]
                m = lang_metrics(yt, yp)
                rows.append({"model": mname, "direction": direction, "rate": rate, "seed": seed,
                             "effective_swap_ratio": round(nsw / max(ntot, 1), 4), "macro_f1": round(m["macro_f1"], 4),
                             "accuracy": round(m["accuracy"], 4)})
    print(f"[A] {mname} done")
if rows:
    rb = pd.DataFrame(rows)
    rb.to_csv(RES / "robustness_results_raw.csv", index=False)
    s = rb.groupby(["model", "direction", "rate"]).agg(effective_swap_ratio=("effective_swap_ratio", "mean"),
                                                         macro_f1=("macro_f1", "mean"), std=("macro_f1", "std")).round(4).reset_index()
    s.to_csv(RES / "robustness_results.csv", index=False)
    print("\nROBUSTNESS (lang-ID)\n", s.to_string(index=False))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for a, d in zip(ax, ["ar2en", "en2ar", "both"]):
        for mname, g in s[s.direction == d].groupby("model"):
            a.errorbar(g.rate, g.macro_f1, yerr=g["std"].fillna(0), marker="o", label=mname)
        a.set_title(f"swap direction: {d}"); a.set_xlabel("swap rate (applied to eligible words)"); a.legend()
    ax[0].set_ylabel("macro-F1"); plt.tight_layout(); plt.savefig(FIG / "robustness_curves.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ B. toxicity robustness
def tox_predictors():
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        from cs_hf import MultiTaskModel, MODEL_NAME
        labels = json.loads((MODELS / "tox_labels.json").read_text(encoding="utf-8"))["labels"]
    except Exception as e:
        print("[B] skipped:", e); return {}, []
    tok, out = AutoTokenizer.from_pretrained(MODEL_NAME), {}
    if (MODELS / "model2b_tox.pt").exists():
        m = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(labels)).to(DEVICE)
        m.load_state_dict(torch.load(MODELS / "model2b_tox.pt", map_location=DEVICE)); m.eval()
        out["Model 2b"] = lambda i, a: m(input_ids=i, attention_mask=a).logits
    if (MODELS / "model3_multitask.pt").exists():
        m3 = MultiTaskModel(len(labels)).to(DEVICE)
        m3.load_state_dict(torch.load(MODELS / "model3_multitask.pt", map_location=DEVICE)); m3.eval()
        out["Model 3"] = lambda i, a: m3(i, a, task="tox")
    return {k: (v, tok) for k, v in out.items()}, labels


preds_fn, TOX_LABELS = tox_predictors()
if preds_fn:
    _, _, tox_te, _ = load_tox(ROOT)
    tox_te = tox_te.sample(n=min(1500, len(tox_te)), random_state=42).reset_index(drop=True)
    trows = []
    for mname, (fn, tok) in preds_fn.items():
        for rate in RATES:
            for seed in SEEDS if rate else SEEDS[:1]:
                rng, texts, nsw, ntot = random.Random(seed), [], 0, 0
                for t in tox_te["text"]:
                    toks = tokenize(t)
                    a, _, n = swap_tokens(toks, ["AR" if ARABIC_RE.search(w) else "EN" for w in toks], rate, rng, "ar2en")
                    texts.append(" ".join(a)); nsw += n; ntot += len(toks)
                preds = []
                with torch.no_grad():
                    for s in range(0, len(texts), 64):
                        e = tok(texts[s:s + 64], truncation=True, max_length=128, padding=True, return_tensors="pt")
                        preds += fn(e["input_ids"].to(DEVICE), e["attention_mask"].to(DEVICE)).argmax(-1).cpu().tolist()
                trows.append({"model": mname, "rate": rate, "seed": seed, "effective_swap_ratio": round(nsw / max(ntot, 1), 4),
                              "macro_f1": round(f1_score(tox_te["label_id"], preds, average="macro", zero_division=0), 4)})
    tr = pd.DataFrame(trows)
    tr.groupby(["model", "rate"]).agg(effective_swap_ratio=("effective_swap_ratio", "mean"), macro_f1=("macro_f1", "mean"),
                                      std=("macro_f1", "std")).round(4).reset_index().to_csv(RES / "tox_robustness_results.csv", index=False)
    print("\nROBUSTNESS (toxicity)\n", pd.read_csv(RES / "tox_robustness_results.csv").to_string(index=False))

# ------------------------------------------------------------------ C. zero-shot transfer (LinCE)
LINCE_MAP = {"lang1": "EN", "lang2": "AR", "ne": "NE", "other": "OTHER", "mixed": "OTHER", "ambiguous": "OTHER",
             "fw": "OTHER", "unk": "OTHER"}          # lang2 = Hindi / Spanish  ->  occupies the non-English ("AR") slot
zs_rows = []
try:
    from datasets import load_dataset
    for cfg_name, pair in [("lid_hineng", "Hindi-English"), ("lid_spaeng", "Spanish-English")]:
        try:
            ds = load_dataset("lince", cfg_name, split="validation", trust_remote_code=True)
        except Exception as e:
            print(f"[C] could not load LinCE {cfg_name}: {str(e)[:120]}  (install datasets<3 or download LinCE manually)")
            continue
        sents = [(i, list(r["words"]), [LINCE_MAP.get(l, "OTHER") for l in r["lid"]]) for i, r in enumerate(ds)][:1500]
        for mname, loader in [("Model 1 (scratch)", load_model1), ("Model 2a (mBERT)", load_mbert_lang)]:
            predict = loader()
            if predict is None:
                continue
            preds = predict([s[1] for s in sents])
            yt, yp = [x for s in sents for x in s[2]], [x for p in preds for x in p]
            m = lang_metrics(yt, yp)
            zs_rows.append({"pair": pair, "model": mname, "n_tokens": m["n_tokens"], "macro_f1": round(m["macro_f1"], 4),
                            "accuracy": round(m["accuracy"], 4), "f1_EN": round(m["f1_EN"], 3), "f1_L2(AR slot)": round(m["f1_AR"], 3),
                            "f1_NE": round(m["f1_NE"], 3), "f1_OTHER": round(m["f1_OTHER"], 3)})
except Exception as e:
    print("[C] skipped:", e)
if zs_rows:
    zs = pd.DataFrame(zs_rows); zs.to_csv(RES / "zero_shot_results.csv", index=False)
    print("\nZERO-SHOT TRANSFER\n", zs.to_string(index=False))
    print("Discuss: mBERT transfers because Latin/Devanagari script + shared multilingual pre-training; Model 1 sees almost only <unk>.")
