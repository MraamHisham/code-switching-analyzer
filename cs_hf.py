# -*- coding: utf-8 -*-
"""cs_hf.py - HuggingFace (mBERT) helpers shared by scripts 04, 05, 07, 08 and the Streamlit app."""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from cs_common import LABELS, LABEL2ID, ID2LABEL, OTHER_RE, token_script

MODEL_NAME = "bert-base-multilingual-cased"


class SubwordDataset(Dataset):
    """
    Word-level tags -> sub-word labels. Only the FIRST sub-token of each word carries the label,
    the other pieces and [CLS]/[SEP]/padding get -100 (ignored by the loss).
    `normalizer` (optional) rewrites the word BEFORE sub-word tokenisation (Franco normalisation ablation).
    """
    def __init__(self, sents, tokenizer, max_len=96, normalizer=None):
        self.items = [(sid, toks, [normalizer(t) for t in toks] if normalizer else toks, tags)
                      for sid, toks, tags in sents if toks]
        self.tok, self.max_len = tokenizer, max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        _, _, words, tags = self.items[i]
        enc = self.tok(words, is_split_into_words=True, truncation=True, max_length=self.max_len,
                       padding="max_length")
        labels, prev = [], None
        for wid in enc.word_ids():
            if wid is None or wid == prev:
                labels.append(-100)
            else:
                labels.append(LABEL2ID.get(tags[wid], -100))
            prev = wid
        return {"input_ids": torch.tensor(enc["input_ids"]),
                "attention_mask": torch.tensor(enc["attention_mask"]),
                "labels": torch.tensor(labels)}


class ToxDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=128):
        self.t, self.y, self.tok, self.L = df["text"].tolist(), df["label_id"].tolist(), tokenizer, max_len

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        e = self.tok(self.t[i], truncation=True, max_length=self.L, padding="max_length", return_tensors="pt")
        return {"input_ids": e["input_ids"].squeeze(0), "attention_mask": e["attention_mask"].squeeze(0),
                "labels": torch.tensor(self.y[i])}


class MultiTaskModel(nn.Module):
    """Model 3: ONE shared mBERT encoder, TWO heads (token-level language ID + sentence-level toxicity)."""
    def __init__(self, num_tox, model_name=MODEL_NAME, num_lang=len(LABELS), dropout=0.1):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(model_name)
        h = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.lang_head = nn.Linear(h, num_lang)
        self.tox_head = nn.Linear(h, num_tox)

    def forward(self, input_ids, attention_mask, task):
        seq = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if task == "lang":
            return self.lang_head(self.drop(seq))                 # (b, t, 4)
        return self.tox_head(self.drop(seq[:, 0, :]))             # [CLS] -> (b, n_tox)


@torch.no_grad()
def predict_words(forward_fn, tokenizer, sentences, device, max_len=128, batch=32, normalizer=None):
    """
    sentences: list of word lists. forward_fn(input_ids, attention_mask) -> logits (b, t, 4).
    Returns for each sentence a list of (tag, confidence). Word prediction = prediction of its FIRST sub-token.
    """
    out = []
    for s in range(0, len(sentences), batch):
        chunk = sentences[s:s + batch]
        inp = [[normalizer(w) if normalizer else w for w in ws] for ws in chunk]
        enc = tokenizer(inp, is_split_into_words=True, truncation=True, max_length=max_len,
                        padding=True, return_tensors="pt")
        probs = torch.softmax(forward_fn(enc["input_ids"].to(device), enc["attention_mask"].to(device)), -1).cpu().numpy()
        for bi, ws in enumerate(chunk):
            first = {}
            for ti, wid in enumerate(enc.word_ids(batch_index=bi)):
                if wid is not None and wid not in first:
                    first[wid] = ti
            res = []
            for wi, w in enumerate(ws):
                if wi in first:
                    p = probs[bi, first[wi]]
                    res.append((ID2LABEL[int(p.argmax())], float(p.max())))
                else:                                         # truncated / produced no sub-token
                    res.append(("OTHER" if OTHER_RE.match(w) else "EN", 0.0))
            out.append(res)
    return out


def predictions_to_df(sents, preds, pred_col):
    rows = []
    for (sid, toks, tags), pr in zip(sents, preds):
        for pos, (t, g, (p, c)) in enumerate(zip(toks, tags, pr)):
            rows.append({"sent_id": sid, "pos": pos, "token": t, "gold_tag": g, pred_col: p, "conf": c})
    return pd.DataFrame(rows)


def fragmentation_report(tokenizer, tokens, tags):
    """How many WordPieces does mBERT need per word? (Arabic script vs Franco vs English)."""
    rows = []
    for t, g in zip(tokens, tags):
        n = len(tokenizer.tokenize(t))
        if token_script(t) == "arabic_script":
            grp = "arabic_script"
        elif token_script(t) == "latin":
            grp = "latin_franco(AR)" if g == "AR" else "latin_english(EN)" if g == "EN" else "latin_other"
        else:
            grp = "other"
        rows.append({"group": grp, "n_wordpieces": n})
    df = pd.DataFrame(rows)
    return df.groupby("group")["n_wordpieces"].agg(["count", "mean", "median", "max"]).round(2).reset_index()


DEMO_WORDS = ["3ayez", "7aga", "fel", "movie", "كانت", "gamda", "gedan", "عايز", "حاجة", "mesh", "keda", "Cairo"]
