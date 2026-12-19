# -*- coding: utf-8 -*-
"""
cs_torch.py - Transformer implemented FROM SCRATCH in PyTorch (Model 1) + the shared training routine.

Implemented by hand (no nn.Transformer*, no nn.MultiheadAttention):
  * scaled dot-product attention          * multi-head attention (self- and cross-attention)
  * padding mask + causal (look-ahead) mask
  * sinusoidal positional encoding        * position-wise feed-forward, residual + LayerNorm
  * EncoderLayer / Encoder                * DecoderLayer / Decoder (masked self-attn + cross-attn)
  * TransformerTagger  (encoder + linear head, optional char-CNN)  <- what Model 1 uses for tagging
Only torch primitives (Linear, Embedding, LayerNorm, Dropout, Conv1d, softmax, matmul) are used.
"""
from __future__ import annotations
import math, time, copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from collections import Counter

from cs_common import (LABELS, LABEL2ID, ID2LABEL, PAD, UNK, set_seed, get_device,
                       lang_metrics, make_normalizer)

NEG_INF = -1e9


# ----------------------------------------------------------------------------- masks + attention
def padding_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """(b, t) with 1 = real token  ->  (b, 1, 1, t) broadcastable over heads and query positions."""
    return attention_mask.unsqueeze(1).unsqueeze(2)


def causal_mask(t: int, device=None) -> torch.Tensor:
    """(1, 1, t, t) lower-triangular: position i may attend only to positions <= i."""
    return torch.tril(torch.ones(t, t, device=device)).unsqueeze(0).unsqueeze(0)


def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """softmax(QK^T / sqrt(d_k)) V.  mask: 1 = keep, 0 = block."""
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(mask == 0, NEG_INF)
    attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        attn = dropout(attn)
    return torch.matmul(attn, v), attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model, self.h, self.dk = d_model, n_heads, d_model // n_heads
        self.wq, self.wk = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.wv, self.wo = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.last_attn = None
        self.store_attn = False   # set True to keep attention maps for visualisation

    def _split(self, x):                                  # (b,t,d) -> (b,h,t,dk)
        b, t, _ = x.shape
        return x.view(b, t, self.h, self.dk).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        q, k, v = self._split(self.wq(query)), self._split(self.wk(key)), self._split(self.wv(value))
        out, attn = scaled_dot_product_attention(q, k, v, mask, self.drop)
        if self.store_attn:
            self.last_attn = attn.detach()
        b, _, t, _ = out.shape
        return self.wo(out.transpose(1, 2).contiguous().view(b, t, self.d_model))


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal encoding: PE(pos,2i)=sin(pos/10000^(2i/d)), PE(pos,2i+1)=cos(...)."""
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.n1, self.n2, self.drop = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = self.n1(x + self.drop(self.attn(x, x, x, mask)))     # self-attention + residual + norm
        return self.n2(x + self.drop(self.ff(x)))                # feed-forward  + residual + norm


class Encoder(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, n_layers, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return x


class DecoderLayer(nn.Module):
    """masked self-attention -> cross-attention over encoder output -> feed-forward."""
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, y, enc_out, tgt_mask=None, src_mask=None):
        y = self.n1(y + self.drop(self.self_attn(y, y, y, tgt_mask)))
        y = self.n2(y + self.drop(self.cross_attn(y, enc_out, enc_out, src_mask)))
        return self.n3(y + self.drop(self.ff(y)))


class Decoder(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, n_layers, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])

    def forward(self, y, enc_out, tgt_mask=None, src_mask=None):
        for layer in self.layers:
            y = layer(y, enc_out, tgt_mask, src_mask)
        return y


class TransformerSeq2Seq(nn.Module):
    """Complete encoder-decoder Transformer (not needed for tagging, kept to show all components work)."""
    def __init__(self, src_vocab, tgt_vocab, d_model=64, n_heads=4, d_ff=128, n_layers=2, dropout=0.1, max_len=128):
        super().__init__()
        self.src_emb, self.tgt_emb = nn.Embedding(src_vocab, d_model, padding_idx=PAD), nn.Embedding(tgt_vocab, d_model, padding_idx=PAD)
        self.pe = PositionalEncoding(d_model, max_len)
        self.encoder = Encoder(d_model, n_heads, d_ff, n_layers, dropout)
        self.decoder = Decoder(d_model, n_heads, d_ff, n_layers, dropout)
        self.out = nn.Linear(d_model, tgt_vocab)
        self.scale = math.sqrt(d_model)

    def forward(self, src, tgt, src_pad=None, tgt_pad=None):
        src_pad = (src != PAD).long() if src_pad is None else src_pad
        tgt_pad = (tgt != PAD).long() if tgt_pad is None else tgt_pad
        src_mask = padding_mask(src_pad)
        tgt_mask = padding_mask(tgt_pad) * causal_mask(tgt.size(1), tgt.device)
        enc = self.encoder(self.pe(self.src_emb(src) * self.scale), src_mask)
        dec = self.decoder(self.pe(self.tgt_emb(tgt) * self.scale), enc, tgt_mask, src_mask)
        return self.out(dec)


def selftest():
    """Sanity checks that prove masks/attention behave correctly (run this in the notebook / viva)."""
    torch.manual_seed(0)
    m = TransformerSeq2Seq(50, 50, d_model=32, n_heads=4, n_layers=2, dropout=0.0).eval()
    src, tgt = torch.randint(2, 50, (2, 7)), torch.randint(2, 50, (2, 6))
    out1 = m(src, tgt)
    tgt2 = tgt.clone(); tgt2[:, -1] = (tgt2[:, -1] + 1) % 48 + 2          # change only the LAST target token
    out2 = m(src, tgt2)
    assert out1.shape == (2, 6, 50)
    assert torch.allclose(out1[:, :-1], out2[:, :-1], atol=1e-5), "causal mask leaks the future!"
    q = torch.randn(1, 2, 4, 8); k = torch.randn(1, 2, 4, 8); v = torch.randn(1, 2, 4, 8)
    _, attn = scaled_dot_product_attention(q, k, v, torch.tensor([1, 1, 0, 0]).view(1, 1, 1, 4))
    assert attn[..., 2:].abs().max() < 1e-6 and torch.allclose(attn.sum(-1), torch.ones(1, 2, 4))
    print("selftest OK: shapes, causal mask, padding mask, softmax rows sum to 1")


# ----------------------------------------------------------------------------- Model 1 (tagger)
class CharCNN(nn.Module):
    """Character-level word encoder: embeddings -> conv (k=2,3,4) -> max-pool over characters."""
    def __init__(self, n_chars, char_dim=32, filters=32, kernels=(2, 3, 4)):
        super().__init__()
        self.emb = nn.Embedding(n_chars, char_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(char_dim, filters, k, padding=k // 2) for k in kernels])
        self.out_dim = filters * len(kernels)

    def forward(self, char_ids):                          # (b, t, c)
        b, t, c = char_ids.shape
        x = self.emb(char_ids.view(b * t, c)).transpose(1, 2)
        feats = [F.relu(conv(x)).max(dim=-1).values for conv in self.convs]
        return torch.cat(feats, dim=-1).view(b, t, -1)


class TransformerTagger(nn.Module):
    def __init__(self, vocab_size, num_labels=4, char_vocab_size=None, d_model=128, n_heads=4,
                 n_layers=2, d_ff=256, dropout=0.2, max_len=96, use_chars=False, **_):
        super().__init__()
        self.use_chars = use_chars
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        if use_chars:
            self.char_cnn = CharCNN(char_vocab_size)
            self.fuse = nn.Linear(d_model + self.char_cnn.out_dim, d_model)
        self.pe = PositionalEncoding(d_model, max_len)
        self.drop = nn.Dropout(dropout)
        self.encoder = Encoder(d_model, n_heads, d_ff, n_layers, dropout)
        self.head = nn.Linear(d_model, num_labels)
        self.scale = math.sqrt(d_model)

    def forward(self, input_ids, attention_mask, char_ids=None):
        x = self.tok(input_ids) * self.scale
        if self.use_chars:
            x = self.fuse(torch.cat([x, self.char_cnn(char_ids)], dim=-1))
        x = self.drop(self.pe(x))
        return self.head(self.encoder(x, padding_mask(attention_mask)))


# ----------------------------------------------------------------------------- data
def build_vocab(token_lists, min_freq=2):
    c = Counter(t.lower() for toks in token_lists for t in toks)
    v = {"<pad>": PAD, "<unk>": UNK}
    for w, f in c.items():
        if f >= min_freq and w not in v:
            v[w] = len(v)
    return v


def build_char_vocab(token_lists, min_freq=2):
    c = Counter(ch for toks in token_lists for t in toks for ch in t)
    v = {"<pad>": 0, "<unk>": 1}
    for ch, f in c.items():
        if f >= min_freq and ch not in v:
            v[ch] = len(v)
    return v


class TagDataset(Dataset):
    """sents = [(sent_id, tokens, tags)] ; `normalizer` (optional) is applied to the MODEL INPUT only."""
    def __init__(self, sents, vocab, char_vocab=None, max_len=96, max_chars=20, normalizer=None):
        self.items = [(sid, toks, [normalizer(t) for t in toks] if normalizer else toks, tags)
                      for sid, toks, tags in sents]
        self.vocab, self.char_vocab, self.max_len, self.max_chars = vocab, char_vocab, max_len, max_chars

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        _, _, inp, tags = self.items[i]
        L = self.max_len
        ids = [self.vocab.get(t.lower(), UNK) for t in inp][:L]
        labs = [LABEL2ID.get(g, -100) for g in tags][:L]
        n, pad = len(ids), L - len(ids)
        out = {"input_ids": torch.tensor(ids + [PAD] * pad),
               "attention_mask": torch.tensor([1] * n + [0] * pad),
               "labels": torch.tensor(labs + [-100] * pad),
               "idx": torch.tensor(i)}
        if self.char_vocab is not None:
            C = self.max_chars
            rows = []
            for t in inp[:L]:
                r = [self.char_vocab.get(ch, 1) for ch in t][:C]
                rows.append(r + [0] * (C - len(r)))
            rows += [[0] * C] * pad
            out["char_ids"] = torch.tensor(rows)
        return out


DEFAULT_CFG = dict(d_model=128, n_heads=4, n_layers=2, d_ff=256, dropout=0.2, lr=5e-4, weight_decay=1e-4,
                   epochs=12, patience=3, batch_size=32, max_len=96, min_freq=2, max_chars=20,
                   use_chars=False, franco=None, gold_oversample=5, class_weights=True)


def _forward(model, b, device):
    ch = b.get("char_ids")
    return model(b["input_ids"].to(device), b["attention_mask"].to(device),
                 ch.to(device) if ch is not None else None)


@torch.no_grad()
def evaluate(model, loader, ds, criterion, device):
    """Returns (loss, per-token DataFrame with gold_tag/pred aligned to the original tokens)."""
    model.eval()
    tot, cnt, preds_by_idx = 0.0, 0, {}
    for b in loader:
        logits = _forward(model, b, device)
        tot += criterion(logits.view(-1, logits.size(-1)), b["labels"].to(device).view(-1)).item()
        cnt += 1
        p = logits.argmax(-1).cpu().numpy()
        for row, i in zip(p, b["idx"].tolist()):
            preds_by_idx[i] = row
    rows = []
    for i, (sid, toks, _, tags) in enumerate(ds.items):
        row = preds_by_idx[i]
        for pos, (t, g) in enumerate(zip(toks, tags)):
            pred = ID2LABEL[int(row[pos])] if pos < ds.max_len else "EN"      # truncated tail -> majority
            rows.append({"sent_id": sid, "pos": pos, "token": t, "gold_tag": g, "pred": pred})
    return tot / max(cnt, 1), pd.DataFrame(rows)


def run_tagger_experiment(cfg, weak, gold_train, gold_val, gold_test, lex=None, seed=42, verbose=True):
    """
    One complete, reproducible training run. Used by 03 (Model 1) AND 06 (ablations) so that the
    architecture / data / budget are identical and only the ablated switch differs.
    """
    cfg = {**DEFAULT_CFG, **cfg}
    set_seed(seed)
    device = get_device()
    norm = make_normalizer(cfg["franco"], lex)
    train = list(weak) + list(gold_train) * int(cfg["gold_oversample"])
    nt = lambda ss: [[norm(t) if norm else t for t in s[1]] for s in ss]
    vocab = build_vocab(nt(train), cfg["min_freq"])
    char_vocab = build_char_vocab(nt(train)) if cfg["use_chars"] else None
    mk = lambda ss: TagDataset(ss, vocab, char_vocab, cfg["max_len"], cfg["max_chars"], norm)
    ds_tr, ds_va, ds_te = mk(train), mk(gold_val), mk(gold_test)
    ld_tr = DataLoader(ds_tr, batch_size=cfg["batch_size"], shuffle=True,
                       generator=torch.Generator().manual_seed(seed))
    ld_va, ld_te = DataLoader(ds_va, batch_size=64), DataLoader(ds_te, batch_size=64)

    model = TransformerTagger(len(vocab), len(LABELS), char_vocab_size=len(char_vocab) if char_vocab else None,
                              **{k: cfg[k] for k in ["d_model", "n_heads", "n_layers", "d_ff", "dropout",
                                                     "max_len", "use_chars"]}).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    if cfg["class_weights"]:
        cnt = Counter(g for s in train for g in s[2])
        w = torch.tensor([min(sum(cnt.values()) / (len(LABELS) * max(cnt.get(l, 1), 1)), 20.0) for l in LABELS],
                         dtype=torch.float)
    else:
        w = None
    train_crit = nn.CrossEntropyLoss(ignore_index=-100, weight=w.to(device) if w is not None else None)
    eval_crit = nn.CrossEntropyLoss(ignore_index=-100)           # unweighted loss for val curves
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    hist = {"train_loss": [], "val_loss": [], "val_f1": []}
    best, best_state, bad, best_ep = -1.0, None, 0, 0
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        model.train(); tot = 0.0
        for b in ld_tr:
            opt.zero_grad()
            logits = _forward(model, b, device)
            loss = train_crit(logits.view(-1, logits.size(-1)), b["labels"].to(device).view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item()
        vloss, vdf = evaluate(model, ld_va, ds_va, eval_crit, device)
        vf1 = lang_metrics(vdf.gold_tag, vdf.pred)["macro_f1"]
        hist["train_loss"].append(tot / len(ld_tr)); hist["val_loss"].append(vloss); hist["val_f1"].append(vf1)
        if verbose:
            print(f"epoch {ep+1:02d} | train {hist['train_loss'][-1]:.4f} | val_loss {vloss:.4f} | gold_val_f1 {vf1:.4f}")
        if vf1 > best:
            best, best_ep, bad = vf1, ep + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                if verbose: print("early stopping")
                break
    minutes = (time.time() - t0) / 60
    model.load_state_dict(best_state)
    _, val_df = evaluate(model, ld_va, ds_va, eval_crit, device)
    _, test_df = evaluate(model, ld_te, ds_te, eval_crit, device)
    return dict(cfg=cfg, vocab=vocab, char_vocab=char_vocab, state=best_state, history=hist, best_epoch=best_ep,
                val_df=val_df, test_df=test_df, params=n_params, minutes=minutes, device=str(device),
                val_f1=best, test_metrics=lang_metrics(test_df.gold_tag, test_df.pred))


if __name__ == "__main__":
    selftest()
