# -*- coding: utf-8 -*-
"""
cs_common.py  -  shared utilities for the Cross-Lingual Code-Switching Analyzer.

Everything that must be IDENTICAL across Model 1 / Model 2 / Model 3 / ablations lives here:
tokenisation, weak labelling, Franco normalisation, gold loading + splitting, metrics.
No torch import at module level, so it is cheap to import from anywhere.
"""
from __future__ import annotations

import os, re, json, random, unicodedata, subprocess, sys, time
from pathlib import Path
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
SEED = 42
LABELS = ["OTHER", "AR", "EN", "NE"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
PAD, UNK = 0, 1


def ensure(*pkgs):
    """ensure(("scikit-learn", "sklearn"), "seqeval") -> pip install if the import fails."""
    import importlib
    for p in pkgs:
        pip_name, mod = (p, p.replace("-", "_")) if isinstance(p, str) else p
        try:
            importlib.import_module(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=False)


def get_root(create=True) -> Path:
    """Project root. Order: $CS_ROOT, Google Drive (Colab), ./code-switching-analyzer."""
    env = os.environ.get("CS_ROOT")
    if env:
        root = Path(env)
    else:
        drive = Path("/content/drive/MyDrive")
        if not drive.exists() and Path("/content").exists():
            try:
                from google.colab import drive as _d  # type: ignore
                _d.mount("/content/drive")
            except Exception:
                pass
        root = drive / "code-switching-analyzer" if drive.exists() else Path("./code-switching-analyzer")
    if create:
        for sub in ["data/splits", "data/gold", "data/annotations", "models",
                    "reports/results", "reports/figures", "docs"]:
            (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log_run(root: Path, name: str, **info):
    """Append one JSON line with params / train time / device so 07 can build the cost table."""
    info = {"name": name, **info, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(root / "reports" / "results" / "run_info.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(info, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------
# Tokenisation  (punctuation / emoji / digits are KEPT as tokens -> they are the OTHER class)
# ----------------------------------------------------------------------------
_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")  # tashkeel + tatweel
TOKEN_PATTERN = re.compile(
    r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*"      # latin words / franco / numbers
    r"|[\u0621-\u064A\u0671-\u06D3]+"          # arabic letters
    r"|[\u0660-\u0669]+"                       # arabic-indic digits
    r"|[^\w\s]"                                # punctuation, emoji, symbols (one char each)
)
ARABIC_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D3]")
LATIN_RE = re.compile(r"[A-Za-z]")
OTHER_RE = re.compile(r"^(?:[^\w\s]+|[0-9\u0660-\u0669]+)$")
FRANCO_DIGIT_RE = re.compile(r"(?=.*[A-Za-z])(?=.*[2-9])")      # e.g. 3ayez, 7aga, mo3taz
ORDINAL_RE = re.compile(r"^\d+(st|nd|rd|th|k|d|g|m|s|x)$", re.I)  # 2nd, 4k, 3d  (not franco)
PUNCT_ONLY_RE = re.compile(r"^[^\w\s]+$")


def tokenize(text) -> list[str]:
    text = unicodedata.normalize("NFKC", str(text))
    text = _DIACRITICS.sub("", text)
    return TOKEN_PATTERN.findall(text)


def sentence_key(tokens) -> tuple:
    """Order-preserving key that ignores case and punctuation (used to match gold <-> arzen rows)."""
    return tuple(t.lower() for t in tokens if not PUNCT_ONLY_RE.match(t))


def token_script(tok: str) -> str:
    if ARABIC_RE.search(tok):
        return "arabic_script"
    if LATIN_RE.search(tok):
        return "latin"
    return "other"


def is_franco_like(tok: str) -> bool:
    return bool(FRANCO_DIGIT_RE.search(tok)) and not ORDINAL_RE.match(tok)


# ----------------------------------------------------------------------------
# Lexicons  (English vocabulary + Arabizi->Arabic lookup)  -> used for weak labels AND normalisation
# ----------------------------------------------------------------------------
class Lexicons:
    def __init__(self, en_vocab=None, franco=None):
        self.en_vocab = set(en_vocab or [])
        self.franco = dict(franco or {})

    def to_json(self, path):
        Path(path).write_text(json.dumps({"en_vocab": sorted(self.en_vocab), "franco": self.franco},
                                         ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["en_vocab"], d["franco"])


def build_lexicons(arzen_train: pd.DataFrame, translit_train: pd.DataFrame, min_freq: int = 2) -> Lexicons:
    """English vocab comes ONLY from the TRAIN split's pure-English column (no dev/test leakage)."""
    c = Counter()
    if "GroundTruth_English" in arzen_train.columns:
        for t in arzen_train["GroundTruth_English"].dropna():
            c.update(w.lower() for w in tokenize(t) if LATIN_RE.search(w))
    en_vocab = {w for w, f in c.items() if f >= min_freq}
    pairs = {}
    for a, b in zip(translit_train["Arabize"], translit_train["Arabic"]):
        a, b = str(a).strip().lower(), str(b).strip()
        if not a or not b or a == "nan" or b == "nan" or " " in a:
            continue
        pairs.setdefault(a, Counter())[b] += 1
    franco = {a: cnt.most_common(1)[0][0] for a, cnt in pairs.items()}
    return Lexicons(en_vocab, franco)


_CHAR_MAP = {"a": "ا", "b": "ب", "t": "ت", "g": "ج", "d": "د", "r": "ر", "z": "ز", "s": "س",
             "f": "ف", "k": "ك", "l": "ل", "m": "م", "n": "ن", "h": "ه", "w": "و", "y": "ي",
             "i": "ي", "o": "و", "u": "و", "e": "", "p": "ب", "v": "ف", "c": "ك", "j": "ج",
             "q": "ق", "x": "كس"}
_DIGIT_MAP = {"2": "ء", "3": "ع", "4": "غ", "5": "خ", "6": "ط", "7": "ح", "8": "ق", "9": "ص"}
_DIGRAPHS = [("sh", "ش"), ("kh", "خ"), ("th", "ث"), ("gh", "غ"), ("ch", "تش")]


def rule_based_franco(word: str) -> str:
    """Approximate Franco->Arabic transliteration for words missing from the lookup table."""
    w = word.lower()
    for a, b in _DIGRAPHS:
        w = w.replace(a, b)
    out = []
    for ch in w:
        if ch in _DIGIT_MAP:
            out.append(_DIGIT_MAP[ch])
        elif ch in _CHAR_MAP:
            out.append(_CHAR_MAP[ch])
        else:
            out.append(ch)
    return "".join(out)


def make_normalizer(mode, lex: Lexicons | None):
    """
    mode: None/False -> no normalisation
          True/'smart' -> protect real English words (en_vocab), use lookup, then rules for digit-franco
          'naive' -> push EVERY latin token through the lookup (shows why English must be protected)
    """
    if not mode or mode == "none" or lex is None:
        return None

    def smart(tok: str) -> str:
        if not LATIN_RE.search(tok):
            return tok
        low = tok.lower()
        digit = is_franco_like(tok)
        if low in lex.en_vocab and not digit:
            return tok
        if low in lex.franco:
            return lex.franco[low]
        if digit:
            return rule_based_franco(low)
        return tok

    def naive(tok: str) -> str:
        if not LATIN_RE.search(tok):
            return tok
        low = tok.lower()
        if low in lex.franco:
            return lex.franco[low]
        if is_franco_like(tok):
            return rule_based_franco(low)
        return tok

    return naive if mode == "naive" else smart


# ----------------------------------------------------------------------------
# Weak labels (heuristic, used only as extra TRAINING signal, never for reporting)
# ----------------------------------------------------------------------------
def weak_tag(tok: str, pos: int = 0, lex: Lexicons | None = None, use_ne: bool = True) -> str:
    if OTHER_RE.match(tok):
        return "OTHER"
    if ARABIC_RE.search(tok):
        return "AR"
    if lex is None:
        return "EN"
    low = tok.lower()
    if low in lex.en_vocab and not is_franco_like(tok):
        return "EN"
    if low in lex.franco or is_franco_like(tok):
        return "AR"                                   # Latin-script Arabic (Franco)
    if use_ne and pos > 0 and tok[0].isupper() and len(tok) > 2:
        return "NE"
    return "EN"


def build_weak_sentences(arzen_df: pd.DataFrame, lex: Lexicons, exclude_keys=(),
                         columns=("CodeMixed_English", "CodeMixed_Arabic"), max_sents=None, seed=SEED):
    """Both code-mixed columns are used: one is mostly Latin/Franco, the other mostly Arabic script."""
    exclude_keys = set(exclude_keys)
    seen, out = set(), []
    for col in columns:
        if col not in arzen_df.columns:
            continue
        for text in arzen_df[col].dropna():
            toks = tokenize(text)
            if not toks:
                continue
            key = sentence_key(toks)
            if key in seen or key in exclude_keys:
                continue
            seen.add(key)
            out.append((-(len(out) + 1), toks, [weak_tag(t, i, lex) for i, t in enumerate(toks)]))
    if max_sents and len(out) > max_sents:
        random.Random(seed).shuffle(out)
        out = out[:max_sents]
    return out


# ----------------------------------------------------------------------------
# Gold annotations  (gold_final.csv is used AS A STANDALONE token table)
# ----------------------------------------------------------------------------
def load_gold(path) -> pd.DataFrame:
    g = pd.read_csv(path)
    need = {"sent_id", "pos", "token", "gold_tag"}
    if not need <= set(g.columns):
        raise ValueError(f"gold file must contain {need}, has {g.columns.tolist()}")
    g = g[g["gold_tag"].notna()].copy()
    g["gold_tag"] = g["gold_tag"].astype(str).str.strip().str.upper()
    g = g[g["gold_tag"].isin(LABELS)]
    g["token"] = g["token"].astype(str)
    g = g.drop_duplicates(["sent_id", "pos"]).sort_values(["sent_id", "pos"]).reset_index(drop=True)
    return g


def gold_to_sentences(gold: pd.DataFrame):
    return [(int(sid), g["token"].tolist(), g["gold_tag"].tolist())
            for sid, g in gold.groupby("sent_id", sort=True)]


def get_gold_splits(root: Path, gold_sents, ratios=(0.70, 0.15, 0.15), seed=SEED, force=False):
    """Sentence-level 70/15/15 split of the gold set, saved to disk so EVERY script uses the same one."""
    path = root / "data" / "gold" / "gold_split.json"
    sids = sorted(s[0] for s in gold_sents)
    if path.exists() and not force:
        d = json.loads(path.read_text())
        if set(d["train"]) | set(d["val"]) | set(d["test"]) == set(sids):
            return {k: set(v) for k, v in d.items()}
        print("[warn] gold_split.json does not match gold_final.csv -> regenerating")
    rng = random.Random(seed)
    shuffled = sids[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_tr, n_va = int(ratios[0] * n), int(ratios[1] * n)
    d = {"train": sorted(shuffled[:n_tr]), "val": sorted(shuffled[n_tr:n_tr + n_va]),
         "test": sorted(shuffled[n_tr + n_va:])}
    path.write_text(json.dumps(d))
    return {k: set(v) for k, v in d.items()}


def load_context(root: Path | None = None, max_weak=None, verbose=True):
    """Single entry point used by scripts 03-08 so that data handling is identical everywhere."""
    root = root or get_root()
    sp = root / "data" / "splits"
    arzen_train = pd.read_csv(sp / "arzen_train.csv")
    translit_train = pd.read_csv(sp / "translit_train.csv")
    lex_path = root / "models" / "lexicons.json"
    lex = Lexicons.from_json(lex_path) if lex_path.exists() else build_lexicons(arzen_train, translit_train)
    if not lex_path.exists():
        lex.to_json(lex_path)
    gold = load_gold(root / "data" / "gold" / "gold_final.csv")
    gold_sents = gold_to_sentences(gold)
    split = get_gold_splits(root, gold_sents)
    g_train = [s for s in gold_sents if s[0] in split["train"]]
    g_val = [s for s in gold_sents if s[0] in split["val"]]
    g_test = [s for s in gold_sents if s[0] in split["test"]]
    keys = {sentence_key(s[1]) for s in gold_sents}
    weak = build_weak_sentences(arzen_train, lex, exclude_keys=keys, max_sents=max_weak)
    if verbose:
        nt = lambda ss: sum(len(s[1]) for s in ss)
        print(f"gold sentences  train/val/test = {len(g_train)}/{len(g_val)}/{len(g_test)} "
              f"| tokens {nt(g_train)}/{nt(g_val)}/{nt(g_test)}")
        print(f"weak sentences (train only, gold sentences excluded) = {len(weak)}")
        print("gold-test label counts:", dict(Counter(t for s in g_test for t in s[2])))
    return SimpleNamespace(root=root, arzen_train=arzen_train, translit_train=translit_train, lex=lex,
                           gold=gold, gold_sents=gold_sents, split=split, gold_train=g_train,
                           gold_val=g_val, gold_test=g_test, weak=weak)


def load_tox(root: Path):
    sp = root / "data" / "splits"
    tr, va, te = (pd.read_csv(sp / f) for f in ["tox_train.csv", "tox_dev.csv", "tox_test_orig.csv"])
    for d in (tr, va, te):
        d["text"] = d["text"].astype(str)
        d["label"] = d["label"].astype(str)
    labels = sorted(tr["label"].unique().tolist())
    l2i = {l: i for i, l in enumerate(labels)}
    for d in (tr, va, te):
        d["label_id"] = d["label"].map(l2i)
    unseen = int(te["label_id"].isna().sum() + va["label_id"].isna().sum())
    if unseen:
        raise ValueError(f"{unseen} val/test rows have labels that are absent from train")
    for d in (tr, va, te):
        d["label_id"] = d["label_id"].astype(int)
    (root / "models" / "tox_labels.json").write_text(json.dumps({"labels": labels}, ensure_ascii=False))
    return tr, va, te, labels


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def lang_metrics(y_true, y_pred) -> dict:
    """Token-level metrics. `macro_f1` = macro over the classes that exist in the gold set (main number)."""
    from sklearn.metrics import f1_score, precision_recall_fscore_support, accuracy_score
    y_true, y_pred = list(y_true), list(y_pred)
    present = [l for l in LABELS if l in set(y_true)]
    out = {
        "macro_f1": f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
        "macro_f1_all4": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "n_tokens": len(y_true),
    }
    _, _, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    for l, fi, si in zip(LABELS, f, s):
        out[f"f1_{l}"], out[f"support_{l}"] = float(fi), int(si)
    return out


def bootstrap_macro_f1(df, gold_col="gold_tag", pred_col="pred", n_boot=500, seed=SEED):
    """95% CI of macro-F1 by resampling SENTENCES (tokens inside a sentence are not independent)."""
    from sklearn.metrics import f1_score
    rng = np.random.RandomState(seed)
    groups = [(g[gold_col].values, g[pred_col].values) for _, g in df.groupby("sent_id")]
    if not groups:
        return (float("nan"), float("nan"))
    vals = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(groups), len(groups))
        yt = np.concatenate([groups[i][0] for i in idx])
        yp = np.concatenate([groups[i][1] for i in idx])
        present = sorted(set(yt))
        vals.append(f1_score(yt, yp, labels=present, average="macro", zero_division=0))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def add_switch_info(df: pd.DataFrame, gold_col="gold_tag") -> pd.DataFrame:
    """
    is_switch      : token is AR/EN and differs from the previous AR/EN token in the same sentence
    sentence_type  : 'code_switched' (has both AR and EN) vs 'monolingual'  (intra- vs inter-sentential view)
    script / script_group : arabic_script / latin(franco if gold==AR) / other
    """
    df = df.sort_values(["sent_id", "pos"]).reset_index(drop=True).copy()
    flags, types = [], []
    for _, g in df.groupby("sent_id", sort=False):
        prev, tags = None, g[gold_col].tolist()
        stype = "code_switched" if ("AR" in tags and "EN" in tags) else "monolingual"
        for t in tags:
            if t in ("AR", "EN"):
                flags.append(prev is not None and t != prev)
                prev = t
            else:
                flags.append(False)
            types.append(stype)
    df["is_switch"], df["sentence_type"] = flags, types
    df["script"] = df["token"].astype(str).map(token_script)

    def grp(r):
        if r["script"] == "arabic_script":
            return "arabic_script"
        if r["script"] == "latin":
            return {"AR": "latin_franco(gold=AR)", "EN": "latin_english(gold=EN)",
                    "NE": "latin_named_entity"}.get(r[gold_col], "latin_other")
        return "other(punct/digits)"
    df["script_group"] = df.apply(grp, axis=1)
    return df


def plot_curves(history: dict, path, title="", f1_key="val_f1"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    ep = range(1, len(history["train_loss"]) + 1)
    a1.plot(ep, history["train_loss"], "o-", label="train")
    a1.plot(ep, history["val_loss"], "x-", label="val (gold)")
    a1.set_xlabel("epoch"); a1.set_ylabel("loss"); a1.set_title(f"{title} loss"); a1.legend()
    a2.plot(ep, history[f1_key], "s-", color="green")
    a2.set_xlabel("epoch"); a2.set_ylabel("macro-F1"); a2.set_title(f"{title} val macro-F1")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)
