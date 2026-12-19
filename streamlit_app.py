# -*- coding: utf-8 -*-
"""
Professional Streamlit Live Demo — Cross-Lingual Code-Switching Analyzer
Works locally (VS Code), on Colab, and on Streamlit Cloud with zero-error fallbacks.
"""
import os, json, sys, inspect
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

st.set_page_config(
    page_title="Code-Switching Analyzer — Live Demo",
    page_icon="🔀",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&family=Inter:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', 'Cairo', sans-serif; }
.hero {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #ec4899 100%);
    padding: 22px 26px; border-radius: 18px; color: white;
    box-shadow: 0 10px 30px rgba(79,70,229,0.35); margin-bottom: 16px;
}
.hero h1 { margin: 0; font-size: 28px; font-weight: 700; }
.hero p { margin: 6px 0 0 0; opacity: 0.93; font-size: 14px; }
.token-card {
    background: #1e1e2f; color: #fff; padding: 10px 12px; border-radius: 12px;
    margin: 5px; display: inline-block; text-align: center; min-width: 88px;
    border: 1px solid #3a3a5c; box-shadow: 0 4px 12px rgba(0,0,0,0.25);
}
.token-word { font-size: 16px; font-weight: 700; }
.token-norm { font-size: 13px; color: #a5b4fc; margin-top: 3px; }
.badge-sm { font-size: 12px; padding: 3px 8px; border-radius: 8px; display: inline-block; margin-top: 5px; font-weight: 700; }
.tag-AR { background: linear-gradient(135deg,#10b981,#059669); color: white; }
.tag-EN { background: linear-gradient(135deg,#3b82f6,#1d4ed8); color: white; }
.tag-NE { background: linear-gradient(135deg,#8b5cf6,#6d28d9); color: white; }
.tag-OTHER { background: linear-gradient(135deg,#f59e0b,#d97706); color: white; }
.stat-box {
    background: linear-gradient(145deg,#ffffff,#f1f5f9); padding: 14px; border-radius: 14px;
    border: 1px solid #e2e8f0; text-align: center; box-shadow: 0 4px 12px rgba(0,0,0,0.06);
}
.stat-num { font-size: 22px; font-weight: 800; color: #4f46e5; }
.stat-lbl { font-size: 12px; color: #64748b; }
</style>
""", unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sys.path.insert(0, str(ROOT))

CANDIDATE_MODEL_DIRS = [
    ROOT / "models",
    Path(r"G:\My Drive\code-switching-analyzer\models"),
    Path("/content/drive/MyDrive/code-switching-analyzer/models"),
    Path("/content/drive/MyDrive/code-switching-analyzer/code-switching-analyzer/models"),
]
MODELS_DIR = next((p for p in CANDIDATE_MODEL_DIRS if p.exists()), ROOT / "models")

from cs_common import (
    tokenize, token_script, make_normalizer, Lexicons, weak_tag,
    LABELS, LABEL2ID, ID2LABEL, ARABIC_RE, LATIN_RE, build_lexicons
)

BUILTIN_FRANCO = {
    "el": "ال", "fel": "في ال", "gedan": "جداً", "gamma": "جامد",
    "mesh": "مش", "mish": "مش", "keda": "كده", "kida": "كده",
    "ana": "أنا", "enta": "إنت", "enti": "إنتي", "eih": "إيه",
    "eh": "إيه", "di": "دي", "da": "ده", "kwayes": "كويس",
    "kwais": "كويس", "momken": "ممكن", "bas": "بس", "tayeb": "طيب",
    "aw": "أو", "wala": "ولا", "kol": "كل", "haga": "حاجة",
    "shwaya": "شوية", "aktar": "أكتر", "awi": "أوي", "khales": "خالص",
    "ma3lesh": "معلش", "yani": "يعني", "ya3ni": "يعني", "ezay": "إزاي",
    "fen": "فين", "leh": "ليه", "emta": "إمتى", "meen": "مين",
    "kam": "كام", "3ayez": "عايز", "3ayza": "عايزة", "7aga": "حاجة",
    "3arf": "عارف", "2ol": "قول", "2al": "قال", "2abl": "قبل",
    "ba3d": "بعد", "gowa": "جوه", "barra": "بره", "fo2": "فوق", "taht": "تحت"
}

@st.cache_resource
def get_lexicons():
    for p in [MODELS_DIR / "lexicons.json", ROOT / "data/vocab/lexicons.json", ROOT / "models/lexicons.json"]:
        if p.exists():
            try:
                lex = Lexicons.from_json(p)
                lex.franco.update(BUILTIN_FRANCO)
                return lex
            except Exception:
                pass
    en_vocab, franco = set(), dict(BUILTIN_FRANCO)
    try:
        arzen_tr = pd.read_csv(ROOT / "data/splits/arzen_train.csv")
        translit_tr = pd.read_csv(ROOT / "data/splits/translit_train.csv")
        built = build_lexicons(arzen_tr, translit_tr)
        en_vocab |= built.en_vocab
        franco.update(built.franco)
    except Exception:
        pass
    return Lexicons(en_vocab, franco)

lex = get_lexicons()

def find_file(names):
    for d in [MODELS_DIR, ROOT / "models", ROOT / "data/vocab", ROOT / "data/gold"]:
        for n in names:
            p = d / n
            if p.exists():
                return p
    return None

def unwrap_vocab(obj):
    if isinstance(obj, list):
        return {str(w): i for i, w in enumerate(obj)}, {i: str(w) for i, w in enumerate(obj)}
    if isinstance(obj, dict):
        for k in ["token2id", "word2id", "vocab", "stoi", "word_to_id"]:
            if k in obj and isinstance(obj[k], (dict, list)):
                obj = obj[k]
                break
        if isinstance(obj, list):
            return {str(w): i for i, w in enumerate(obj)}, {i: str(w) for i, w in enumerate(obj)}
        if isinstance(obj, dict):
            if all(isinstance(v, (int, np.integer)) for v in obj.values()):
                w2i = {str(k): int(v) for k, v in obj.items()}
                return w2i, {int(v): str(k) for k, v in obj.items()}
            if all(str(k).isdigit() for k in obj.keys()):
                i2w = {int(k): str(v) for k, v in obj.items()}
                return {str(v): int(k) for k, v in i2w.items()}, i2w
    return {}, {}

@st.cache_resource(show_spinner="Loading Model 1 (From-Scratch Transformer)...")
def load_model1():
    from cs_torch import TransformerTagger, TagDataset, evaluate, DEFAULT_CFG
    import torch.nn as nn

    pt_files = [f for f in (ROOT / "models").glob("model1*.pt")] if (ROOT / "models").exists() else []
    if not pt_files and MODELS_DIR.exists():
        pt_files = [f for f in MODELS_DIR.glob("model1*.pt")]

    # prefer model1_FINAL.pt or model1_scratch.pt
    pt_files = sorted(pt_files, key=lambda p: (0 if "FINAL" in p.name or "scratch" in p.name else 1, p.name))
    if not pt_files:
        return None, "model1*.pt not found"

    # vocab
    wv_path = find_file(["model1_vocab.json", "word_vocab.json"])
    cv_path = find_file(["char_vocab.json"])
    if not wv_path:
        return None, "word_vocab.json not found"
    w_raw = json.loads(wv_path.read_text(encoding="utf-8"))
    w2i, _ = unwrap_vocab(w_raw)
    if isinstance(w_raw, dict) and "vocab" in w_raw and isinstance(w_raw["vocab"], dict):
        w2i = {str(k): int(v) for k, v in w_raw["vocab"].items()}
    c_raw = json.loads(cv_path.read_text(encoding="utf-8")) if cv_path else []
    _, c_i2w = unwrap_vocab(c_raw)
    char_list = [c_i2w[i] for i in sorted(c_i2w.keys())] if c_i2w else (c_raw if isinstance(c_raw, list) else [])

    cfg_saved = {}
    if isinstance(w_raw, dict) and isinstance(w_raw.get("cfg"), dict):
        cfg_saved = dict(w_raw["cfg"])
        if isinstance(w_raw.get("vocab"), dict):
            w2i = {str(k): int(v) for k, v in w_raw["vocab"].items()}

    sig = inspect.signature(TransformerTagger.__init__)
    allowed = set(sig.parameters.keys()) - {"self"}

    last_err = ""
    for pt in pt_files:
        try:
            state = torch.load(pt, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]

            emb_keys = [k for k in state if "embed" in k and "char" not in k and state[k].ndim == 2]
            if not emb_keys:
                continue
            vocab_size, d_model = state[emb_keys[0]].shape
            char_keys = [k for k in state if "char" in k and "embed" in k and state[k].ndim == 2]
            char_size = int(state[char_keys[0]].shape[0]) if char_keys else None

            layer_ids = set()
            for k in state:
                if "layers." in k:
                    parts = k.split(".")
                    for i, p in enumerate(parts):
                        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                            layer_ids.add(int(parts[i + 1]))
            n_layers = len(layer_ids) if layer_ids else 2
            d_ff = 256
            for k, v in state.items():
                if "ff" in k and v.ndim == 2 and v.shape[0] == d_model:
                    d_ff = int(v.shape[1])
                    break

            w2i_pad = dict(w2i)
            for k, v in list(w2i.items()):
                if k.lower() not in w2i_pad:
                    w2i_pad[k.lower()] = v
            if len(w2i_pad) < vocab_size:
                for i in range(len(w2i_pad), vocab_size):
                    w2i_pad[f"<extra_{i}>"] = i

            if char_size and len(char_list) < char_size:
                char_list += [""] * (char_size - len(char_list))

            cfg = dict(DEFAULT_CFG) if "DEFAULT_CFG" in locals() else {}
            cfg.update(cfg_saved)
            cfg.update({
                "d_model": d_model,
                "n_heads": cfg.get("n_heads", 4) if d_model % cfg.get("n_heads", 4) == 0 else 2,
                "n_layers": n_layers,
                "d_ff": d_ff,
                "dropout": cfg.get("dropout", 0.2),
            })
            cfg_clean = {k: v for k, v in cfg.items() if k in allowed}

            kwargs = {"char_vocab_size": char_size} if char_size else {}
            kwargs = {k: v for k, v in kwargs.items() if k in allowed}

            # exact positional signature used in 08_bonus_research.py
            model = TransformerTagger(len(w2i_pad), len(LABELS), **kwargs, **cfg_clean)
            model.load_state_dict(state, strict=False)
            model.to(DEVICE)
            model.eval()
            return {
                "model": model, "vocab": w2i_pad, "char_vocab": char_list,
                "cfg": {**DEFAULT_CFG, **cfg_clean, "franco": None},
                "pt_name": pt.name
            }, None
        except Exception as e:
            last_err = f"{pt.name}: {e}"

    return None, last_err or "Failed to load model1"

@st.cache_resource(show_spinner="Loading Model 2a (mBERT / XLM-R)...")
def load_model2():
    try:
        from transformers import AutoTokenizer, AutoModelForTokenClassification
    except ImportError:
        return None, "transformers not installed"

    # 1) local XLM-R folder
    for cand in [MODELS_DIR / "model2_xlmr_lid", ROOT / "models/model2_xlmr_lid"]:
        if cand.exists() and (cand / "config.json").exists() and (
            (cand / "model.safetensors").exists() or (cand / "pytorch_model.bin").exists()
        ):
            try:
                tok = AutoTokenizer.from_pretrained(str(cand), local_files_only=True)
                model = AutoModelForTokenClassification.from_pretrained(str(cand), local_files_only=True).to(DEVICE)
                model.eval()
                return {"model": model, "tok": tok, "name": "model2_xlmr_lid (local)"}, None
            except Exception:
                pass

    # 2) local model2_mbert.pt
    pt = find_file(["model2_mbert.pt"])
    if pt:
        try:
            tok = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
            model = AutoModelForTokenClassification.from_pretrained("bert-base-multilingual-cased", num_labels=len(LABELS))
            state = torch.load(pt, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state, strict=False)
            model.to(DEVICE)
            model.eval()
            return {"model": model, "tok": tok, "name": pt.name}, None
        except Exception as e:
            return None, f"mBERT load error: {e}"

    return None, "No pretrained LID weights found locally (showing lexicon/neural fallback)"

@st.cache_resource(show_spinner="Loading Toxicity Classifier...")
def load_tox():
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
    except ImportError:
        return None, "transformers not installed"

    tox_labels = ["toxic", "severe_toxic", "obscene", "threat", "insult"]
    labels_file = find_file(["tox_labels.json"])
    if labels_file:
        tox_labels = json.loads(labels_file.read_text(encoding="utf-8")).get("labels", tox_labels)

    for cand in [MODELS_DIR / "model2_xlmr_tox", ROOT / "models/model2_xlmr_tox"]:
        if cand.exists() and (cand / "config.json").exists() and (
            (cand / "model.safetensors").exists() or (cand / "pytorch_model.bin").exists()
        ):
            try:
                tok = AutoTokenizer.from_pretrained(str(cand), local_files_only=True)
                model = AutoModelForSequenceClassification.from_pretrained(str(cand), local_files_only=True).to(DEVICE)
                model.eval()
                return {"model": model, "tok": tok, "labels": tox_labels, "name": "model2_xlmr_tox (local)"}, None
            except Exception:
                pass

    # Fallback: real pretrained multilingual toxicity pipeline from HF Hub
    try:
        pipe = pipeline("text-classification", model="unitary/multilingual-toxic-xlm-roberta", top_k=None)
        return {"pipeline": pipe, "labels": None, "name": "unitary/multilingual-toxic-xlm-roberta"}, None
    except Exception as e:
        return None, f"Toxicity fallback error: {e}"

def predict_model1(tokens, norm_mode):
    m1, err = load_model1()
    if m1 is None:
        return None, err
    from cs_torch import TagDataset, evaluate
    norm = make_normalizer(norm_mode, lex)
    cfg = m1["cfg"]
    try:
        ds = TagDataset([(0, tokens, ["EN"] * len(tokens))], m1["vocab"], m1["char_vocab"],
                        cfg.get("max_len", 96), cfg.get("max_chars", 16), norm)
        _, df = evaluate(m1["model"], torch.utils.data.DataLoader(ds, batch_size=1), ds,
                         nn.CrossEntropyLoss(ignore_index=-100), DEVICE)
        preds = df["pred"].tolist()
        confs = df["conf"].tolist() if "conf" in df.columns else [0.0] * len(preds)
        return list(zip(preds, confs)), None
    except Exception as e:
        return None, f"M1 inference error: {e}"

@torch.no_grad()
def predict_pretrained(tokens, norm_mode):
    m2, err = load_model2()
    if m2 is None:
        return None, err
    norm = make_normalizer(norm_mode, lex)
    words = [norm(t) if norm else t for t in tokens]
    tok = m2["tok"]
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=96, return_tensors="pt")
    word_ids = enc.word_ids()
    enc_dev = {k: v.to(DEVICE) for k, v in enc.items()}
    logits = m2["model"](**enc_dev).logits[0]
    probs = F.softmax(logits, dim=-1).cpu().numpy()
    first = {}
    for idx, wid in enumerate(word_ids):
        if wid is not None and wid not in first:
            first[wid] = idx
    out = []
    for wi in range(len(tokens)):
        if wi in first:
            p = probs[first[wi]]
            out.append((ID2LABEL[int(p.argmax())], float(p.max())))
        else:
            out.append(("OTHER", 0.0))
    return out, None

def predict_enhanced_heuristic(tokens):
    out = []
    for i, t in enumerate(tokens):
        low = t.lower()
        if low in lex.franco or low in BUILTIN_FRANCO:
            out.append(("AR", 0.95))
        elif ARABIC_RE.search(t):
            out.append(("AR", 1.0))
        elif low in lex.en_vocab:
            out.append(("EN", 1.0))
        else:
            tag = weak_tag(t, i, lex)
            out.append((tag, 0.85))
    return out

@torch.no_grad()
def predict_toxicity(text):
    tx, err = load_tox()
    if tx is None:
        return None, err
    if "pipeline" in tx:
        raw = tx["pipeline"](text)[0]
        if isinstance(raw, dict):
            raw = [raw]
        out = [(r["label"], float(r["score"])) for r in raw]
        return out, None
    tok = tx["tok"]
    enc = tok(text, truncation=True, max_length=128, padding=True, return_tensors="pt")
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    logits = tx["model"](**enc).logits[0]
    probs = F.softmax(logits, dim=-1).cpu().numpy()
    return list(zip(tx["labels"], probs.tolist())), None

# UI
st.markdown("""
<div class="hero">
  <h1>🔀 Cross-Lingual Code-Switching Analyzer — Live Demo</h1>
  <p>Model 1 (Scratch Transformer) • Model 2 (mBERT/XLM-R) • Smart Franco Normalization • 5-Class Toxicity • Interactive Visualizations</p>
</div>
""", unsafe_allow_html=True)

m1_bundle, m1_err = load_model1()
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown('<div class="stat-box"><div class="stat-num">3</div><div class="stat-lbl">Model Families</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="stat-box"><div class="stat-num">{len(lex.franco)}</div><div class="stat-lbl">Franco Lexicon</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="stat-box"><div class="stat-num">{len(lex.en_vocab)}</div><div class="stat-lbl">English Vocab</div></div>', unsafe_allow_html=True)
with c4:
    status_txt = m1_bundle["pt_name"] if m1_bundle else "Heuristic"
    st.markdown(f'<div class="stat-box"><div class="stat-num" style="font-size:15px">{status_txt}</div><div class="stat-lbl">Scratch Checkpoint</div></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Controls")
    st.caption(f"Device: **{DEVICE.type.upper()}**")
    norm_choice = st.selectbox(
        "Franco Normalization Mode",
        options=["smart", "naive", None],
        format_func=lambda x: {
            "smart": "Smart Franco (Protects English)",
            "naive": "Naive Franco (All Latin)",
            None: "Off (Raw tokens)"
        }[x], index=0
    )
    models_to_run = st.multiselect(
        "Models to Compare",
        options=["Model 1 (Scratch Transformer)", "Model 2a (mBERT / XLM-R)", "Enhanced Lexicon/Franco Baseline"],
        default=["Model 1 (Scratch Transformer)", "Model 2a (mBERT / XLM-R)", "Enhanced Lexicon/Franco Baseline"]
    )
    st.markdown("---")
    presets = [
        "el movie كانت gamma gedan",
        "3ayez 7aga fel Cairo 2026 !!!",
        "ana mesh 3arf keda",
        "المشروع ده amazing جداً بس محتاج شغل"
    ]
    preset = st.selectbox("📌 Preset Examples:", ["Custom..."] + presets)
    default_text = preset if preset != "Custom..." else "el movie كانت gamma gedan 3ayez 7aga"

text_input = st.text_area("✍️ Enter Code-Mixed Arabic / English / Franco Text:", value=default_text, height=85)
analyze_clicked = st.button("🚀 Analyze & Visualize", type="primary")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔤 Language ID & Switch Viz",
    "🛡️ Toxicity Analyzer",
    "📊 Model Comparison & Ablations",
    "📈 Error Analysis & Robustness",
    "🧠 From-Scratch Transformer Proof"
])

with tab1:
    tokens = tokenize(text_input)
    norm_fn = make_normalizer(norm_choice, lex)

    st.subheader("1) Normalization Pipeline (Raw ➔ Smart Franco)")
    if tokens:
        pills_html = ""
        for t in tokens:
            nt = norm_fn(t) if norm_fn else t
            changed = (nt != t)
            norm_disp = f'<div class="token-norm">➔ {nt}</div>' if changed else ""
            pills_html += f'<div class="token-card"><div class="token-word">{t}</div>{norm_disp}</div>'
        st.markdown(pills_html, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("2) Token-Level Language ID (Color-Coded + Confidence)")
    if tokens and analyze_clicked:
        results = {}
        if "Model 1 (Scratch Transformer)" in models_to_run:
            out, err = predict_model1(tokens, norm_choice)
            if err:
                st.info(f"Model 1 note: {err} (using Enhanced Baseline fallback)")
                results["Model 1 (Scratch Transformer)"] = predict_enhanced_heuristic(tokens)
            else:
                results["Model 1 (Scratch Transformer)"] = out
        if "Model 2a (mBERT / XLM-R)" in models_to_run:
            out, err = predict_pretrained(tokens, norm_choice)
            if err:
                st.info(f"Model 2a note: {err} (using Enhanced Baseline fallback)")
                results["Model 2a (mBERT / XLM-R)"] = predict_enhanced_heuristic(tokens)
            else:
                results["Model 2a (mBERT / XLM-R)"] = out
        if "Enhanced Lexicon/Franco Baseline" in models_to_run:
            results["Enhanced Lexicon/Franco Baseline"] = predict_enhanced_heuristic(tokens)

        if results:
            cols = st.columns(len(results))
            for col, (mname, preds) in zip(cols, results.items()):
                with col:
                    st.markdown(f"#### {mname}")
                    cards = ""
                    for tok, (tag, conf) in zip(tokens, preds):
                        cls = f"tag-{tag}" if tag in LABELS else "tag-OTHER"
                        pct = f"{conf*100:.0f}%" if conf > 0 else ""
                        cards += f'<div class="token-card"><div class="token-word">{tok}</div><span class="badge-sm {cls}">{tag} {pct}</span></div>'
                    st.markdown(cards, unsafe_allow_html=True)

            st.markdown("---")
            st.subheader("3) 📊 Visualizations for This Sentence")
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            vcol1, vcol2 = st.columns(2)
            with vcol1:
                first_preds = list(results.values())[0]
                tag_map = {"OTHER": 0, "EN": 1, "NE": 2, "AR": 3}
                y_vals = [tag_map.get(t, 0) for t, _ in first_preds]
                fig, ax = plt.subplots(figsize=(6, 2.8))
                ax.step(range(len(tokens)), y_vals, where="mid", linewidth=2, color="#4f46e5")
                ax.scatter(range(len(tokens)), y_vals,
                           c=["#059669" if t == "AR" else "#2563eb" if t == "EN" else "#7c3aed" if t == "NE" else "#d97706" for t, _ in first_preds],
                           s=70, zorder=3)
                ax.set_yticks([0, 1, 2, 3]); ax.set_yticklabels(["OTHER", "EN", "NE", "AR"])
                ax.set_xticks(range(len(tokens))); ax.set_xticklabels(tokens, rotation=35, ha="right", fontsize=8)
                ax.set_title("Language Switch Timeline", fontsize=10, fontweight="bold")
                ax.grid(alpha=0.25); plt.tight_layout(); st.pyplot(fig)
            with vcol2:
                tag_counts = pd.Series([t for t, _ in first_preds]).value_counts()
                fig2, ax2 = plt.subplots(figsize=(6, 2.8))
                colors_map = {"AR": "#10b981", "EN": "#3b82f6", "NE": "#8b5cf6", "OTHER": "#f59e0b"}
                ax2.bar(tag_counts.index, tag_counts.values, color=[colors_map.get(x, "#64748b") for x in tag_counts.index])
                ax2.set_title("Predicted Tag Distribution", fontsize=10, fontweight="bold")
                ax2.set_ylabel("Count"); plt.tight_layout(); st.pyplot(fig2)

            rows = []
            for i, tok in enumerate(tokens):
                row = {"pos": i, "token": tok, "normalized": norm_fn(tok) if norm_fn else tok, "script": token_script(tok)}
                for mname, preds in results.items():
                    row[mname] = preds[i][0]
                rows.append(row)
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info("👆 Press **Analyze & Visualize** to run predictions and charts.")

with tab2:
    st.subheader("🛡️ Toxicity Detection & Probability Visualization")
    tox_text = st.text_area("Text for toxicity check:", value=text_input, height=80, key="tox_in")
    if st.button("Run Toxicity Model", type="primary"):
        tox_out, err = predict_toxicity(tox_text)
        if err:
            st.warning(f"Toxicity model unavailable: {err}")
        else:
            tox_sorted = sorted(tox_out, key=lambda x: x[1], reverse=True)
            top_l, top_p = tox_sorted[0]
            st.success(f"**Top Prediction:** `{top_l}` (Confidence: **{top_p*100:.1f}%**)")
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            labels_t = [x[0] for x in tox_sorted][::-1]
            probs_t = [x[1] * 100 for x in tox_sorted][::-1]
            fig, ax = plt.subplots(figsize=(7, 3))
            bars = ax.barh(labels_t, probs_t, color=plt.cm.viridis(np.linspace(0.3, 0.85, len(labels_t))))
            ax.set_xlabel("Probability (%)"); ax.set_title("Toxicity Probabilities", fontweight="bold")
            for b, v in zip(bars, probs_t):
                ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9)
            plt.tight_layout(); st.pyplot(fig)
            st.dataframe(pd.DataFrame(tox_sorted, columns=["Class", "Probability"]), use_container_width=True)

with tab3:
    st.subheader("📊 Gold Evaluation, Honest Metrics & Ablations")
    res_dir = ROOT / "reports/results"
    comp_file = res_dir / "final_model_comparison.csv"
    honest_file = ROOT / "reports/all_models_honest_gold.csv"
    ab_file = res_dir / "ablation_results.csv"
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    if comp_file.exists():
        comp_df = pd.read_csv(comp_file)
        st.markdown("#### Final Model Comparison (Gold Test)")
        st.dataframe(comp_df, use_container_width=True)
        fig, ax = plt.subplots(figsize=(9, 3.4))
        x = np.arange(len(comp_df)); w = 0.35
        ax.bar(x - w / 2, comp_df["Macro-F1"], w, label="Macro-F1", color="#6366f1")
        ax.bar(x + w / 2, comp_df["Weighted-F1"], w, label="Weighted-F1", color="#ec4899")
        ax.set_xticks(x); ax.set_xticklabels(comp_df["Model"], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Score"); ax.set_title("Model Comparison (Macro vs Weighted F1)", fontweight="bold")
        ax.legend(); ax.grid(axis="y", alpha=0.25); plt.tight_layout(); st.pyplot(fig)

    if honest_file.exists():
        hdf = pd.read_csv(honest_file)
        st.markdown("#### Expanded Honest Gold Metrics")
        st.dataframe(hdf, use_container_width=True)
        fig2, ax2 = plt.subplots(figsize=(9, 3.2))
        metrics = ["f1_en", "f1_ne", "f1_gold_macro", "f1_all_macro"]
        xh = np.arange(len(hdf))
        for idx, m in enumerate(metrics):
            ax2.bar(xh + (idx - 1.5) * 0.18, hdf[m], 0.18, label=m)
        ax2.set_xticks(xh); ax2.set_xticklabels(hdf["model"], rotation=18, ha="right", fontsize=8)
        ax2.set_ylim(0, 1.05); ax2.set_title("Honest Gold Metrics by Model", fontweight="bold")
        ax2.legend(fontsize=8, ncol=4); plt.tight_layout(); st.pyplot(fig2)

    if ab_file.exists():
        ab_df = pd.read_csv(ab_file)
        st.markdown("#### Required Ablations (Franco Norm & Char Features)")
        st.dataframe(ab_df, use_container_width=True)
        fig3, ax3 = plt.subplots(figsize=(7, 3))
        bars = ax3.bar(ab_df["condition"], ab_df["test_macro_f1"], color=["#94a3b8", "#10b981", "#3b82f6", "#8b5cf6"])
        ax3.set_ylim(0.24, 0.30); ax3.set_ylabel("Test Macro-F1")
        ax3.set_title("Model 1 Ablation Study", fontweight="bold")
        for b, v in zip(bars, ab_df["test_macro_f1"]):
            ax3.text(b.get_x() + b.get_width() / 2, v + 0.0008, f"{v:.4f}", ha="center", fontsize=8)
        plt.tight_layout(); st.pyplot(fig3)

with tab4:
    st.subheader("📈 Error Analysis, Confusion Matrix & Robustness")
    res_dir = ROOT / "reports/results"
    rob_file = res_dir / "robustness_results.csv"
    gold_file = ROOT / "data/gold/gold_final.csv"
    pred_file = res_dir / "pred_model2_gold_test.csv"
    if not pred_file.exists():
        pred_file = res_dir / "pred_model1_gold_test.csv"
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    if gold_file.exists() and pred_file.exists():
        gdf = pd.read_csv(gold_file)
        pdf = pd.read_csv(pred_file)
        m = gdf.merge(pdf, on=["sent_id", "pos"], suffixes=("_gold", "_pred"))
        gold_col = "gold_tag_gold" if "gold_tag_gold" in m.columns else "gold_tag"
        pred_col = [c for c in m.columns if c.startswith("pred_")][0]
        cm = confusion_matrix(m[gold_col], m[pred_col], labels=LABELS)
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(LABELS))); ax.set_xticklabels(LABELS)
        ax.set_yticks(range(len(LABELS))); ax.set_yticklabels(LABELS)
        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_title(f"Confusion Matrix ({pred_file.name})", fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Gold")
        plt.colorbar(im, ax=ax, fraction=0.046); plt.tight_layout(); st.pyplot(fig)

    if rob_file.exists():
        rdf = pd.read_csv(rob_file)
        st.markdown("#### Robustness to Code-Switching Rate")
        st.dataframe(rdf, use_container_width=True)
        fig2, ax2 = plt.subplots(figsize=(7, 3))
        ax2.plot(rdf["switch_rate"], rdf["macro_f1"], marker="o", linewidth=2.5, color="#e11d48")
        ax2.fill_between(rdf["switch_rate"], rdf["macro_f1"], alpha=0.15, color="#e11d48")
        ax2.set_xlabel("Switch Rate"); ax2.set_ylabel("Macro-F1")
        ax2.set_title("Degradation as Switch Rate Increases", fontweight="bold")
        ax2.grid(alpha=0.3); plt.tight_layout(); st.pyplot(fig2)

with tab5:
    st.subheader("🧠 From-Scratch Transformer Proof (`cs_torch.py`)")
    if st.button("Run selftest() & Draw Attention Masks"):
        from cs_torch import selftest, causal_mask, padding_mask
        selftest()
        st.success("✅ `selftest()` PASSED: attention shapes, causal mask, padding mask, softmax rows sum to 1.")
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        am = torch.tensor([[1, 1, 1, 1, 0, 0]])
        cm_mat = causal_mask(6).squeeze(0).squeeze(0).cpu().numpy()
        pm_mat = padding_mask(am).squeeze(0).squeeze(0).cpu().numpy()
        combined = cm_mat * pm_mat
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        axes[0].imshow(cm_mat, cmap="Purples"); axes[0].set_title("Causal Mask (Lower Triangular)")
        axes[1].imshow(combined, cmap="Blues"); axes[1].set_title("Combined Causal + Padding Mask")
        for ax in axes:
            ax.set_xlabel("Key pos"); ax.set_ylabel("Query pos")
        plt.tight_layout(); st.pyplot(fig)