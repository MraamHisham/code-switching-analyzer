# -*- coding: utf-8 -*-
"""
streamlit_app.py — Professional Interactive Live Demo
Connected to actual trained models (Model 1 Scratch, Model 2 mBERT/XLM-R, Model 3 Multitask, Toxicity)
"""
import os, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------------- page config
st.set_page_config(
    page_title="Code-Switching Analyzer — Live Demo",
    page_icon="🔀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------------------------------- custom CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&family=Inter:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', 'Cairo', sans-serif; }
.hero {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
    padding: 24px 28px; border-radius: 18px; color: white;
    box-shadow: 0 10px 30px rgba(102,126,234,0.35);
    margin-bottom: 20px;
}
.hero h1 { margin: 0; font-size: 30px; font-weight: 700; }
.hero p { margin: 6px 0 0 0; opacity: 0.92; font-size: 15px; }
.pill {
    display: inline-block; padding: 8px 14px; margin: 4px; border-radius: 12px;
    font-weight: 600; font-size: 15px; box-shadow: 0 2px 8px rgba(0,0,0,0.12);
    border: 1px solid rgba(255,255,255,0.25);
}
.tag-AR { background: linear-gradient(135deg,#10b981,#059669); color: white; }
.tag-EN { background: linear-gradient(135deg,#3b82f6,#1d4ed8); color: white; }
.tag-NE { background: linear-gradient(135deg,#8b5cf6,#6d28d9); color: white; }
.tag-OTHER { background: linear-gradient(135deg,#f59e0b,#d97706); color: white; }
.token-card {
    background: #1e1e2f; color: #fff; padding: 10px 14px; border-radius: 12px;
    margin: 5px; display: inline-block; text-align: center; min-width: 85px;
    border: 1px solid #3a3a5c; box-shadow: 0 4px 12px rgba(0,0,0,0.25);
}
.token-word { font-size: 16px; font-weight: 700; }
.token-norm { font-size: 13px; color: #a5b4fc; margin-top: 3px; }
.badge-sm { font-size: 12px; padding: 2px 8px; border-radius: 8px; display: inline-block; margin-top: 5px; font-weight: 700; }
.stat-card {
    background: linear-gradient(145deg, #ffffff, #f3f4f6);
    padding: 16px; border-radius: 14px; border: 1px solid #e5e7eb;
    box-shadow: 0 4px 14px rgba(0,0,0,0.06); text-align: center;
}
.stat-num { font-size: 24px; font-weight: 700; color: #4f46e5; }
.stat-lbl { font-size: 13px; color: #6b7280; }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------- paths & device
ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CANDIDATE_MODEL_DIRS = [
    ROOT / "models",
    Path("/content/drive/MyDrive/code-switching-analyzer/models"),
    Path("/content/drive/MyDrive/code-switching-analyzer/code-switching-analyzer/models"),
    Path(r"G:\My Drive\code-switching-analyzer\models"),
]
MODELS_DIR = next((p for p in CANDIDATE_MODEL_DIRS if p.exists()), ROOT / "models")

sys.path.insert(0, str(ROOT))
from cs_common import tokenize, token_script, make_normalizer, Lexicons, weak_tag, LABELS, LABEL2ID, ID2LABEL
import cs_common

# ----------------------------------------------------------------------------- load lexicons & configs
@st.cache_resource
def get_lexicons():
    for p in [MODELS_DIR / "lexicons.json", ROOT / "data/vocab/lexicons.json", ROOT / "models/lexicons.json"]:
        if p.exists():
            try:
                return Lexicons.from_json(p)
            except Exception:
                pass
    return Lexicons(set(), {})

lex = get_lexicons()

def find_file(name_candidates):
    for d in [MODELS_DIR, ROOT / "models", ROOT / "data/vocab", ROOT / "data/gold"]:
        for name in name_candidates:
            p = d / name
            if p.exists():
                return p
    return None

# ----------------------------------------------------------------------------- model loaders
@st.cache_resource(show_spinner="Loading Model 1 (From-Scratch Transformer)...")
def load_model1():
    pt = find_file(["model1_FINAL.pt", "model1_scratch.pt"])
    if pt is None:
        return None, "model1 weight not found on Drive/repo"
    try:
        from cs_torch import TransformerTagger, TagDataset, evaluate, DEFAULT_CFG
        vocab_file = find_file(["model1_vocab.json"])
        cfg = dict(DEFAULT_CFG) if "DEFAULT_CFG" in dir(__import__("cs_torch")) else {}
        if vocab_file:
            meta = json.loads(vocab_file.read_text(encoding="utf-8"))
            vocab = meta.get("vocab") or meta.get("word_vocab") or meta.get("word2id") or meta
            char_vocab = meta.get("char_vocab") or []
            if isinstance(meta.get("cfg"), dict):
                cfg.update(meta["cfg"])
        else:
            # fallback to data/vocab/word_vocab.json & char_vocab.json
            wv = find_file(["word_vocab.json"])
            cv = find_file(["char_vocab.json"])
            vocab = json.loads(wv.read_text(encoding="utf-8")) if wv else {}
            char_vocab = json.loads(cv.read_text(encoding="utf-8")) if cv else []
            if isinstance(vocab, dict) and "token2id" in vocab:
                vocab = vocab["token2id"]
        if not isinstance(vocab, dict):
            vocab = {str(t): i for i, t in enumerate(vocab)}
        # filter unsupported keys if any
        allowed = {"d_model", "n_heads", "n_layers", "d_ff", "dropout", "max_len", "max_chars", "franco", "use_chars"}
        cfg_clean = {k: v for k, v in cfg.items() if k in allowed}
        char_size = len(char_vocab) if char_vocab else None
        model = TransformerTagger(len(vocab), len(LABELS), char_vocab_size=char_size, **cfg_clean).to(DEVICE)
        state = torch.load(pt, map_location=DEVICE, weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
        model.eval()
        return {
            "model": model, "vocab": vocab, "char_vocab": char_vocab,
            "cfg": cfg_clean, "pt_name": pt.name
        }, None
    except Exception as e:
        return None, f"Model 1 load error: {e}"

@st.cache_resource(show_spinner="Loading Model 2a (Pretrained mBERT / XLM-R)...")
def load_model2():
    try:
        from transformers import AutoTokenizer, AutoModelForTokenClassification
        pt = find_file(["model2_mbert.pt", "model2_lid.pt"])
        xlmr_dir = None
        for cand in [MODELS_DIR / "model2_xlmr_lid", ROOT / "models/model2_xlmr_lid"]:
            if cand.exists() and (cand / "config.json").exists():
                xlmr_dir = cand
                break
        if pt is not None:
            model_name = "bert-base-multilingual-cased"
            tok = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=len(LABELS)).to(DEVICE)
            state = torch.load(pt, map_location=DEVICE, weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state, strict=False)
            model.eval()
            return {"model": model, "tok": tok, "name": pt.name, "type": "mbert"}, None
        elif xlmr_dir is not None:
            tok = AutoTokenizer.from_pretrained(str(xlmr_dir))
            model = AutoModelForTokenClassification.from_pretrained(str(xlmr_dir)).to(DEVICE)
            model.eval()
            return {"model": model, "tok": tok, "name": "model2_xlmr_lid", "type": "xlmr"}, None
        return None, "No pretrained LID weights found (model2_mbert.pt / model2_xlmr_lid)"
    except Exception as e:
        return None, f"Model 2 load error: {e}"

@st.cache_resource(show_spinner="Loading Toxicity Model...")
def load_tox():
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        labels_file = find_file(["tox_labels.json"])
        if labels_file:
            tox_labels = json.loads(labels_file.read_text(encoding="utf-8")).get("labels", ["class_0","class_1","class_2","class_3","class_4"])
        else:
            tox_labels = ["class_0","class_1","class_2","class_3","class_4"]
        pt = find_file(["model2b_tox.pt", "model3_multitask.pt"])
        xlmr_tox_dir = None
        for cand in [MODELS_DIR / "model2_xlmr_tox", ROOT / "models/model2_xlmr_tox"]:
            if cand.exists() and (cand / "config.json").exists() and (
                (cand / "model.safetensors").exists() or (cand / "pytorch_model.bin").exists()
            ):
                xlmr_tox_dir = cand
                break
        if pt is not None and pt.name == "model2b_tox.pt":
            tok = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
            model = AutoModelForSequenceClassification.from_pretrained("bert-base-multilingual-cased", num_labels=len(tox_labels)).to(DEVICE)
            state = torch.load(pt, map_location=DEVICE, weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state, strict=False)
            model.eval()
            return {"model": model, "tok": tok, "labels": tox_labels, "name": pt.name}, None
        elif xlmr_tox_dir is not None:
            tok = AutoTokenizer.from_pretrained(str(xlmr_tox_dir))
            model = AutoModelForSequenceClassification.from_pretrained(str(xlmr_tox_dir)).to(DEVICE)
            model.eval()
            return {"model": model, "tok": tok, "labels": tox_labels, "name": "model2_xlmr_tox"}, None
        elif pt is not None and pt.name == "model3_multitask.pt":
            from cs_hf import MultiTaskModel
            tok = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
            model = MultiTaskModel(len(tox_labels)).to(DEVICE)
            state = torch.load(pt, map_location=DEVICE, weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state, strict=False)
            model.eval()
            return {"model": model, "tok": tok, "labels": tox_labels, "name": pt.name, "multitask": True}, None
        return None, "No toxicity weights found"
    except Exception as e:
        return None, f"Toxicity load error: {e}"

# ----------------------------------------------------------------------------- inference functions
def predict_model1(tokens, normalizer_mode):
    m1, err = load_model1()
    if m1 is None:
        return None, err
    from cs_torch import TagDataset, evaluate
    import torch.nn as nn
    norm = make_normalizer(normalizer_mode, lex)
    cfg = m1["cfg"]
    try:
        ds = TagDataset([(0, tokens, ["EN"]*len(tokens))], m1["vocab"], m1["char_vocab"],
                        cfg.get("max_len", 96), cfg.get("max_chars", 16), norm)
        loss, df = evaluate(m1["model"], torch.utils.data.DataLoader(ds, batch_size=1), ds,
                            nn.CrossEntropyLoss(ignore_index=-100), DEVICE)
        preds = df["pred"].tolist()
        confs = df["conf"].tolist() if "conf" in df.columns else [0.0]*len(preds)
        return list(zip(preds, confs)), None
    except Exception as e:
        return None, f"M1 inference error: {e}"

@torch.no_grad()
def predict_pretrained(tokens, normalizer_mode):
    m2, err = load_model2()
    if m2 is None:
        return None, err
    norm = make_normalizer(normalizer_mode, lex)
    words = [norm(t) if norm else t for t in tokens]
    tok = m2["tok"]
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=96, return_tensors="pt")
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    logits = m2["model"](**enc).logits[0]
    probs = F.softmax(logits, dim=-1).cpu().numpy()
    word_ids = enc.word_ids() if hasattr(enc, "word_ids") else tok(words, is_split_into_words=True, truncation=True, max_length=96).word_ids()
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

@torch.no_grad()
def predict_toxicity(text):
    tx, err = load_tox()
    if tx is None:
        return None, err
    tok = tx["tok"]
    enc = tok(text, truncation=True, max_length=128, padding=True, return_tensors="pt")
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    if tx.get("multitask"):
        logits = tx["model"](enc["input_ids"], enc["attention_mask"], task="tox")
    else:
        logits = tx["model"](**enc).logits
    probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
    return list(zip(tx["labels"], probs.tolist())), None

# ----------------------------------------------------------------------------- UI header
st.markdown("""
<div class="hero">
  <h1>🔀 Cross-Lingual Code-Switching Analyzer</h1>
  <p>Token-Level Language ID (AR / EN / NE / OTHER) &nbsp;|&nbsp; Smart Franco Normalization &nbsp;|&nbsp; 5-Class Toxicity Detection &nbsp;|&nbsp; Real Trained Models</p>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------- Sidebar
with st.sidebar:
    st.header("⚙️ Controls")
    st.caption(f"Device: **{DEVICE.type.upper()}**")
    st.caption(f"Models dir: `{MODELS_DIR}`")

    norm_choice = st.selectbox(
        "Franco Normalization Mode",
        options=["smart", "naive", None],
        format_func=lambda x: {
            "smart": "Smart Franco (Protects English)",
            "naive": "Naive Franco (Normalizes all Latin)",
            None: "Off (Raw tokens)"
        }[x],
        index=0
    )

    models_to_run = st.multiselect(
        "Models to Compare",
        options=["Model 1 (Scratch Transformer)", "Model 2a (mBERT / XLM-R Pretrained)", "Heuristic Weak Baseline"],
        default=["Model 1 (Scratch Transformer)", "Model 2a (mBERT / XLM-R Pretrained)", "Heuristic Weak Baseline"]
    )

    st.markdown("---")
    st.subheader("📌 Preset Examples")
    presets = [
        "el movie كانت gamma gedan",
        "3ayez 7aga fel Cairo 2026 !!!",
        "ana mesh 3arf keda",
        "المشروع ده amazing جداً بس محتاج شغل"
    ]
    preset_choice = st.selectbox("Choose a preset:", ["Custom..."] + presets)
    default_text = preset_choice if preset_choice != "Custom..." else "el movie كانت gamma gedan 3ayez 7aga"

# ----------------------------------------------------------------------------- Main input
text_input = st.text_area("✍️ Enter Code-Mixed Arabic / English / Franco Text:", value=default_text, height=90)

col_btn1, col_btn2 = st.columns([1, 4])
with col_btn1:
    analyze_clicked = st.button("🚀 Analyze", type="primary", use_container_width=True)

# ----------------------------------------------------------------------------- Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🔤 Language ID & Normalization",
    "🛡️ Toxicity Analyzer",
    "📊 Results & Ablations",
    "🧠 From-Scratch Proof"
])

# ============================================================================= TAB 1
with tab1:
    tokens = tokenize(text_input)
    norm_fn = make_normalizer(norm_choice, lex)

    st.subheader("1) Pipeline: Raw Tokens ➔ Smart Normalization")
    if tokens:
        st.caption(f"Total tokens: **{len(tokens)}**")
        pills_html = ""
        for t in tokens:
            nt = norm_fn(t) if norm_fn else t
            changed = (nt != t)
            norm_display = f'<div class="token-norm">➔ {nt}</div>' if changed else ""
            pills_html += f'<div class="token-card"><div class="token-word">{t}</div>{norm_display}</div>'
        st.markdown(pills_html, unsafe_allow_html=True)
    else:
        st.warning("Please enter some text.")

    st.markdown("---")
    st.subheader("2) Token-Level Model Predictions (Color-Coded)")
    if tokens and analyze_clicked:
        results_by_model = {}

        if "Model 1 (Scratch Transformer)" in models_to_run:
            m1_out, err = predict_model1(tokens, norm_choice)
            if err:
                st.warning(f"Model 1: {err}")
            else:
                results_by_model["Model 1 (Scratch Transformer)"] = m1_out

        if "Model 2a (mBERT / XLM-R Pretrained)" in models_to_run:
            m2_out, err = predict_pretrained(tokens, norm_choice)
            if err:
                st.warning(f"Model 2a: {err}")
            else:
                results_by_model["Model 2a (mBERT / XLM-R Pretrained)"] = m2_out

        if "Heuristic Weak Baseline" in models_to_run:
            h_out = []
            for i, t in enumerate(tokens):
                tag = weak_tag(t, i, lex)
                h_out.append((tag, 1.0))
            results_by_model["Heuristic Weak Baseline"] = h_out

        if results_by_model:
            cols = st.columns(len(results_by_model))
            for col, (mname, preds) in zip(cols, results_by_model.items()):
                with col:
                    st.markdown(f"#### {mname}")
                    html_cards = ""
                    for tok, (tag, conf) in zip(tokens, preds):
                        cls = f"tag-{tag}" if tag in LABELS else "tag-OTHER"
                        pct = f"{conf*100:.0f}%" if conf > 0 else ""
                        html_cards += f'''
                        <div class="token-card">
                          <div class="token-word">{tok}</div>
                          <span class="badge-sm {cls}">{tag} {pct}</span>
                        </div>'''
                    st.markdown(html_cards, unsafe_allow_html=True)

            # Summary table
            st.markdown("---")
            st.subheader("3) Side-by-Side Token Comparison Table")
            rows = []
            for i, tok in enumerate(tokens):
                row = {"pos": i, "token": tok, "normalized": norm_fn(tok) if norm_fn else tok, "script": token_script(tok)}
                for mname, preds in results_by_model.items():
                    row[mname] = preds[i][0]
                rows.append(row)
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.error("No models produced predictions. Check that model weight files are accessible.")
    else:
        st.info("👆 Press **Analyze** to run the selected models on this text.")

# ============================================================================= TAB 2
with tab2:
    st.subheader("🛡️ Downstream Task: 5-Class Toxicity Detection")
    tox_text = st.text_area("Text for toxicity check:", value=text_input, height=80, key="tox_input")
    if st.button("Run Toxicity Model", type="primary"):
        with st.spinner("Running toxicity classifier..."):
            tox_out, err = predict_toxicity(tox_text)
        if err:
            st.warning(f"Toxicity model unavailable: {err}")
        else:
            tox_out_sorted = sorted(tox_out, key=lambda x: x[1], reverse=True)
            top_label, top_prob = tox_out_sorted[0]
            st.success(f"**Predicted Class:** `{top_label}` &nbsp; (Confidence: **{top_prob*100:.1f}%**)")
            df_tox = pd.DataFrame(tox_out_sorted, columns=["Class", "Probability"])
            st.bar_chart(df_tox.set_index("Class"))
            st.dataframe(df_tox.style.format({"Probability": "{:.3%}"}), use_container_width=True)

# ============================================================================= TAB 3
with tab3:
    st.subheader("📊 Gold Evaluation Results & Required Ablations")
    res_dir = ROOT / "reports" / "results"
    comp_file = res_dir / "final_model_comparison.csv"
    if comp_file.exists():
        st.markdown("#### Final Model Comparison (Gold Test)")
        comp_df = pd.read_csv(comp_file)
        st.dataframe(comp_df, use_container_width=True)
        st.bar_chart(comp_df.set_index("Model")["Macro-F1"])

    ab_file = res_dir / "ablation_results.csv"
    if ab_file.exists():
        st.markdown("#### Required Ablations (Franco Norm & Char Features)")
        ab_df = pd.read_csv(ab_file)
        st.dataframe(ab_df, use_container_width=True)
        st.bar_chart(ab_df.set_index("condition")["test_macro_f1"])

    rob_file = res_dir / "robustness_results.csv"
    if rob_file.exists():
        st.markdown("#### Bonus: Robustness to Switch Rate")
        rob_df = pd.read_csv(rob_file)
        st.dataframe(rob_df, use_container_width=True)
        st.line_chart(rob_df.set_index("switch_rate")["macro_f1"])

    qual_file = res_dir / "qual_wrong_Model2a_mBERT.csv"
    if qual_file.exists():
        st.markdown("#### Qualitative Error Analysis Sample")
        st.dataframe(pd.read_csv(qual_file).head(10), use_container_width=True)

# ============================================================================= TAB 4
with tab4:
    st.subheader("🧠 From-Scratch Transformer Verification (`cs_torch.selftest()`)")
    if st.button("Run Scratch Transformer Self-Test"):
        try:
            from cs_torch import selftest
            selftest()
            st.success("✅ `selftest()` PASSED: attention shapes, causal mask, padding mask, softmax rows sum to 1.")
        except Exception as e:
            st.error(f"selftest error: {e}")
    st.markdown("""
    **Implementation checklist (no `nn.Transformer*` / `nn.MultiheadAttention`):**
    - Scaled Dot-Product Attention (`matmul` + `softmax` + \(\sqrt{d_k}\))
    - Multi-Head Attention (self & cross)
    - Padding Mask & Causal Mask (`torch.tril`)
    - Sinusoidal Positional Encoding
    - Encoder & Decoder Layers with Residual + LayerNorm
    - Character-level CNN branch (ablated)
    """)