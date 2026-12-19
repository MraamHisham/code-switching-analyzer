# Cross-Lingual Code-Switching Analyzer: A Multi-Approach Study on Arabic-English Code-Mixed Social Media Text

**Team Members:** mraam hisham 2305515, abdelrahim  2305460 , yasmin mohamed 2305475,marian hossam  2305473  
**Course:** Natural Language Processing — Final Project (Option 1)  
**Institution:** Alexandria National University  

---

## Abstract
We present a complete NLP system for Arabic-English (and Arabizi/Franco-English) code-switched social media text. The system addresses three tasks: (1) word-level language identification (AR/EN/NE/OTHER), (2) script and variant normalization of Franco (Arabizi) words, and (3) downstream toxicity detection robust to mixed-language input. We implement and compare three modeling approaches: a Transformer encoder built from scratch in PyTorch, a fine-tuned multilingual pretrained encoder (mBERT/XLM-R), and a multitask shared-encoder model with two heads. On the hand-annotated gold sample, the multitask shared model achieves the highest token-level Macro-F1 (0.2647; accuracy 0.5300) and the highest expanded gold Macro-F1 (0.8073; NE F1 0.6207), while the fine-tuned mBERT baseline reaches Macro-F1 0.2608 on the same evaluation set. The from-scratch Transformer achieves Macro-F1 0.2572 with a much smaller parameter budget. For 5-class toxicity detection, the separately trained mBERT classifier achieves Macro-F1 0.2786, whereas the multitask model reaches 0.1075, revealing negative transfer when the two tasks are trained jointly under class imbalance. Required ablations show that smart Franco normalization (+0.0046 test Macro-F1) and character-level features (+0.0067) both improve the from-scratch Transformer, with the combined configuration reaching 0.2885 (+0.0081 over baseline). A controlled translation-based swapping robustness study shows gradual degradation from Macro-F1 0.2608 at 0% switch rate to 0.2170 at 50% switch rate.

---

## 1. Introduction
Code-switching—the mixing of two or more languages within the same sentence or conversation—is pervasive on Arabic social media. Egyptian users frequently alternate between Modern Standard Arabic, Egyptian dialect, English, and Arabizi (Franco, i.e., Arabic written in Latin script with chat digits such as `3ayez` for "I want" and `7aga` for "thing"). Standard monolingual NLP pipelines struggle on such text due to mixed scripts, non-standard spelling, transliteration, and short noisy contexts.

This project develops a complete pipeline covering dataset exploration, preprocessing, tokenization, modeling, evaluation, error analysis, and optional research extensions. We make the following contributions:
1. A reproducible data pipeline with quality checks (missing, duplicate, conflicting labels, train/test leakage) and group-aware splitting to prevent paraphrase leakage.
2. A Transformer encoder-decoder implementation from scratch in PyTorch, including scaled dot-product attention, multi-head attention, padding and causal masks, sinusoidal positional encoding, and residual LayerNorm blocks, without using `nn.Transformer*` or `nn.MultiheadAttention`.
3. A controlled comparison of three modeling families: from-scratch Transformer, fine-tuned multilingual pretrained encoder (mBERT/XLM-R), and a multitask shared encoder with language-ID and toxicity heads.
4. Required ablations on Franco normalization and character-level features, plus a translation-based robustness study and a zero-shot transfer setup.
5. Transparent error analysis by language switch point, script group, sentence type, and toxicity label imbalance.

---

## 2. Dataset Description
We use three public datasets and a team-annotated gold sample:
- **ArzEn Code-Mixed** (`taha-alnasser/ArzEn-CodeMixed`): Arabic-English code-switched transcripts with multiple columns. After cleaning, we split group-aware by `GroundTruth_Arabic` (70/15/15) so paraphrases of the same sentence never cross splits.
- **Egyptian Arabic Toxicity** (`IbrahimAmin/egyptian-arabic-hate-speech`): 5-class toxicity dataset. We filter conflicting duplicate texts and remove train/test overlap before stratified train/dev splitting (90/10); the official test set is kept untouched (N=1634).
- **Arabizi Transliteration** (`arbml/Arabizi_Transliteration`): word-level Franco-to-Arabic lookup pairs used to build the lexicon and for rule-based normalization.
- **Gold Sample** (`data/gold/gold_final.csv`): a team-annotated token-level gold set with labels `AR`, `EN`, `NE`, `OTHER`, used for all reported language-ID metrics. The gold split is fixed to disk (`data/gold/gold_split.json`) so every model is evaluated on the same sentences.

Key limitations (detailed in `docs/dataset_limitations.md`): all data is Egyptian dialect; the gold set is small (hundreds of tokens), causing wide confidence intervals and very low support for `NE` and `OTHER`; weak heuristic labels contain noise, especially for Franco and named entities; toxicity classes are severely imbalanced.

---

## 3. Data Preprocessing
Preprocessing is task-aware and preserves punctuation, emoji, and digits because they belong to the `OTHER` class and carry sentiment/toxicity signals:
- **Tokenization**: a Unicode-aware regex tokenizer in `cs_common.py` keeps Latin/Franco words, Arabic-script words, Arabic-Indic digits, and single punctuation/emoji characters as separate tokens.
- **Script handling**: Arabic diacritics and tatweel are stripped; NFKC normalization is applied.
- **Franco normalization**: a "smart" normalizer protects genuine English words via an English vocabulary built from the training split, then maps known Franco entries through the Arabizi lexicon and applies rule-based digit/letter transliteration for unseen Franco-like tokens (digits 2–9 with Latin letters). A "naive" variant is implemented for ablation to show the cost of over-normalizing English words.
- **Weak labeling**: heuristic weak tags from script plus lexicon are used only as additional training signal for weak sentences; all reported scores are computed strictly on the gold sample.
- **Splits and leakage control**: sentences sharing normalized token keys with gold are excluded from weak training; gold sentence IDs are split 70/15/15 at sentence level and saved to `gold_split.json`.

---

## 4. Model Architectures

We implement and compare three distinct modeling approaches, all sharing the same gold evaluation splits and preprocessing utilities (`cs_common.py`).

### 4.1 Model 1: Transformer Built From Scratch (PyTorch)
To demonstrate a deep understanding of internal Transformer mechanics, Model 1 is implemented entirely from scratch in `cs_torch.py` using only basic PyTorch primitives (`Linear`, `Embedding`, `LayerNorm`, `Dropout`, `Conv1d`, `matmul`, `softmax`). No `nn.Transformer`, `nn.TransformerEncoder`, `nn.TransformerDecoder`, or `nn.MultiheadAttention` modules are used.

Components implemented:
- **Scaled Dot-Product Attention**: computes \(\text{softmax}(QK^T / \sqrt{d_k})V\) with numerical stability and dropout on attention weights.
- **Multi-Head Attention**: linearly projects queries, keys, and values into \(h=4\) heads of dimension \(d_k = d_{\text{model}} / h\), performs parallel scaled dot-product attention, and concatenates outputs through a final linear projection. Both self-attention and encoder-decoder cross-attention are supported.
- **Masking**: explicit padding masks (1 = real token, 0 = pad) and lower-triangular causal masks (`torch.tril`) to prevent future token leakage during autoregressive decoding. A built-in `selftest()` verifies mask shapes and causal properties.
- **Positional Encoding**: sinusoidal positional encodings added to token embeddings.
- **Encoder / Decoder Layers**: multi-head self-attention, position-wise feed-forward network (\(d_{\text{ff}} = 256\)), residual connections, and LayerNorm.
- **Tagging Head & Character Branch**: a linear classification head outputs 4 token-level tags (`OTHER`, `AR`, `EN`, `NE`). For the character-level feature ablation, a parallel character embedding + 1D-CNN branch is concatenated with word embeddings before the encoder.
- **Default configuration**: `d_model=128`, `n_heads=4`, `n_layers=2`, `d_ff=256`, `dropout=0.2`.

### 4.2 Model 2: Fine-Tuned Pretrained Multilingual Encoder (mBERT / XLM-R)
Model 2 fine-tunes `bert-base-multilingual-cased` (with XLM-R variants also explored in expanded honest-gold evaluations) using Hugging Face `transformers`.
- **Model 2a (Token-Level Language ID)**: `AutoModelForTokenClassification` with 4 labels. Word-level supervision is mapped to WordPiece sub-tokens: only the first sub-token of each word receives the gold/weak label, while continuation sub-tokens and special tokens (`[CLS]`, `[SEP]`, padding) receive `-100` and are ignored by cross-entropy loss. Two data conditions are compared: *mixed* (weak sentences + gold-train oversampled \(\times 3\)) and *gold-only*.
- **Model 2b (Toxicity Classification)**: `AutoModelForSequenceClassification` with 5 toxicity labels, using the `[CLS]` representation, class-weighted cross-entropy loss, and full fine-tuning of all encoder layers.
- **Tokenizer behavior**: mBERT splits Arabic-script and Franco words into multiple WordPieces (analyzed in `fragmentation_report`); Latin English words are often kept whole or split into 1–2 pieces, whereas unseen Arabizi tokens fragment heavily.

### 4.3 Model 3: Multitask Shared Encoder
Model 3 (`MultiTaskModel` in `cs_hf.py`) uses a single shared multilingual encoder (`bert-base-multilingual-cased`) with two task-specific heads:
1. **Language-ID head**: linear projection over sequence hidden states, producing `(batch, seq_len, 4)` for token-level tagging.
2. **Toxicity head**: linear projection over the `[CLS]` pooled vector, producing `(batch, 5)` for 5-class toxicity.
Both tasks are trained jointly in every optimization step: language-ID loss (token-level weighted cross-entropy) and toxicity loss (sentence-level class-weighted cross-entropy) are summed before backpropagation. This allows comparison against separately trained Model 2a and Model 2b under identical data and hyperparameters.

### 4.4 Architectural Diagrams
```text
Model 1 (Scratch Transformer Tagger):
  tokens -> [Word Embedding + Sinusoidal PE (+ optional Char-CNN)] 
         -> [Encoder Layer x 2: MHSA + Add&Norm + FFN + Add&Norm] 
         -> [Linear Head] -> [AR / EN / NE / OTHER tags]

Model 3 (Multitask Shared Encoder):
  tokens -> [Shared mBERT Encoder]
              ├──> sequence hidden states -> [Lang Head Linear] -> (B, T, 4)
              └──> [CLS] pooled vector   -> [Tox Head Linear]  -> (B, 5)
5. Model Training
5.1 Training Configuration and Hyperparameters
All neural models are trained with Adam/AdamW, gradient clipping (max_norm=1.0), and early stopping on gold validation Macro-F1.

Model 1 (Scratch): batch size 32, Adam optimizer, dropout 0.2, trained on combined weak training sentences + gold-train, monitoring gold-val Macro-F1. Ablation runs vary Franco normalization (None, smart, naive) and character features (False, True) under identical budgets.

Model 2a / 2b and Model 3 (Pretrained): AdamW with learning rate 3e-5, weight decay 0.01, linear warmup (10% of total steps), batch size 16, max sequence length 96 (LID) / 128 (toxicity), up to 4 epochs with early stopping patience 2 (8 epochs for gold-only LID). Inverse-frequency square-root class weights are applied to handle toxicity and tag imbalance.

Gold Oversampling: In mixed LID training, gold-train sentences are oversampled 
×
3
×3 to ensure strong signal from hand-annotated tokens.

Seeds: Base runs use seed 42; ablations are evaluated across seeds 42, 43, 44 in 06_ablations.py to measure variance.

5.2 Training and Validation Loss Curves
Training dynamics are monitored and saved as figures:

Model 1 training/validation loss and val Macro-F1: reports/figures/model1_curves.png (and augmented variants reports/model1_aug_loss.png, reports/model1_chars_loss.png).

Model 2 LID curves: reports/figures/model2_curves.png and reports/model2_lid_loss.png.

Model 2 toxicity curves: reports/model2_tox_loss.png.
Validation loss is logged per epoch and the best checkpoint (by val Macro-F1) is restored before test evaluation.

5.3 Training Difficulties
Small gold sample and noisy weak labels: gold annotations cover hundreds of tokens, while heuristic weak labels have errors on Franco, named entities, and punctuation; models trained only on gold overfit quickly (Model 2-gold drops to Macro-F1 0.1879), while mixed training stabilizes performance.

Severe class imbalance and label noise in toxicity: conflicting duplicate texts were removed from train, but minority classes remain scarce, limiting 5-class Macro-F1 (max 0.2786).

Negative transfer in multitask learning: while joint training helps NE detection in expanded gold metrics (F1_NE 0.6207 vs. 0.1000 for XLM-R LID), toxicity Macro-F1 drops from 0.2786 (separate Model 2b) to 0.1075 (Model 3), likely because token-level LID dominates the shared encoder representations and toxicity gradients conflict under class imbalance.

## 6. Model Evaluation

### 6.1 Evaluation Metrics
- **Language Identification (Token-Level)**: Macro-F1 over classes present in the gold set (primary metric), weighted-F1, accuracy, and per-class F1 (`AR`, `EN`, `NE`, `OTHER`). Because the gold test set contains rare classes (`NE`, `OTHER`), we report both `f1_gold_macro` (macro over gold-present classes) and `f1_all_macro` (expanded honest-gold protocol), plus bootstrap 95% confidence intervals by resampling sentences.
- **Toxicity Detection (5-Class)**: Macro-F1, weighted-F1, accuracy, and per-class precision/recall/F1 on the held-out official test set (N=1634).
- **Ablation and Robustness**: Test Macro-F1 across controlled configurations (`06_ablations.py`) and across synthetic switch rates 0.0–0.5 (`08_bonus_research.py`).

### 6.2 Quantitative Results

#### Token-Level Language Identification
| Model | Task | Macro-F1 | Weighted-F1 | Accuracy | N_eval |
|---|---|---|---|---|---|
| Model 1 (scratch) | lang_id | 0.2572 | 0.4740 | 0.4797 | 369 |
| Model 2a (mBERT weak+gold) | lang_id | 0.2608 | 0.4944 | 0.5108 | 417 |
| Model 2-gold (gold only) | lang_id | 0.1879 | 0.4523 | 0.6019 | 417 |
| Model 3 (multitask shared) | lang_id | 0.2647 | 0.4900 | 0.5300 | 417 |

#### Expanded Honest Gold Metrics (`reports/all_models_honest_gold.csv`)
| Model | F1_EN | F1_NE | F1_gold_macro | F1_all_macro |
|---|---|---|---|---|
| M1 no aug | 0.9912 | 0.0000 | 0.4956 | 0.7478 |
| M1 aug1 | 0.9895 | 0.1818 | 0.5856 | 0.7925 |
| M1 aug2 | 0.9890 | 0.0870 | 0.5380 | 0.7687 |
| Model 2 XLM-R (LID) | 0.9904 | 0.1000 | 0.5452 | 0.7724 |
| Model 3 multi-task (LID) | 0.9938 | 0.6207 | 0.8073 | 0.9034 |

#### Downstream 5-Class Toxicity
| Model | Task | Macro-F1 | Weighted-F1 | Accuracy | N_eval |
|---|---|---|---|---|---|
| Model 2b (mBERT tox) | toxicity_5class | 0.2786 | 0.2903 | 0.3439 | 1634 |
| Model 3 (MT shared) | toxicity_5class | 0.1075 | 0.1310 | 0.2690 | 1634 |

### 6.3 Qualitative Examples and Error Analysis
Qualitative predictions are saved in `reports/results/`:
- Correct and incorrect sentence-level examples for Model 1 and Model 2a: `qual_correct_Model1_scratch.csv`, `qual_wrong_Model1_scratch.csv`, `qual_correct_Model2a_mBERT.csv`, `qual_wrong_Model2a_mBERT.csv`.
- **By switch point**: Tokens occurring at a language switch (where `AR` alternates with `EN`) show lower accuracy than tokens inside monolingual runs.
- **By sentence type**: Code-switched sentences (containing both `AR` and `EN`) are significantly harder than monolingual sentences, especially when switching happens within a single sentence (intra-sentential) rather than between sentences (inter-sentential).
- **By script**: Arabic-script tokens and common English words are recognized reliably (F1_EN \(\approx 0.99\) in expanded metrics), while Latin-script Franco tokens (`gold=AR`) and named entities (`NE`) account for most errors due to digit transliteration ambiguity and scarce NE support.
- **Toxicity errors**: Mostly concentrated in minority classes and texts with heavy Franco/mixed script; script-mix breakdown is computed in `07_evaluation_and_error_analysis.py`.

---

## 7. Model Comparison

### 7.1 Which Model Performed Best?
- **Language ID (Primary 4-class Macro-F1)**: **Model 3 (multitask shared encoder)** achieves the highest Macro-F1 (`0.2647`, accuracy `0.5300`, N=417), narrowly ahead of **Model 2a** (`0.2608`, accuracy `0.5108`) and **Model 1 from scratch** (`0.2572`, N=369). In the expanded honest-gold evaluation, **Model 3** is clearly strongest (`F1_gold_macro = 0.8073`, `F1_NE = 0.6207`, `F1_EN = 0.9938`, `F1_all_macro = 0.9034`), showing that joint multilingual representation learning substantially improves named entities and overall token discrimination.
- **Toxicity (5-class Macro-F1)**: **Model 2b (separately trained mBERT)** is much better (`0.2786`) than **Model 3** (`0.1075`). Thus, combining both tasks in one shared model without task-balancing losses causes negative transfer on toxicity.

### 7.2 Traditional/Scratch vs. Transformer-Based vs. Pretrained
- **From-scratch Transformer (Model 1)** is competitive with pretrained mBERT on raw 4-class Macro-F1 (`0.2572` vs. `0.2608`) and runs in ~0.3 min per ablation configuration, demonstrating that a compact custom encoder (`d_model=128`, 2 layers) can learn token-level code-switching patterns with proper weak-label augmentation (M1 aug1 reaches `0.5856` honest gold macro vs. `0.4956` without augmentation).
- **Pretrained mBERT/XLM-R (Model 2)** brings strong subword representations and English/Arabic priors (`F1_EN > 0.99`), but suffers on unseen Franco words because WordPiece splits Arabizi tokens aggressively; training gold-only overfits (`0.1879`), while adding weak data recovers strong performance (`0.2608`).
- **Multitask shared encoder (Model 3)** benefits NE recognition (`F1_NE = 0.6207`) but requires careful loss balancing for toxicity; otherwise toxicity gradients are overwhelmed.

### 7.3 Required Ablations (Model 1 Architecture)
| Condition | Franco | Char Features | Val Macro-F1 | Test Macro-F1 | Time (min) |
|---|---|---|---|---|---|
| baseline | False | False | 0.2759 | 0.2804 | 0.3 |
| franco_norm | True | False | 0.2826 | 0.2850 | 0.3 |
| char_features | False | True | 0.2785 | 0.2871 | 0.7 |
| franco_char | True | True | 0.2798 | 0.2885 | 0.7 |

- **Smart Franco normalization** improves test Macro-F1 by `+0.0046` while protecting genuine English words via the lexicon (naive normalization harms English tokens).
- **Character-level CNN features** improve test Macro-F1 by `+0.0067` because they capture digit-Franco patterns (`3ayez`, `7aga`) and Arabic morphology without relying solely on word vocabularies.
- **Combining both** yields the best configuration (`0.2885`, `+0.0081` over baseline).

### 7.4 Robustness Study (Bonus)
Using controlled translation-based word swapping with label updates (`08_bonus_research.py`):
| Switch Rate | Macro-F1 |
|---|---|
| 0.0 | 0.2608 |
| 0.1 | 0.2567 |
| 0.2 | 0.2498 |
| 0.3 | 0.2355 |
| 0.5 | 0.2170 |
Performance degrades smoothly as switching ratio increases, confirming sensitivity to intra-sentential switches and motivating switch-aware training or data augmentation.

### 7.5 Training Time, Compute, and Challenges
- Scratch Transformer training completes in ~0.3–0.7 minutes on CPU/GPU due to compact size (`d_model=128`).
- Pretrained mBERT/XLM-R training requires GPU acceleration; full model checkpoints (`*.pt`, `*.safetensors`) are large and excluded from Git via `.gitignore`.
- Main challenges: tiny gold sample, noisy weak labels for Franco/NE, severe toxicity class imbalance, and multitask gradient interference.

### 7.6 Limitations
1. **Dialect coverage**: All datasets are Egyptian Arabic; dialect-level generalization (Levantine/Gulf/Maghrebi) could not be evaluated.
2. **Evaluation mismatch across models**: Model 1 was evaluated on 369 aligned gold tokens while Models 2/3 cover 417 tokens after subword alignment/filtering; both are reported transparently.
3. **Rare classes**: `NE` and `OTHER` have very low support; Macro-F1 is strongly affected by these classes.
4. **Toxicity label noise**: Conflicting labels exist in the original training data; even after cleaning, minority classes remain hard.

---

## 8. Conclusion and Future Work
We built an end-to-end Arabic-English code-switching analyzer comparing a from-scratch Transformer, fine-tuned multilingual encoders, and a multitask shared encoder. The from-scratch model proves competitive with a minimal parameter budget and benefits clearly from smart Franco normalization and character features. The multitask model excels on language-ID/NE detection in expanded gold metrics, while separate mBERT training remains superior for toxicity under severe class imbalance. Future work includes dialect-aware pretraining, switch-aware loss functions, larger gold annotations with IAA, and loss-balanced multitask training.

---

## Ethics and Limitations Statement
All datasets are publicly available research datasets; no private user data or test labels were used. The toxicity classifier is trained on Egyptian Arabic and exhibits biases from class imbalance and dialect narrowness; it should not be deployed for automated moderation without human review. Reported limitations are stated transparently in `docs/dataset_limitations.md`.

**Declaration of AI-Tool Use**: AI assistants were used for code scaffolding, documentation formatting, and debugging. All code, experiments, and reported numbers were reviewed, executed, and validated by the team; all results are reproducible from this repository.

---

## References
1. ArzEn Code-Mixed dataset (`taha-alnasser/ArzEn-CodeMixed`).
2. Egyptian Arabic Hate Speech dataset (`IbrahimAmin/egyptian-arabic-hate-speech`).
3. Arabizi Transliteration dataset (`arbml/Arabizi_Transliteration`).
4. LinCE Benchmark (Linguistic Code-switching Evaluation).
5. Vaswani et al. (2017). *Attention Is All You Need*.
6. Devlin et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers*.
7. Conneau et al. (2020). *Unsupervised Cross-lingual Representation Learning at Scale (XLM-R)*.

---

## Appendix A: Annotation Guidelines Summary
Full guidelines are in `docs/ANNOTATION_GUIDELINES.md`. Labels: `AR` (Arabic script or Franco/Arabizi), `EN` (genuine English), `NE` (named entities), `OTHER` (punctuation, emoji, digits, mentions). Schema: `sent_id,pos,token,gold_tag` in `data/gold/gold_final.csv`. Cohen's kappa IAA hook is provided in `02_preprocessing_and_annotation.py`.

## Appendix B: Individual Contribution Statement
| Member | Code Owned | Experiments | Analysis | Writing |
|---|---|---|---|---|
| [Member 1] | `cs_torch.py`, `03_model1_scratch.py` | Model 1 training & ablations | Switch-point error analysis | §4.1, §5, §6 |
| [Member 2] | `cs_hf.py`, `04_model2_mbert_token.py`, `05_model2b_model3.py` | Model 2a/2b/3 runs | Toxicity error analysis | §4.2, §4.3, §7 |
| [Member 3] | `01_data_exploration.py`, `02_preprocessing_and_annotation.py`, `cs_common.py` | Data pipeline & IAA | Dataset limitations | §2, §3 |
| [Member 4] | `07_evaluation_and_error_analysis.py`, `08_bonus_research.py` | Robustness & evaluation | Qualitative examples | §6, §8, App. A |
| [Member 5] | `README.md`, `requirements.txt`, demo/docs | Demo & reproducibility | Consistency check | §1, Conclusion, Ethics |

*No member lists "visualization", "evaluation", or "writing/presentation" alone; every contribution covers implementation and experiments for model creation.*