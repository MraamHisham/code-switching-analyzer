# Cross-Lingual Code-Switching Analyzer (NLP Final Project — Option 1)

## Overview
Complete NLP system for Arabic-English (and Arabizi/Franco-English) code-switched social media text, addressing three tasks:
1. **Word-level language identification**: tag each token as `AR`, `EN`, `NE`, or `OTHER`.
2. **Script and variant normalization**: handle Franco/Arabizi (e.g., `3ayez`, `7aga`) and dialect spellings.
3. **Downstream toxicity detection**: 5-class toxicity classification robust to mixed-language text.

Three modeling approaches are implemented and compared:
- **Model 1**: Transformer encoder built from scratch in PyTorch (no `nn.Transformer*` / `nn.MultiheadAttention`).
- **Model 2**: Fine-tuned multilingual pretrained encoder (mBERT / XLM-R) for token-level LID (2a) and toxicity (2b).
- **Model 3**: Multitask shared encoder with two heads (language ID + toxicity), trained jointly.

## Repository Structure
```text
.
├── 01_data_exploration.py              # Dataset loading, quality checks, splits, visualizations
├── 02_preprocessing_and_annotation.py  # Gold validation, lexicons, fixed split, IAA hook
├── 03_model1_scratch.py                # Model 1: from-scratch Transformer
├── 04_model2_mbert_token.py            # Model 2a: pretrained encoder for token-level LID
├── 05_model2b_model3.py                # Model 2b (toxicity) + Model 3 (multitask)
├── 06_ablations.py                     # Required ablations (Franco norm, char features)
├── 07_evaluation_and_error_analysis.py # Final tables + switch/script error analysis
├── 08_bonus_research.py                # Robustness study + zero-shot transfer + dataset release
├── cs_common.py                        # Shared tokenization, lexicons, metrics
├── cs_torch.py                         # From-scratch Transformer + masks + attention
├── cs_hf.py                            # HuggingFace datasets + MultiTaskModel
├── data/
│   ├── gold/gold_final.csv             # Hand-annotated gold token table
│   ├── splits/                         # Group-aware splits (ArzEn, toxicity, Arabizi)
│   └── vocab/                          # Word/char vocabularies and tag mappings
├── reports/
│   ├── figures/                        # Loss curves, confusion matrices
│   └── results/                        # Prediction files, comparison & ablation tables
├── docs/
│   ├── ANNOTATION_GUIDELINES.md        # Token-level annotation rules & edge cases
│   └── dataset_limitations.md          # Dataset biases and limitations
├── requirements.txt
└── README.md
Datasets
ArzEn Code-Mixed (taha-alnasser/ArzEn-CodeMixed): Arabic-English code-switched transcripts. Split group-aware by GroundTruth_Arabic to prevent paraphrase leakage.

Egyptian Arabic Toxicity (IbrahimAmin/egyptian-arabic-hate-speech): 5-class toxicity dataset. Train/dev split stratified; official test untouched.

Arabizi Transliteration (arbml/Arabizi_Transliteration): word-level Franco-to-Arabic lookup pairs.

Gold Sample (data/gold/gold_final.csv): team-annotated token-level gold set (AR/EN/NE/OTHER) used for all reported LID numbers.

Setup & Reproducibility
bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
Run scripts in order:

bash
python 01_data_exploration.py
python 02_preprocessing_and_annotation.py
python 03_model1_scratch.py
python 04_model2_mbert_token.py
python 05_model2b_model3.py
python 06_ablations.py
python 07_evaluation_and_error_analysis.py
python 08_bonus_research.py
Seeds: fixed to 42 (ablations use seeds 42, 43, 44).

Large model weights (*.pt, *.safetensors, *.bin) are excluded from Git via .gitignore.

Environment variables: CS_ROOT, FORCE_SPLITS=1, EPOCHS, MAX_WEAK, FRANCO=1, TOX_MAX_TRAIN.

Main Results (Gold Evaluation)
Token-Level Language Identification
Model	Task	Macro-F1	Weighted-F1	Accuracy	N_eval
Model 1 (scratch)	lang_id	0.2572	0.4740	0.4797	369
Model 2a (mBERT weak+gold)	lang_id	0.2608	0.4944	0.5108	417
Model 2-gold (gold only)	lang_id	0.1879	0.4523	0.6019	417
Model 3 (multitask shared)	lang_id	0.2647	0.4900	0.5300	417
Expanded Gold Honest Metrics (reports/all_models_honest_gold.csv)
Model	F1_EN	F1_NE	F1_gold_macro	F1_all_macro
M1 no aug	0.9912	0.0000	0.4956	0.7478
M1 aug1	0.9895	0.1818	0.5856	0.7925
M1 aug2	0.9890	0.0870	0.5380	0.7687
Model 2 XLM-R (LID)	0.9904	0.1000	0.5452	0.7724
Model 3 multi-task (LID)	0.9938	0.6207	0.8073	0.9034
Downstream Toxicity (5-class)
Model	Task	Macro-F1	Weighted-F1	Accuracy	N_eval
Model 2b (mBERT tox)	toxicity_5class	0.2786	0.2903	0.3439	1634
Model 3 (MT shared)	toxicity_5class	0.1075	0.1310	0.2690	1634
Note: Toxicity macro-F1 is low due to severe class imbalance and ambiguous/conflicting labels; Model 3 shows negative transfer on toxicity while improving NE/overall LID metrics.

Ablations (Model 1 Architecture)
Condition	Franco	Char	Val Macro-F1	Test Macro-F1	Time (min)
baseline	False	False	0.2759	0.2804	0.3
franco_norm	True	False	0.2826	0.2850	0.3
char_features	False	True	0.2785	0.2871	0.7
franco_char	True	True	0.2798	0.2885	0.7
Both smart Franco normalization and character-level features improve test Macro-F1; combining both yields the best score (+0.0081 over baseline).

Bonus: Robustness Study
Controlled translation-based word swapping (with label updates) at rates 0.0 -> 0.5:

Switch Rate	Macro-F1
0.0	0.2608
0.1	0.2567
0.2	0.2498
0.3	0.2355
0.5	0.2170
Limitations
Key points: Egyptian dialect only, small gold sample, noisy weak labels, rare NE/OTHER classes, and severe toxicity class imbalance.

Individual Contribution Statement
Member	Code Owned	Experiments	Analysis	Writing
[Member 1]	cs_torch.py, 03_model1_scratch.py	Model 1 training & ablations	Switch-point error analysis	Architecture & Training
[Member 2]	cs_hf.py, 04_model2_mbert_token.py, 05_model2b_model3.py	Model 2a/2b/3 runs	Toxicity error analysis	Pretrained & Multitask
[Member 3]	01_data_exploration.py, 02_preprocessing_and_annotation.py, cs_common.py	Data pipeline & IAA	Dataset limitations	Dataset & Preprocessing
[Member 4]	07_evaluation_and_error_analysis.py, 08_bonus_research.py	Robustness & evaluation	Qualitative examples	Evaluation & Bonus
[Member 5]	README.md, requirements.txt, demo/docs	Demo & reproducibility	Consistency check	Intro, Conclusion, Ethics
Declaration of AI-Tool Use
AI assistants were used for code scaffolding, documentation formatting, and debugging. All code, experiments, and reported numbers were reviewed, executed, and validated by the team; all results are reproducible from this repository.

text
