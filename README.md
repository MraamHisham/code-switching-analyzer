# Cross-Lingual Code-Switching Analyzer
**NLP Final Project, Option 1 (with bonus)** - Alexandria National University

A system for Arabic-English (and Franco/Arabizi-English) code-switched text that performs:

1. **Word-level language identification (LID):** every token is tagged `AR`, `EN`, `NE` or `OTHER`.
2. **Script and variant normalization:** Franco/Arabizi words (e.g. `3ayez`, `7aga`) are mapped to Arabic script.
3. **Downstream toxicity detection:** 5-class toxicity classification on Egyptian Arabic text.

Three modeling approaches are implemented and compared:

| Model | Description |
|---|---|
| **Model 1** | Transformer encoder written from scratch in PyTorch (no `nn.Transformer*`, no `nn.MultiheadAttention`) |
| **Model 2** | Fine-tuned pretrained multilingual encoder (Hugging Face): 2a for token-level LID, 2b for toxicity |
| **Model 3** | Multitask model: one shared encoder with an LID head and a toxicity head, trained jointly |

## Quick start

```bash
git clone https://github.com/MraamHisham/code-switching-analyzer.git
cd code-switching-analyzer
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run the pipeline in order (every script reads and writes inside the repository folder):

```bash
python 01_data_exploration.py
python 02_preprocessing_and_annotation.py
python 03_model1_scratch.py
python 04_model2_mbert_token.py
python 05_model2b_model3.py
python 06_ablations.py
python 07_evaluation_and_error_analysis.py
python 08_bonus_research.py
```

Trained weights are written to `models/` (git-ignored because of their size). The Streamlit demo needs them:

```bash
streamlit run streamlit_app.py
```

**Reproducibility notes**

- Seed is fixed to 42 (the ablations use seeds 42, 43, 44).
- Datasets are downloaded from the Hugging Face Hub on first run, so an internet connection is required.
- Optional environment variables: `CS_ROOT` (use another project folder), `FORCE_SPLITS=1`, `EPOCHS`, `MAX_WEAK`, `FRANCO=1`, `TOX_MAX_TRAIN`.
- A GPU is recommended for scripts 04, 05 and 08. Script 03 and the ablations run on CPU.

## Repository structure

```text
.
|-- 01_data_exploration.py               # loading, quality checks, splits, plots
|-- 02_preprocessing_and_annotation.py   # gold validation, lexicons, fixed split, IAA
|-- 03_model1_scratch.py                 # Model 1: from-scratch Transformer
|-- 04_model2_mbert_token.py             # Model 2a: pretrained encoder, token-level LID
|-- 05_model2b_model3.py                 # Model 2b (toxicity) + Model 3 (multitask)
|-- 06_ablations.py                      # Franco normalization / character features
|-- 07_evaluation_and_error_analysis.py  # final tables + switch-point / script error analysis
|-- 08_bonus_research.py                 # robustness, zero-shot transfer, dataset release
|-- cs_common.py                         # tokenization, lexicons, metrics
|-- cs_torch.py                          # Transformer from scratch (attention, masks, encoder, decoder)
|-- cs_hf.py                             # Hugging Face datasets + MultiTaskModel
|-- streamlit_app.py                     # interactive demo (bonus)
|-- data/{gold,splits,vocab}/
|-- reports/{figures,results}/
`-- docs/                                # report, annotation guidelines, dataset limitations
```

## Datasets

- **ArzEn Code-Mixed** (`taha-alnasser/ArzEn-CodeMixed`): Arabic-English code-switched transcripts, split group-aware by `GroundTruth_Arabic` to prevent paraphrase leakage.
- **Egyptian Arabic Toxicity** (`IbrahimAmin/egyptian-arabic-hate-speech`): 5-class toxicity; the official test split is kept untouched.
- **Arabizi Transliteration** (`arbml/Arabizi_Transliteration`): Franco-to-Arabic word pairs used for the lexicon and normalization.
- **Gold sample** (`data/gold/gold_final.csv`): team-annotated token-level set (`AR/EN/NE/OTHER`). Guidelines: `docs/ANNOTATION_GUIDELINES.md`.

## Results

> **Status:** the numbers below come from earlier runs and are being re-generated with a single unified
> evaluation (same test set for all models). The final tables live in `reports/results/` and `docs/report.md`.

Token-level LID (gold set):

| Model | Macro-F1 | Weighted-F1 | Accuracy | N tokens |
|---|---|---|---|---|
| Model 1 (scratch) | 0.2572 | 0.4740 | 0.4797 | 369 |
| Model 2a (mBERT, weak+gold) | 0.2608 | 0.4944 | 0.5108 | 417 |
| Model 2 (gold only) | 0.1879 | 0.4523 | 0.6019 | 417 |
| Model 3 (multitask) | 0.2647 | 0.4900 | 0.5300 | 417 |

Toxicity (5-class):

| Model | Macro-F1 | Weighted-F1 | Accuracy | N |
|---|---|---|---|---|
| Model 2b (mBERT) | 0.2786 | 0.2903 | 0.3439 | 1634 |
| Model 3 (multitask) | 0.1075 | 0.1310 | 0.2690 | 1634 |

Ablations on Model 1 (Franco normalization / character features) and the robustness study are in
`reports/results/ablation_results.csv` and `reports/results/robustness_results.csv`.
Full discussion: `docs/report.md` (PDF: `docs/report.pdf`).

## Limitations

Egyptian dialect only; small gold sample with very few `NE` tokens; weak (rule-based) labels for training;
severe class imbalance and label noise in the toxicity data. Details: `docs/dataset_limitations.md`.

## Individual contribution statement

| Member | Code owned | Experiments | Analysis |
|---|---|---|---|
| Mraam Hisham (2305515) | TODO | TODO | TODO |
| Abdelrahim (2305460) | TODO | TODO | TODO |
| Yasmin Mohamed (2305475) | TODO | TODO | TODO |
| Marian Hossam (2305473) | TODO | TODO | TODO |

## Declaration of AI-tool use

AI assistants were used for code scaffolding, documentation formatting and debugging. The team reviewed,
ran and validated all code and reported numbers, and can explain every part of the project.