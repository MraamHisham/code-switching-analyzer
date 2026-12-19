# Dataset Limitations and Biases
- **Dialect coverage**: All datasets are Egyptian Arabic only; dialect-level error analysis across dialects (Levantine/Gulf/Maghrebi) is not possible.
- **ArzEn corpus**: Transcript-style; informal social-media Franco, emoji, and hashtags are under-represented. Paraphrases require group-aware splitting.
- **Weak labels**: Heuristic labels are noisy for Franco, NE, and OTHER; all reported LID metrics rely on the gold sample.
- **Gold sample size**: Small (hundreds of tokens), causing wide confidence intervals and very low support for NE/OTHER classes.
- **Toxicity data**: Severe class imbalance and conflicting labels in train; filtering removes conflicting duplicates before training.
- **Evaluation discrepancy**: Model 1 evaluation file has N=369 vs N=417 for Models 2/3 due to token alignment/filtering; both reported transparently.