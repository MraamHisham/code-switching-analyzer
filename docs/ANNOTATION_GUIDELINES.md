# Annotation Guidelines — Token-Level Language Identification

Labels: `AR`, `EN`, `NE`, `OTHER`.

## Rules
- **AR**: Arabic script tokens (`كانت`, `عايز`) and Franco/Arabizi tokens (`3ayez`, `7aga`, `mesh`, `keda`).
- **EN**: Genuine English words in Latin script (`movie`, `weekend`).
- **NE**: Proper nouns — persons, places, organizations, brands (`Ahmed`, `Alex`, `Netflix`).
- **OTHER**: Punctuation, emoji, digits (`2026`, `٣`), symbols, mentions/hashtags markers.

## Edge Cases
| Token | Label | Reason |
|---|---|---|
| `el` | AR | Franco definite article |
| `3ayez` | AR | Franco (chat digit 3 = ع) |
| `movie` | EN | English word |
| `Cairo` | NE | Location |
| `2nd` | OTHER | Ordinal, not Franco |
| `@user` | OTHER | Mention |

## Procedure
1. Read full sentence context first.
2. Tag left-to-right using `data/gold/gold_final.csv` schema (`sent_id,pos,token,gold_tag`).
3. Resolve ambiguities with lexicons in `data/vocab/` / `models/lexicons.json`.
4. Second annotator labels 15–20% for IAA (Cohen's kappa hook in `02_preprocessing_and_annotation.py`).