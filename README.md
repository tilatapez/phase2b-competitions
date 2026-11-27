# ARI-510 Phase 2b: Competition Participation (Aseel Salameh)

Code for my entries in classmates' Kaggle competitions. One folder per competition.

| Folder | Competition | Run IDs |
|---|---|---|
| `tone/` | Customer Support Tone Classification | run1, run2, run3 |
| `title/` | What Makes Title Intresting | run1, run2, run3, run4 |
| `reply/` | Does the Reply Match the Question | run1, run2 |

## Scripts
- `run_text.py`: TF-IDF (word 1-2 grams + char 2-5 grams) + logistic regression or MLP.
- `run_embed.py`: frozen pretrained sentence encoder (embeddings cached to .npy) + logistic regression or MLP.

Both scripts train on `train.csv`, print dev macro-F1 on `validation.csv`, then refit on train + validation and write `submission_<run>.csv`. Seed is 42.

The exact command for each run ID is in each folder's `RUNS.md`.

## Setup
```
pip install -r requirements.txt
```
Download the competition data from Kaggle into `<folder>/data/`. The data is not included here because of its license (CC BY-NC-SA 4.0).
