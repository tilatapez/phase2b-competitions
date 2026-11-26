# Customer Support Tone Classification: runs

Labels (host Overview): 1 appreciative/positive, 2 neutral/informational, 3 help-seeking/asking, 4 frustrated/complaining, 5 escalatory/demanding immediate resolution.
Data: 302 train / 103 validation (my dev set) / 101 test. Metric: macro-F1. Seed 42 everywhere.
Final model for each run = same settings refit on train + validation.

| Run | Approach | Dev macro-F1 | Dev acc | Command (from repo root) |
|---|---|---|---|---|
| run1 | TF-IDF (word 1-2 + char 2-5) on last message + full conversation, logistic regression C=4, balanced | 0.353 | 0.495 | `python run_text.py --data tone/data --text last_customer_message conversation --run run1 --model logreg` |
| run2 | Frozen twitter-roberta-base-sentiment-latest embeddings (mean-pooled) of last message + MLP (256 hidden, alpha 1e-3) | 0.379 | 0.408 | `python run_embed.py --data tone/data --text last_customer_message --run run2 --encoder cardiffnlp/twitter-roberta-base-sentiment-latest --hidden 256` |
| run3 | Same frozen twitter-roberta embeddings + logistic regression C=4, balanced | **0.460** | 0.476 | `python run_embed.py --data tone/data --text last_customer_message --run run3 --encoder cardiffnlp/twitter-roberta-base-sentiment-latest --model logreg --C 4` |

Reference: majority class ("frustrated") on dev = 0.120 macro-F1.

## Other things tried (not submitted)
- TF-IDF + MLP on last message: hidden 32/128/256 x alpha 1e-4/1e-3/1e-2 -> 0.311 to 0.360. Hidden 32 was worst.
- TF-IDF + logreg, last message only: C 1/4/16 -> 0.365 / 0.336 / 0.319. Adding the full conversation: about 0.352 for every C.
- TF-IDF + MLP with the conversation added: 0.299 (worse; the long conversation text adds noise).
- all-MiniLM-L6-v2 embeddings: MLP 0.323 to 0.325, logreg 0.329 to 0.380.
- all-mpnet-base-v2 embeddings: MLP 0.355 to 0.380 (the bigger the hidden layer, the better), logreg 0.345 to 0.392.
- twitter-roberta embeddings + MLP, other settings: 0.323 to 0.379. The MLP has no class weighting, so it under-predicts the rare labels (happy, angry). Balanced logreg does better on them.

## Takeaway
A pretrained encoder trained on tweets and sentiment fits this data (customer tweets) best: +0.10 macro-F1 over TF-IDF.
The dev set is small (103 items, only 11 to 12 for happy and angry), so differences under about 0.03 are noise.

All sweep results are logged in `tone/runs_log.jsonl`.
