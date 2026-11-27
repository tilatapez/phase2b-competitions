# Does the Reply Match the Question: runs

Data: 12 train, 4 validation (my dev set), 8 test. Labels: 1 = fully answered, 0 = partially answered. Metric: macro F1.
Each submission is refit on train + validation (16 items).

Run from inside `reply/` with the data in `reply/data/`:
```
python reply.py
```
This prints the dev scores and writes `submission_run1.csv` and `submission_run2.csv`.

| Run | Approach | Dev macro F1 | Public | Private |
|---|---|---|---|---|
| run1 | TF-IDF (word 1-2 grams) + logistic regression, balanced class weights | 0.429 | 0.333 | 0.429 |
| run2 | Frozen all-MiniLM-L6-v2 embeddings + MLP classifier (32 hidden, alpha 0.1) | 0.333 | 0.733 | 0.429 |

Dev baseline (always predict "fully answered"): 0.429.
