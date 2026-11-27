# What Makes Title Intresting: runs

Data: 120 train titles (one rater each), 30 test titles (mean of six raters). Metric: MAE, lower is better.
Dev set: 20% of train (24 titles), split with `random_state=42`, stratified by domain.
Each submission is refit on all 120 train titles.

Run everything from inside `title/` with the data in `title/data/`:
```
python title.py
```
This prints the dev scores and writes `submission_run1.csv` to `submission_run4.csv`.

| Run | Approach | Dev MAE | Public | Private |
|---|---|---|---|---|
| run1 | TF-IDF (word 1-2 grams) on title + Ridge (alpha 1) | 1.578 | 0.771 | 0.661 |
| run2 | Frozen all-MiniLM-L6-v2 embeddings + MLP regressor (32 hidden, alpha 10) | 1.488 | 0.812 | 0.725 |
| run3 | TF-IDF on title + domain word + Ridge (alpha 1) | 1.521 | 0.806 | 0.612 |
| run4 | Same as run3 with Ridge alpha 3 | 1.524 | 0.791 | 0.601 |

Dev baseline (always predict the train mean): MAE 1.528.

run4's alpha was picked with 5-fold cross validation on the train set (title + domain): alpha 1 gave 1.486, alpha 3 gave 1.479, alpha 10 gave 1.479.

Host baselines on all 30 test titles: train mean 0.784, TF-IDF + Ridge (title) 0.716, TF-IDF + Ridge (title + source) 0.693, ChatGPT zero-shot 0.944.
