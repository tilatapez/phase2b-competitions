"""Phase 2b text-classification runner (reused across tasks).

Usage:
  python run_text.py --data DIR --text COL [COL ...] --run runN --model {logreg,mlp}
                     [--id id] [--label label] [--out DIR]

What it does:
  1. Trains on train.csv, scores on validation.csv (dev) -> prints macro-F1 + accuracy.
  2. Refits the same settings on train+validation, predicts test.csv,
     and writes submission_<run>.csv (id,label).
Seed is fixed (42) so the same command gives the same file.
"""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, accuracy_score, classification_report

SEED = 42
p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--text", nargs="+", required=True)
p.add_argument("--run", required=True)
p.add_argument("--model", choices=["logreg", "mlp"], required=True)
p.add_argument("--id", default="id")
p.add_argument("--label", default="label")
p.add_argument("--hidden", type=int, default=128)
p.add_argument("--alpha", type=float, default=1e-3)
p.add_argument("--C", type=float, default=4.0)
p.add_argument("--out", default=None)
a = p.parse_args()

tr = pd.read_csv(os.path.join(a.data, "train.csv"))
va = pd.read_csv(os.path.join(a.data, "validation.csv"))
te = pd.read_csv(os.path.join(a.data, "test.csv"))
for d in (tr, va, te):
    for c in a.text:
        d[c] = d[c].fillna("").astype(str)

def features():
    parts = []
    for c in a.text:
        parts.append((f"w_{c}", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True), c))
        parts.append((f"c_{c}", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True), c))
    return ColumnTransformer(parts)

def clf():
    if a.model == "logreg":
        return LogisticRegression(C=a.C, max_iter=3000, class_weight="balanced", random_state=SEED)
    return MLPClassifier(hidden_layer_sizes=(a.hidden,), alpha=a.alpha, max_iter=300,
                         early_stopping=False, random_state=SEED)

pipe = make_pipeline(features(), clf())
pipe.fit(tr[a.text], tr[a.label])
pred = pipe.predict(va[a.text])
f1 = f1_score(va[a.label], pred, average="macro")
acc = accuracy_score(va[a.label], pred)
print(f"{a.run} {a.model} dev macro-F1 {f1:.4f}  acc {acc:.4f}")
print(classification_report(va[a.label], pred, zero_division=0))

# majority baseline on dev for reference
maj = tr[a.label].mode()[0]
print(f"dev majority-class macro-F1 {f1_score(va[a.label], [maj]*len(va), average='macro'):.4f}")

full = pd.concat([tr, va], ignore_index=True)
pipe = make_pipeline(features(), clf())
pipe.fit(full[a.text], full[a.label])
out = a.out or a.data
sub = pd.DataFrame({a.id: te[a.id], a.label: pipe.predict(te[a.text])})
path = os.path.join(out, f"submission_{a.run}.csv")
sub.to_csv(path, index=False)
with open(os.path.join(out, "runs.jsonl"), "a") as fh:
    fh.write(json.dumps({"run": a.run, "model": a.model, "text": a.text, "hidden": a.hidden,
                         "alpha": a.alpha, "C": a.C, "dev_macro_f1": round(f1, 4),
                         "dev_acc": round(acc, 4)}) + "\n")
print("wrote", path, sub.shape)
