"""Phase 2b: frozen pretrained sentence encoder + small trained classifier (Lab 3 style).

Embeddings are computed once and cached to .npy (Prof. Wilson's tip for frozen encoders).
Usage:
  python run_embed.py --data DIR --text COL --run runN --model {mlp,logreg}
                      [--encoder all-MiniLM-L6-v2] [--hidden 128] [--alpha 1e-3] [--C 1.0]
Trains on train.csv, reports dev macro-F1 on validation.csv, then refits on train+validation
and writes submission_<run>.csv. Seed fixed at 42.
"""
import argparse, json, os, random
import numpy as np, pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, classification_report

SEED = 42
random.seed(SEED); np.random.seed(SEED)
p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--text", required=True)
p.add_argument("--run", required=True)
p.add_argument("--model", choices=["mlp", "logreg"], default="mlp")
p.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
p.add_argument("--id", default="id")
p.add_argument("--label", default="label")
p.add_argument("--hidden", type=int, default=128)
p.add_argument("--alpha", type=float, default=1e-3)
p.add_argument("--C", type=float, default=1.0)
a = p.parse_args()

def embed(split):
    tag = a.encoder.split("/")[-1]
    cache = os.path.join(a.data, f"emb_{tag}_{a.text}_{split}.npy")
    if os.path.exists(cache):
        return np.load(cache)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(a.encoder, device="cpu")
    m.max_seq_length = min(m.max_seq_length or 256, 256)
    texts = pd.read_csv(os.path.join(a.data, f"{split}.csv"))[a.text].fillna("").astype(str).tolist()
    X = m.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    np.save(cache, X)
    return X

tr = pd.read_csv(os.path.join(a.data, "train.csv"))
va = pd.read_csv(os.path.join(a.data, "validation.csv"))
te = pd.read_csv(os.path.join(a.data, "test.csv"))
Xtr, Xva, Xte = embed("train"), embed("validation"), embed("test")

def clf():
    if a.model == "logreg":
        return LogisticRegression(C=a.C, max_iter=3000, class_weight="balanced", random_state=SEED)
    return MLPClassifier(hidden_layer_sizes=(a.hidden,), alpha=a.alpha, max_iter=500, random_state=SEED)

m = clf().fit(Xtr, tr[a.label])
pred = m.predict(Xva)
f1 = f1_score(va[a.label], pred, average="macro"); acc = accuracy_score(va[a.label], pred)
print(f"{a.run} embed+{a.model} dev macro-F1 {f1:.4f}  acc {acc:.4f}")
print(classification_report(va[a.label], pred, zero_division=0))

m = clf().fit(np.vstack([Xtr, Xva]), pd.concat([tr[a.label], va[a.label]]))
path = os.path.join(a.data, f"submission_{a.run}.csv")
pd.DataFrame({a.id: te[a.id], a.label: m.predict(Xte)}).to_csv(path, index=False)
with open(os.path.join(a.data, "runs.jsonl"), "a") as fh:
    fh.write(json.dumps({"run": a.run, "model": "embed+" + a.model, "encoder": a.encoder, "text": a.text,
                         "hidden": a.hidden, "alpha": a.alpha, "C": a.C,
                         "dev_macro_f1": round(f1, 4), "dev_acc": round(acc, 4)}) + "\n")
print("wrote", path)
