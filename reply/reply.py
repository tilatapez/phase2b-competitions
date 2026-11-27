import pandas as pd
from sklearn.metrics import f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sentence_transformers import SentenceTransformer
from sklearn.neural_network import MLPClassifier


train = pd.read_csv("data/train.csv")
val = pd.read_csv("data/validation.csv")
test = pd.read_csv("data/test.csv")

# baseline: always guess the most common
common = train["label"].mode()[0]
print("baseline F1:", round(f1_score(val["label"], [common] * len(val), average="macro"), 3))

# model 1: word counts + logistic regression
vec = TfidfVectorizer(ngram_range=(1, 2))
X_tr = vec.fit_transform(train["text"])
X_val = vec.transform(val["text"])

lr = LogisticRegression(class_weight="balanced", random_state=42)
lr.fit(X_tr, train["label"])
print("logreg F1:", round(f1_score(val["label"], lr.predict(X_val), average="macro"), 3))

# model 2: meaning embeddings + small neural network
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
E_tr = encoder.encode(train["text"].tolist())
E_val = encoder.encode(val["text"].tolist())

nn = MLPClassifier(hidden_layer_sizes=(32, ), alpha=0.1, max_iter=2000, random_state=42)
nn.fit(E_tr, train["label"])
print("NN F1:", round(f1_score(val["label"], nn.predict(E_val), average="macro"), 3))

# final: retrain on train + validation (16 items) and save

full = pd.concat([train, val], ignore_index=True)

def save(run,pred):
    pd.DataFrame({"id": test["id"], "label": pred}).to_csv(f"submission_{run}.csv", index=False)
    print("saved", run)

vec = TfidfVectorizer(ngram_range=(1, 2))
lr = LogisticRegression(class_weight="balanced", random_state=42)
lr.fit(vec.fit_transform(full["text"]), full["label"])
save("run1", lr.predict(vec.transform(test["text"])))

nn = MLPClassifier(hidden_layer_sizes=(32, ), alpha=0.1, max_iter=2000, random_state=42)
nn.fit(encoder.encode(full["text"].tolist()), full["label"])
save("run2", nn.predict(encoder.encode(test["text"].tolist())))
