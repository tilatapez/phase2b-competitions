import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sentence_transformers import SentenceTransformer
from sklearn.neural_network import MLPRegressor


train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

print(train.head())
print(train["interest"].value_counts())

tr, dev = train_test_split(train, test_size=0.2, random_state=42, stratify=train["domain"])

avg = tr["interest"].mean() 
guess = [avg] * len(dev)

print("average score:", round(avg, 2))
print("baseline RMSE:", round(mean_squared_error(dev["interest"], guess) ** 0.5, 3))
print("baseline MAE:", round(mean_absolute_error(dev["interest"], guess), 3))

vec = TfidfVectorizer(ngram_range=(1, 2))
X_tr = vec.fit_transform(tr["title"])
X_dev = vec.transform(dev["title"])

model = Ridge(alpha=1.0)
model.fit(X_tr, tr["interest"])
pred = model.predict(X_dev).clip(1, 6)

print("ridge RMSE:", round(mean_squared_error(dev["interest"], pred) ** 0.5, 3))
print("ridge MAE:", round(mean_absolute_error(dev["interest"], pred), 3))

encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
E_tr = encoder.encode(tr["title"].tolist())
E_dev = encoder.encode(dev["title"].tolist())

nn = MLPRegressor(hidden_layer_sizes=(32,), alpha=10, max_iter=2000, random_state=42)
nn.fit(E_tr, tr["interest"])
pred = nn.predict(E_dev).clip(1, 6)

print("NN RMSE:", round(mean_squared_error(dev["interest"], pred) ** 0.5, 3))
print("NN MAE:", round(mean_absolute_error(dev["interest"], pred), 3))


def save(run, pred):
    out = pd.DataFrame({"title_id": test["title_id"], "interest": pred.clip(1, 6)})
    out.to_csv(f"submission_{run}.csv", index=False)
    print("saved", run)

# run1: word counts + Ridge
vec = TfidfVectorizer(ngram_range=(1, 2))
model = Ridge(alpha=1.0).fit(vec.fit_transform(train["title"]), train["interest"])
save("run1", model.predict(vec.transform(test["title"])))

# run2: meaning + neural network
E_all = encoder.encode(train["title"].tolist())
E_test = encoder.encode(test["title"].tolist())
nn = MLPRegressor(hidden_layer_sizes=(32,), alpha=10, max_iter=2000, random_state=42)
nn.fit(E_all, train["interest"])
save("run2", nn.predict(E_test))

# run3: word counts + Ridge, title + source
text_train = train["title"] + " " + train["domain"]
text_test = test["title"] + " " + test["domain"]

vec = TfidfVectorizer(ngram_range=(1, 2))
model = Ridge(alpha=1.0).fit(vec.fit_transform(text_train), train["interest"])
save("run3", model.predict(vec.transform(text_test)))

# run4: same as run3 but alpha 3 (picked by cross validation)
model = Ridge(alpha=3.0).fit(vec.fit_transform(text_train), train["interest"])
save("run4", model.predict(vec.transform(text_test)))