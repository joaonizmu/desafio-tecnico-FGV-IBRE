import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_val_score)
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

# 1. Dados
train = pd.read_csv("data/processed/train_limpo.csv")
unlabeled = pd.read_csv("data/processed/unlabeled_limpo.csv")

for df in (train, unlabeled):
    df["texto_modelo"] = df["titulo"] + ". " + df["texto_limpo"]

y = train["categoria"]

stopwords = "a o as os um uma de do da dos das em no na nos nas e ou que com por para ao à às se mais foi são ser é como sobre entre pela pelo sua seu já não".split()

# 2. Modelos que serão testados
modelos = {
    "Baseline (chute)": DummyClassifier(),
    "Naive Bayes": MultinomialNB(),
    "Regressão Logística": LogisticRegression(max_iter=1000),
    "SVM linear": LinearSVC(),
    "KNN": KNeighborsClassifier(n_neighbors=5, metric="cosine"),
    "Random Forest": RandomForestClassifier(random_state=42),
}

# 3. Validação cruzada: 4 partes (2 notícias de cada tema por parte), repetida 5 vezes
cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=5, random_state=42)

resultados = []
for coluna in ["texto_limpo", "texto_modelo"]:
    for nome, modelo in modelos.items():
        # O TF-IDF dentro do pipeline é ajustado só no treino de cada fold
        pipeline = make_pipeline(TfidfVectorizer(stop_words=stopwords), modelo)
        f1 = cross_val_score(pipeline, train[coluna], y, cv=cv, scoring="f1_macro")
        resultados.append({"modelo": nome, "texto": coluna,
                           "f1_media": f1.mean(), "f1_desvio": f1.std()})

resultados = pd.DataFrame(resultados).sort_values("f1_media", ascending=False)
print(resultados.round(3).to_string(index=False))

# 4. Melhor combinação
melhor = resultados.iloc[0]
coluna = melhor["texto"]
pipeline = make_pipeline(TfidfVectorizer(stop_words=stopwords), modelos[melhor["modelo"]])
print("\nEscolhido:", melhor["modelo"], "com", coluna)

# 5. Onde ele erra (cada notícia é prevista por um modelo que não a viu)
cv_erros = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
previsto = cross_val_predict(pipeline, train[coluna], y, cv=cv_erros)

print("\n", classification_report(y, previsto))

erros = train.assign(previsto=previsto)
erros = erros[erros["categoria"] != erros["previsto"]]
print(erros[["id", "titulo", "categoria", "previsto"]].to_string(index=False))

ConfusionMatrixDisplay.from_predictions(y, previsto, xticks_rotation=45, cmap="Blues")
plt.tight_layout()
plt.savefig("matriz_confusao.png")

# 6. Treina com as 48 notícias e prevê as 13 sem categoria
pipeline.fit(train[coluna], y)
unlabeled["categoria_prevista"] = pipeline.predict(unlabeled[coluna])
unlabeled[["id", "categoria_prevista"]].to_csv("previsoes.csv", index=False)
print("\n", unlabeled[["id", "titulo", "categoria_prevista"]].to_string(index=False))