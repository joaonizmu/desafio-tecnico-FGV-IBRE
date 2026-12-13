from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # salva o gráfico sem abrir janela
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict,
                                     cross_val_score)
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DADOS = ROOT / "data" / "processed"

# O scikit-learn não traz stopwords em português
STOPWORDS = """a o as os um uma de da do das dos e em no na nos nas que para por com
ao aos à às se sua seu suas seus mais como foi são ser está entre sobre pelo pela
até já também segundo após""".split()


# 1. Dados
treino = pd.read_csv(DADOS / "train_features.csv")
novos = pd.read_csv(DADOS / "unlabeled_features.csv")
X, y = treino["texto_modelo"], treino["categoria"]


# 2. Modelo: o TF-IDF fica no pipeline para ser ajustado só no treino de cada fold
pipeline = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression())])

representacoes = [
    TfidfVectorizer(stop_words=STOPWORDS, ngram_range=(1, 2), sublinear_tf=True),  # palavras
    TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),    # caracteres
]
classificadores = [
    LogisticRegression(alpha=1.0, max_iter=1000),
    LogisticRegression(alpha=0.1, max_iter=1000),
    LinearSVC(),
    ComplementNB(),
]
busca = GridSearchCV(
    pipeline,
    {"tfidf": representacoes, "clf": classificadores},
    scoring="f1_macro",
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
)


# 3. Avaliação com validação cruzada aninhada: a busca escolhe o modelo
#    usando só o treino, e o fold de teste nunca participa da escolha
cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=10, random_state=SEED)
f1 = cross_val_score(busca, X, y, cv=cv, scoring="f1_macro")
baseline = cross_val_score(DummyClassifier(strategy="stratified", random_state=SEED),
                           X, y, cv=cv, scoring="f1_macro")
print(f"F1 macro do modelo  : {f1.mean():.3f} ± {f1.std():.3f}")
print(f"F1 macro do baseline: {baseline.mean():.3f} ± {baseline.std():.3f}\n")


# 4. Análise de erros: cada notícia é prevista por um modelo que não a viu
previsto = cross_val_predict(
    busca, X, y, cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED))
print(classification_report(y, previsto))

ConfusionMatrixDisplay.from_predictions(y, previsto, cmap="Blues",
                                        xticks_rotation=45, colorbar=False)
plt.gcf().set_size_inches(8, 7)
plt.tight_layout()
plt.savefig(ROOT / "matriz_confusao.png", dpi=150)

erros = treino.assign(previsto=previsto)[previsto != y]
print(erros[["id", "titulo", "categoria", "previsto"]].to_string(index=False))


# 5. Modelo final, treinado com todas as notícias rotuladas
busca.fit(X, y)
print("\nModelo escolhido:", busca.best_params_)

novos["categoria_prevista"] = busca.predict(novos["texto_modelo"])
novos[["id", "categoria_prevista"]].to_csv(ROOT / "previsoes.csv", index=False)
print(novos[["id", "categoria_prevista", "titulo"]].to_string(index=False))

# Textos quase vazios não têm informação suficiente para uma previsão confiável
curtos = novos.loc[novos["n_palavras"] < 10, "id"].tolist()
print("\nRevisar manualmente (texto muito curto):", curtos)