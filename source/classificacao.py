import matplotlib.pyplot as plt
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC


# 1. Carregamento dos dados
train = pd.read_csv("data/processed/train_limpo.csv")
unlabeled = pd.read_csv("data/processed/unlabeled_limpo.csv")

# Combinação do título com o conteúdo da notícia
for df in (train, unlabeled):
    df["texto_modelo"] = df["titulo"] + ". " + df["texto_limpo"]

X = train["texto_limpo"]
y = train["categoria"]

stopwords = (
    "a o as os um uma de do da dos das em no na nos nas "
    "e ou que com por para ao à às se mais foi são ser é "
    "como sobre entre pela pelo sua seu já não"
).split()


# 2. Modelos candidatos
modelos = {
    "Baseline": DummyClassifier(),
    "Naive Bayes": MultinomialNB(),
    "Regressão Logística": LogisticRegression(max_iter=1000),
    "Regressão Logística (bigramas)": LogisticRegression(max_iter=1000),
    "SVM linear": LinearSVC(),
    "KNN": KNeighborsClassifier(n_neighbors=5, metric="cosine"),
    "Random Forest": RandomForestClassifier(random_state=42)
}


# 3. Função para construir os pipelines
def criar_pipeline(nome, modelo):

    if nome == "Regressão Logística (bigramas)":
        tfidf = TfidfVectorizer(
            stop_words=stopwords,
            ngram_range=(1, 2),
            max_df=0.5
        )
    else:
        tfidf = TfidfVectorizer(
            stop_words=stopwords
        )

    return make_pipeline(tfidf, modelo)


# 4. Comparação dos modelos por validação cruzada
cv = RepeatedStratifiedKFold(
    n_splits=4,
    n_repeats=5,
    random_state=42
)

resultados = []

for coluna in ["texto_limpo", "texto_modelo"]:

    for nome, modelo in modelos.items():

        pipeline = criar_pipeline(nome, modelo)

        f1 = cross_val_score(
            pipeline,
            train[coluna],
            y,
            cv=cv,
            scoring="f1_macro"
        )

        resultados.append({
            "modelo": nome,
            "texto": coluna,
            "f1_media": f1.mean(),
            "f1_desvio": f1.std()
        })


resultados = pd.DataFrame(resultados)

resultados = resultados.sort_values(
    ["f1_media", "f1_desvio"],
    ascending=[False, True]
)

print("\nResultados da validação cruzada:")
print(resultados.round(3).to_string(index=False))


# 5. Seleção da melhor combinação
melhor = resultados.iloc[0]

nome_modelo = melhor["modelo"]
coluna = melhor["texto"]

pipeline = criar_pipeline(
    nome_modelo,
    modelos[nome_modelo]
)

print("\nModelo escolhido:", nome_modelo)
print("Texto utilizado:", coluna)
print("F1-macro médio:", round(melhor["f1_media"], 3))
print("Desvio-padrão:", round(melhor["f1_desvio"], 3))


# 6. Análise dos erros
cv_erros = StratifiedKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

previsto = cross_val_predict(
    pipeline,
    train[coluna],
    y,
    cv=cv_erros
)

print("\nRelatório de classificação:")
print(classification_report(y, previsto, zero_division=0))


# Notícias classificadas incorretamente
erros = train.assign(previsto=previsto)

erros = erros[erros["categoria"] != erros["previsto"]]

print("\nNotícias classificadas incorretamente:")
print(
    erros[["id", "titulo", "categoria", "previsto"]]
    .to_string(index=False)
)


# Matriz de confusão
ConfusionMatrixDisplay.from_predictions(
    y,
    previsto,
    xticks_rotation=45,
    cmap="Blues"
)

plt.tight_layout()
plt.savefig("matriz_confusao.png", dpi=300)
plt.show()


# 7. Treinamento final e previsão das notícias sem categoria
pipeline.fit(train[coluna], y)

unlabeled["categoria_prevista"] = pipeline.predict(
    unlabeled[coluna]
)

previsoes = unlabeled[["id", "categoria_prevista"]]

previsoes.to_csv(
    "previsoes.csv",
    index=False
)

print("\nPrevisões das notícias sem categoria:")
print(
    unlabeled[["id", "titulo", "categoria_prevista"]]
    .to_string(index=False)
)