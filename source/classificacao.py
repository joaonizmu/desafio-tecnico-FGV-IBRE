from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # salva o gráfico sem abrir janela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict, cross_val_score)
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42

# Pastas (funciona mesmo se o script for rodado de outro diretório)
ROOT = Path(__file__).resolve().parent.parent
PASTA = ROOT / "data" / "processed"


def imprimir_tabela(tabela):
    # Tabela em markdown, pronta para colar no README
    print("\n| " + " | ".join(tabela.columns) + " |")
    print("|" + "---|" * len(tabela.columns))
    for _, linha in tabela.iterrows():
        print("| " + " | ".join(str(v) for v in linha) + " |")


# 1. Dados (saída da engenharia de atributos)
treino = pd.read_csv(PASTA / "train_features.csv")     # 48 notícias com categoria
novos = pd.read_csv(PASTA / "unlabeled_features.csv")  # 13 notícias sem categoria
X, y = treino["texto_modelo"], treino["categoria"]

# Validação cruzada: separa os dados em 4 partes, treina em 3 e testa na outra.
# Com poucos dados, o resultado muda conforme o sorteio das partes; por isso o processo
# é repetido 10 vezes e usamos a média. "Estratificada" mantém a mesma proporção de temas.
cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=10, random_state=SEED)

# 2. O que vamos testar com TF-IDF
# O scikit-learn não traz stopwords (palavras muito comuns) em português
STOPWORDS = """a o as os um uma de da do das dos e em no na nos nas que para por com
ao aos à às se sua seu suas seus mais como foi são ser está entre sobre pelo pela
até já também segundo após""".split()

# Duas formas de montar o TF-IDF (sublinear_tf diminui o peso de palavras muito repetidas)
REPRESENTACOES = [
    TfidfVectorizer(stop_words=STOPWORDS, ngram_range=(1, 2), sublinear_tf=True),  # palavras
    TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),    # letras
]
# Quatro classificadores (alpha controla a regularização: quanto maior, mais simples o modelo)
CLASSIFICADORES = [
    LogisticRegression(alpha=1.0, max_iter=1000),
    LogisticRegression(alpha=0.1, max_iter=1000),
    LinearSVC(),
    ComplementNB(),
]

# O TF-IDF fica dentro do pipeline para ser ajustado só com os dados de treino de cada parte
pipeline = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression())])
busca = GridSearchCV(
    pipeline,
    {"tfidf": REPRESENTACOES, "clf": CLASSIFICADORES},  # testa todas as combinações
    scoring="f1_macro",
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
)

# 3. Avaliação
# Validação cruzada aninhada: a escolha da melhor combinação é feita só com os dados de
# treino de cada parte, e a parte de teste nunca participa dessa escolha.
f1 = cross_val_score(busca, X, y, cv=cv, scoring="f1_macro")
# Baseline: um palpite aleatório, só para saber o que é "pior que nada"
# (sem random_state fixo no Dummy: com semente fixa ele repetiria o mesmo palpite em todas as
# partes e o desvio sairia 0; a semente global deixa o resultado variar e continuar reproduzível)
np.random.seed(SEED)
baseline = cross_val_score(DummyClassifier(strategy="stratified"),
                           X, y, cv=cv, scoring="f1_macro")
imprimir_tabela(pd.DataFrame({
    "modelo": ["TF-IDF (validação aninhada)", "Baseline aleatório"],
    "f1_macro": [f"{f1.mean():.2f} ± {f1.std():.2f}", f"{baseline.mean():.2f} ± {baseline.std():.2f}"],
}))

# 4. Onde o modelo erra: cada notícia é prevista por um modelo que não a viu
previsto = cross_val_predict(
    busca, X, y, cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED))
print("\n", classification_report(y, previsto))

ConfusionMatrixDisplay.from_predictions(y, previsto, cmap="Blues",
                                        xticks_rotation=45, colorbar=False)
plt.gcf().set_size_inches(8, 7)
plt.tight_layout()
plt.savefig(ROOT / "matriz_confusao.png", dpi=150)

erros = treino.assign(previsto=previsto)[previsto != y]
print(erros[["id", "titulo", "categoria", "previsto"]].to_string(index=False))

# 5. Modelo final, treinado com todas as notícias que têm categoria
busca.fit(X, y)
print("\nModelo escolhido:", busca.best_params_)

novos["categoria_prevista"] = busca.predict(novos["texto_modelo"])
novos[["id", "categoria_prevista"]].to_csv(ROOT / "previsoes.csv", index=False)
print(novos[["id", "categoria_prevista", "titulo"]].to_string(index=False))

# Textos quase vazios não têm informação suficiente para uma previsão confiável
curtos = novos.loc[novos["n_palavras"] < 10, "id"].tolist()
print("\nRevisar manualmente (texto muito curto):", curtos)

# 6. Bônus: embeddings (Etapa 2) como outra forma de representar o texto
# A classificação oficial continua sendo o TF-IDF acima; aqui só comparamos os embeddings.
# O corpus.csv é o último arquivo gerado por embeddings.py: se ele existe, os vetores existem.
if (PASTA / "corpus.csv").exists():
    MODELOS = ["minilm", "mpnet", "e5-small", "e5-base"]  # nomes usados em embeddings.py
    TAMANHOS = [128, 256, 512]
    CLASSIFICADORES_EMB = [
        ("reg. logística", LogisticRegression(max_iter=1000)),
        ("SVM linear", LinearSVC()),
    ]

    # Os vetores estão na ordem do corpus.csv; pegamos só as notícias com categoria
    ids_corpus = pd.Index(pd.read_csv(PASTA / "corpus.csv")["id"])
    posicao = ids_corpus.get_indexer(treino["id"])

    linhas = []
    for nome in MODELOS:
        for tamanho in TAMANHOS:
            embeddings = np.load(PASTA / f"embeddings_{nome}_{tamanho}.npy")[posicao]
            for nome_clf, clf in CLASSIFICADORES_EMB:
                # Mesma validação cruzada do TF-IDF, para os números serem comparáveis
                f1_emb = cross_val_score(clf, embeddings, y, cv=cv, scoring="f1_macro")
                linhas.append({"modelo": nome, "max_seq_length": tamanho,
                               "classificador": nome_clf,
                               "f1_macro": round(f1_emb.mean(), 3),
                               "desvio": round(f1_emb.std(), 3)})

    # 7. Resumo dos embeddings, do melhor para o pior, em CSV e em tabela para o README
    tabela = pd.DataFrame(linhas).sort_values("f1_macro", ascending=False, kind="stable")
    tabela.to_csv(PASTA / "resultados_classificacao_embeddings.csv", index=False)
    print(f"\nReferência: TF-IDF com F1 macro de {f1.mean():.3f}")
    imprimir_tabela(tabela)

    # 8. Embedding escolhido: a combinação com o maior F1 macro da tabela acima
    # (em caso de empate, vale a ordem das listas MODELOS e TAMANHOS).
    # Atenção: o maior entre 24 resultados tende a ser um pouco otimista, e a diferença para
    # os vizinhos costuma ser menor que o desvio; por isso o README comenta o resultado.
    escolhido = tabela.iloc[[0]]
    escolhido.to_csv(PASTA / "embedding_escolhido.csv", index=False)
    print("\nEmbedding escolhido:")
    print(escolhido.to_string(index=False))
else:
    print("\nBônus ignorado: rode source/embeddings.py antes para comparar os embeddings.")