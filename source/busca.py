import sys

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

corpus = pd.read_csv("data/processed/corpus.csv")

# 1. Embeddings que serão comparados (os mesmos gerados em embeddings.py)
# Cada modelo tem: (nome usado nos arquivos, nome do modelo, prefixo)
MODELOS = [
    ("minilm", "paraphrase-multilingual-MiniLM-L12-v2", ""),
    ("mpnet", "paraphrase-multilingual-mpnet-base-v2", ""),
    ("e5-small", "intfloat/multilingual-e5-small", "query: "),
    ("e5-base", "intfloat/multilingual-e5-base", "query: "),
]
TAMANHOS = [128, 256, 512]

# 2. Consultas, cada uma com o tema (categoria) esperado, usado só para avaliar.
# As 3 primeiras são as do desafio e a 4ª é a minha. As demais servem para comparar
# os embeddings com mais exemplos (2 por tema).
AVALIACAO = [
    ("déficit fiscal e endividamento do governo", "Contas Públicas"),
    ("queda da atividade industrial", "Atividade Econômica"),
    ("valorização do dólar e impacto nas exportações", "Setor Externo e Câmbio"),
    ("custo de vida das famílias", "Inflação"),
    ("gastos do governo com juros da dívida", "Contas Públicas"),
    ("vendas do varejo e crescimento da economia", "Atividade Econômica"),
    ("reservas internacionais e balança comercial", "Setor Externo e Câmbio"),
    ("alta de preços de alimentos e combustíveis", "Inflação"),
    ("desemprego e geração de vagas", "Mercado de Trabalho"),
    ("informalidade e renda do trabalhador", "Mercado de Trabalho"),
    ("taxa Selic e decisões do Copom", "Política Monetária"),
    ("expectativas dos economistas sobre os juros", "Política Monetária"),
]
CONSULTAS = [consulta for consulta, _ in AVALIACAO[:4]]

# Também dá para digitar uma consulta no terminal: python source/busca.py "juros altos"
digitada = len(sys.argv) > 1
if digitada:
    CONSULTAS = [" ".join(sys.argv[1:])]


def buscar(consulta, modelo, prefixo, embeddings):
    # Transforma a consulta em vetor e compara com todas as notícias
    vetor = modelo.encode([prefixo + consulta])
    score = cosine_similarity(vetor, embeddings)[0]

    # Retorna as 3 mais parecidas
    return corpus.assign(score=score).sort_values("score", ascending=False).head(3)[["id", "titulo", "score"]]


def acertos(consulta, esperado, modelo, prefixo, embeddings):
    # Só as notícias com categoria entram aqui, pois só nelas sabemos o tema certo
    rotuladas = corpus["categoria"].notna().to_numpy()
    vetor = modelo.encode([prefixo + consulta])
    score = cosine_similarity(vetor, embeddings[rotuladas])[0]
    top3 = corpus.loc[rotuladas, "categoria"].iloc[np.argsort(score)[::-1][:3]]
    # Retorna se a 1ª está certa e a parte das 3 primeiras que está certa
    return top3.iloc[0] == esperado, (top3 == esperado).mean()


# 3. Testa cada combinação de modelo e tamanho
resultados = []  # as 3 notícias encontradas em cada consulta
avaliacao = []   # a precisão de cada combinação
for nome, modelo_id, prefixo in MODELOS:
    modelo = SentenceTransformer(modelo_id)
    for tamanho in TAMANHOS:
        embeddings = np.load(f"data/processed/embeddings_{nome}_{tamanho}.npy")

        for consulta in CONSULTAS:
            top3 = buscar(consulta, modelo, prefixo, embeddings)
            resultados.append(top3.assign(consulta=consulta, modelo=nome,
                                          max_seq_length=tamanho, posicao=[1, 2, 3]))

        if not digitada:
            medidas = [acertos(c, e, modelo, prefixo, embeddings) for c, e in AVALIACAO]
            avaliacao.append({"modelo": nome, "max_seq_length": tamanho,
                              "precisao@1": round(np.mean([m[0] for m in medidas]), 2),
                              "precisao@3": round(np.mean([m[1] for m in medidas]), 2)})

# 4. Mostra os resultados
resultados = pd.concat(resultados, ignore_index=True)
for consulta in CONSULTAS:
    print("\nConsulta:", consulta)
    parte = resultados[resultados["consulta"] == consulta]
    for (nome, tamanho), grupo in parte.groupby(["modelo", "max_seq_length"], sort=False):
        if digitada:  # consulta nova: mostra os títulos
            print(f"\n{nome} ({tamanho})")
            print(grupo[["id", "titulo", "score"]].to_string(index=False))
        else:  # consultas fixas: uma linha por combinação, para comparar
            print(f"{nome:9} {tamanho:>3}  ids {grupo['id'].tolist()}  "
                  f"scores {grupo['score'].round(2).tolist()}")

# 5. Salva os resultados e mostra a avaliação (só nas consultas fixas)
if not digitada:
    resultados.to_csv("data/processed/resultados_busca.csv", index=False)
    tabela = pd.DataFrame(avaliacao)
    tabela.to_csv("data/processed/avaliacao_busca.csv", index=False)

    # Tabela pronta para colar no README
    print("\n| " + " | ".join(tabela.columns) + " |")
    print("|" + "---|" * len(tabela.columns))
    for _, linha in tabela.iterrows():
        print("| " + " | ".join(str(v) for v in linha) + " |")