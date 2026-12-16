import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

PASTA = Path(__file__).resolve().parent.parent / "data" / "processed"

# Modelo escolhido na Etapa 2 (mude aqui se escolher outro)
NOME = "mpnet"
MODELO_ID = "paraphrase-multilingual-mpnet-base-v2"
PREFIXO = ""            # os modelos E5 usam "query: "; os outros não usam prefixo
TAMANHO = 128

# Consultas: as 3 do desafio e uma de minha escolha
consultas = [
    "déficit fiscal e endividamento do governo",
    "queda da atividade industrial",
    "valorização do dólar e impacto nas exportações",
    "custo de vida das famílias",
]

# Para buscar outra consulta: python source/busca.py "juros altos"
if len(sys.argv) > 1:
    consultas = [" ".join(sys.argv[1:])]

# 1. Notícias e embeddings gerados na Etapa 2
corpus = pd.read_csv(PASTA / "corpus.csv")
embeddings = np.load(PASTA / f"embeddings_{NOME}_{TAMANHO}.npy")

# 2. Modelo
modelo = SentenceTransformer(MODELO_ID)
modelo.max_seq_length = TAMANHO

# 3. Para cada consulta, calcula a similaridade com todas as notícias e mostra as 3 melhores
resultados = []
for consulta in consultas:
    vetor = modelo.encode([PREFIXO + consulta], normalize_embeddings=True)
    corpus["score"] = cosine_similarity(vetor, embeddings)[0]
    top3 = corpus.sort_values("score", ascending=False).head(3)

    print("\nConsulta:", consulta)
    for posicao, (_, noticia) in enumerate(top3.iterrows(), start=1):
        print(f"{posicao}. score {noticia['score']:.3f} | id {noticia['id']} | {noticia['titulo']}")

    top3 = top3[["id", "titulo", "categoria", "score"]].copy()
    top3["consulta"] = consulta
    resultados.append(top3)

# 4. Salva os resultados das consultas fixas
if len(sys.argv) == 1:
    pd.concat(resultados).to_csv(PASTA / "resultados_busca.csv", index=False)