import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import sys

corpus = pd.read_csv("data/processed/corpus.csv")
embeddings = np.load("data/processed/embeddings.npy")
modelo = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


def buscar(consulta):
    # Transforma a consulta em vetor e compara com todas as notícias
    vetor = modelo.encode([consulta])
    corpus["score"] = cosine_similarity(vetor, embeddings)[0]

    # Retorna as 3 mais parecidas
    return corpus.sort_values("score", ascending=False).head(3)[["id", "titulo", "score"]]


consultas = [
    "déficit fiscal e endividamento do governo",
    "queda da atividade industrial",
    "valorização do dólar e impacto nas exportações",
    "custo de vida das famílias",
]

if len(sys.argv) > 1:
    consultas = [" ".join(sys.argv[1:])]

for consulta in consultas:
    print("\nConsulta:", consulta)
    print(buscar(consulta).to_string(index=False))