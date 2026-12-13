import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Lê os dados limpos e junta os dois conjuntos (61 notícias)
train = pd.read_csv("data/processed/train_limpo.csv")
unlabeled = pd.read_csv("data/processed/unlabeled_limpo.csv")
corpus = pd.concat([train, unlabeled], ignore_index=True)

# Título + texto
textos = corpus["titulo"] + ". " + corpus["texto_limpo"]

# Modelo multilíngue (funciona em português e roda sem GPU)
modelo = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
modelo.max_seq_length = 256  # o padrão (128) cortava o maior texto

embeddings = modelo.encode(textos.tolist())
print(embeddings.shape)

# Salva os vetores e as notícias na mesma ordem
np.save("data/processed/embeddings.npy", embeddings)
corpus.to_csv("data/processed/corpus.csv", index=False)