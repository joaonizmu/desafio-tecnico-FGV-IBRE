import time
from pathlib import Path
 
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
 
# Pastas (funciona mesmo se o script for rodado de outro diretório)
ROOT = Path(__file__).resolve().parent.parent
PASTA = ROOT / "data" / "processed"
 
# (nome usado nos arquivos, nome do modelo no Hugging Face, prefixo do texto)
MODELOS = [
    ("minilm", "paraphrase-multilingual-MiniLM-L12-v2", ""),
    ("mpnet", "paraphrase-multilingual-mpnet-base-v2", ""),
    ("e5-small", "intfloat/multilingual-e5-small", "query: "),
    ("e5-base", "intfloat/multilingual-e5-base", "query: "),
]
TAMANHOS = [128, 256, 512]  # max_seq_length: o que passar disso é cortado
 
# Para testar rápido ou rodar só o modelo final, liste os nomes aqui.
# Exemplo: APENAS = ["e5-small"]. Com None, roda todos.
APENAS = None
 
 
# 1. Dados da Etapa 1 e 'texto_modelo' (título + texto) da feature_eng.ipynb
train = pd.read_csv(PASTA / "train_features.csv")
unlabeled = pd.read_csv(PASTA / "unlabeled_features.csv")
corpus = pd.concat([train, unlabeled], ignore_index=True)
textos = corpus["texto_modelo"]
 
# Conferências: 48 + 13 = 61 notícias e nenhum texto vazio
assert len(corpus) == 61, f"Esperava 61 notícias, encontrei {len(corpus)}"
assert textos.str.strip().str.len().min() > 0, "Há texto vazio no corpus"
 
# Salva as notícias na mesma ordem dos vetores (linha i do corpus = vetor i)
corpus.to_csv(PASTA / "corpus.csv", index=False)
 
 
# 2. Gera os embeddings de cada combinação modelo x tamanho
linhas = []
for nome, modelo_id, prefixo in MODELOS:
    if APENAS is not None and nome not in APENAS:
        continue
 
    modelo = SentenceTransformer(modelo_id)  # baixa o modelo na 1ª vez
    textos_modelo = (prefixo + textos).tolist()
 
    # Número de tokens de cada texto (não depende do max_seq_length)
    n_tokens = [len(t) for t in modelo.tokenizer(textos_modelo)["input_ids"]]
 
    for tamanho in TAMANHOS:
        modelo.max_seq_length = tamanho
 
        inicio = time.perf_counter()
        # normalize_embeddings=True: vetores com norma 1 (cosseno = produto escalar)
        embeddings = modelo.encode(textos_modelo, normalize_embeddings=True)
        tempo = time.perf_counter() - inicio
 
        assert embeddings.shape[0] == len(corpus)
        print(nome, tamanho, embeddings.shape)
 
        np.save(PASTA / f"embeddings_{nome}_{tamanho}.npy", embeddings)
 
        linhas.append({
            "modelo": nome,
            "max_seq_length": tamanho,
            "dimensao": embeddings.shape[1],
            "max_tokens": max(n_tokens),
            "cortadas": sum(n > tamanho for n in n_tokens),
            "tempo_s": round(tempo, 1),
        })
 
 
# 3. Resumo das combinações, em CSV e em tabela pronta para o README
tabela = pd.DataFrame(linhas)
tabela.to_csv(PASTA / "resumo_embeddings.csv", index=False)
 
print("\n| " + " | ".join(tabela.columns) + " |")
print("|" + "---|" * len(tabela.columns))
for _, linha in tabela.iterrows():
    print("| " + " | ".join(str(v) for v in linha) + " |")