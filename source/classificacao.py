import time

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# 1. Dados limpos (saída da Etapa 1): junta as notícias com e sem categoria (61 no total)
train = pd.read_csv("data/processed/train_limpo.csv")
unlabeled = pd.read_csv("data/processed/unlabeled_limpo.csv")
corpus = pd.concat([train, unlabeled], ignore_index=True)

# Cada notícia vira um único texto: título + corpo
textos = corpus["titulo"] + ". " + corpus["texto_limpo"]

# 2. O que vamos testar
# Cada modelo tem: (nome usado nos arquivos, nome do modelo, prefixo)
# O prefixo é um trecho colocado no começo de cada texto. Os modelos E5 foram feitos para
# receber "query: "; os demais não usam prefixo.
# Todos os modelos são gratuitos e rodam no próprio computador, sem chave de acesso.
# Na primeira execução eles são baixados da internet.
MODELOS = [
    ("minilm", "paraphrase-multilingual-MiniLM-L12-v2", ""),
    ("mpnet", "paraphrase-multilingual-mpnet-base-v2", ""),
    ("e5-small", "intfloat/multilingual-e5-small", "query: "),
    ("e5-base", "intfloat/multilingual-e5-base", "query: "),
]

# max_seq_length: quantos tokens (pedaços de palavra) o modelo lê de cada texto.
# O que passar desse limite é cortado. O padrão da biblioteca é 128.
TAMANHOS = [128, 256, 512]

# Combinação usada nas próximas etapas: ela é salva também como embeddings.npy
ESCOLHIDO = ("minilm", 256)
assert ESCOLHIDO[0] in [m[0] for m in MODELOS] and ESCOLHIDO[1] in TAMANHOS

# 3. Gera os embeddings (um vetor de números para cada texto) de cada combinação
linhas = []
for nome, modelo_id, prefixo in MODELOS:
    modelo = SentenceTransformer(modelo_id)  # carrega o modelo
    for tamanho in TAMANHOS:
        modelo.max_seq_length = tamanho
        textos_modelo = (prefixo + textos).tolist()

        # Conta os tokens de cada texto, para saber quantos passam do limite
        n_tokens = [len(t) for t in modelo.tokenizer(textos_modelo)["input_ids"]]

        # Transforma os textos em vetores e mede quanto tempo isso leva
        inicio = time.perf_counter()
        embeddings = modelo.encode(textos_modelo)
        tempo = time.perf_counter() - inicio
        print(nome, tamanho, embeddings.shape)  # (número de textos, tamanho do vetor)

        # Salva um arquivo por combinação, na mesma ordem das linhas do corpus.csv
        np.save(f"data/processed/embeddings_{nome}_{tamanho}.npy", embeddings)
        if (nome, tamanho) == ESCOLHIDO:
            np.save("data/processed/embeddings.npy", embeddings)

        linhas.append({"modelo": nome, "max_seq_length": tamanho,
                       "dimensao": embeddings.shape[1], "max_tokens": max(n_tokens),
                       "cortadas": sum(n > tamanho for n in n_tokens),
                       "tempo_s": round(tempo, 1)})

# 4. Salva as notícias na mesma ordem dos vetores
corpus.to_csv("data/processed/corpus.csv", index=False)

# 5. Resumo de todas as combinações, em CSV e em tabela para o README
tabela = pd.DataFrame(linhas)
tabela.to_csv("data/processed/resumo_embeddings.csv", index=False)
print("\n| " + " | ".join(tabela.columns) + " |")
print("|" + "---|" * len(tabela.columns))
for _, linha in tabela.iterrows():
    print("| " + " | ".join(str(v) for v in linha) + " |")