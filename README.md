# Desafio Técnico — Estágio em Ciência de Dados (FGV IBRE)

Mini motor de busca semântico e classificador de temas para notícias econômicas brasileiras de 2024 (63 notícias fictícias do desafio), em quatro etapas encadeadas:

```
noticias_brutas.json → [1. Limpeza] ─┬→ [2. Embeddings] → [3. Busca semântica]
                                     └→ [4. Classificação de temas]
```

**Resumo dos resultados**

| Etapa | O que foi feito | Resultado |
|---|---|---|
| 1. Limpeza | Remoção de HTML, cabeçalhos e rodapés; 2 duplicatas removidas | 61 notícias limpas (48 rotuladas + 13 sem rótulo) |
| 2. Embeddings | 4 modelos `sentence-transformers` × 3 tamanhos de entrada | Escolhido: `paraphrase-multilingual-mpnet-base-v2` (128 tokens) |
| 3. Busca | Similaridade de cosseno entre consulta e notícias | Top 3 com score; 8 de 12 resultados relevantes nas 4 consultas de validação |
| 4. Classificação | TF-IDF + validação cruzada aninhada | F1 macro 0,78 ± 0,12 (baseline: 0,14 ± 0,11); previsões em `previsoes.csv` |

**Índice:** [Como executar](#como-executar) · [Etapa 1](#etapa-1--limpeza-e-tratamento-de-texto) · [Etapa 2](#etapa-2--geração-de-embeddings) · [Etapa 3](#etapa-3--motor-de-busca-semântico) · [Etapa 4](#etapa-4--classificação-de-temas) · [Avaliação crítica](#avaliação-crítica)

Nenhuma etapa usa API paga ou chave de acesso.

---

## Como executar

**Pré-requisitos:** Python 3.10 ou superior (desenvolvido com o 3.14) e conexão com a internet apenas na primeira execução da Etapa 2, para baixar os modelos. Nenhuma etapa usa API paga ou chave de acesso.

**Estrutura esperada do repositório**

```
├── data/
│   ├── raw/noticias_brutas.json      # dados de entrada
│   └── processed/                    # gerado pelas etapas (limpo, embeddings, resultados)
├── notebooks/                        # Etapa 1 (e EDA)
│   ├── data_quality.ipynb
│   ├── EDA.ipynb
│   ├── preprocessing.ipynb
│   └── feature_eng.ipynb
├── source/
│   ├── limpeza.py                    # Etapa 1
│   ├── embeddings.py                 # Etapa 2
│   ├── busca.py                      # Etapa 3
│   └── classificacao.py              # Etapa 4
├── previsoes.csv                     # saída da Etapa 4
├── matriz_confusao.png               # saída da Etapa 4
├── requirements.txt
└── README.md
```

**Passo a passo** (cada passo depende do anterior)

```bash
# 1. Instalar as dependências
pip install -r requirements.txt

# 2. Etapa 1: abrir cada notebook da pasta notebooks/ e executar todas as células, nesta ordem:
#    data_quality.ipynb -> preprocessing.ipynb -> feature_eng.ipynb
#    (o EDA.ipynb é independente e serve só para a análise exploratória)

# 3. Etapas 2 a 4: rodar os scripts, a partir da raiz do projeto
python source/embeddings.py       # Etapa 2: gera os vetores
python source/busca.py            # Etapa 3: roda as 4 consultas e salva resultados_busca.csv
python source/classificacao.py    # Etapa 4: avalia, gera previsoes.csv e a matriz de confusão
```

**Observações**
- Os notebooks usam caminhos relativos à pasta `notebooks/`, então devem ser executados de dentro dela (o Jupyter faz isso por padrão ao abrir o notebook).
- Os arquivos de embeddings (`.npy`) não precisam estar no repositório: o `embeddings.py` os gera. Na primeira execução, os modelos são baixados e ficam em cache.
- Para testar rápido, edite a variável `APENAS` no topo do `embeddings.py` (por exemplo, `APENAS = ["e5-small"]`). Nesse caso, o bônus da Etapa 4 só funcionará para os modelos gerados.
- A busca (`busca.py`) usa o modelo definido nas variáveis do topo do arquivo. Se mudar o modelo escolhido, ajuste essas variáveis e rode a busca de novo.

---

## Etapa 1 — Limpeza e Tratamento de Texto

**Objetivo:** transformar o campo `texto` (HTML coletado da web) em texto limpo, pronto para as etapas de embeddings, busca semântica e classificação, e salvar os dados tratados localmente.

**Arquivos desta etapa**

| Arquivo | Função |
|---|---|
| `notebooks/data_quality.ipynb` | Inspeção inicial: estrutura, tipos, duplicatas, valores ausentes. Separa notícias rotuladas e sem rótulo |
| `notebooks/EDA.ipynb` | Análise exploratória do conjunto rotulado |
| `source/limpeza.py` | Função `limpar_texto` (limpeza do texto bruto) |
| `notebooks/preprocessing.ipynb` | Remove duplicatas, aplica a limpeza e valida o resultado |
| `data/processed/train_limpo.csv` | Notícias rotuladas, já tratadas |
| `data/processed/unlabeled_limpo.csv` | Notícias sem rótulo, já tratadas |

---

### 1. O que encontrei nos dados

**Estrutura.** O arquivo tem 63 notícias e 6 campos (`id`, `titulo`, `texto`, `categoria`, `data`, `fonte`). O `id` é uma chave única (63 valores distintos) e não há linhas completamente duplicadas.

**Valores ausentes.** A única variável com ausência é `categoria`: 13 de 63 notícias (20,6%) estão sem rótulo. Isso não é um problema de qualidade a ser corrigido, e sim a própria tarefa da Etapa 4: essas 13 notícias são o conjunto a ser classificado. As 50 notícias rotuladas distribuem-se em 6 categorias de tamanho semelhante (8 ou 9 notícias cada), ou seja, as classes são praticamente balanceadas, embora a amostra seja pequena.

| Categoria | n |
|---|---|
| Inflação | 9 |
| Atividade Econômica | 9 |
| Contas Públicas | 8 |
| Mercado de Trabalho | 8 |
| Política Monetária | 8 |
| Setor Externo e Câmbio | 8 |

**Títulos duplicados.** Há 61 títulos distintos entre 63 notícias, ou seja, 2 títulos aparecem duas vezes ("Gasolina sobe 1,8% nas bombas…" e "Volume de serviços sobe 0,5% em agosto…"). Nos dois casos, uma das cópias tem a fonte marcada como `Replicado de <fonte original>` (ids 32 e 52): são republicações da mesma notícia, não notícias novas.

**Fonte e data.** Os 7 valores de `fonte` incluem os rótulos `Replicado de …` (2 ocorrências) e `Desconhecida` (1 ocorrência). Todas as datas seguem o formato `YYYY-MM-DD`, sem inconsistência de formato.

**Sujeira no campo `texto`.** O texto veio de páginas web e mistura conteúdo e ruído:

- **Marcação HTML:** `<p>`, `<span class="data-publicacao">`, `<strong>`, `<em>`.
- **Entidades HTML** em formato nomeado e numérico: `&ccedil;`, `&atilde;`, `&ndash;`, `&nbsp;`, `&#231;`.
- **Cabeçalhos com data**, em formatos diferentes, que não fazem parte do conteúdo da notícia:
  - `Por Redação | 12 de setembro de 2024`
  - `Atualizado em 2024-06-25 17:40:00`
  - `Publicado em: 14/11/2024 às 10h20`
  - `30/10/2024 – Nota à Imprensa`
  - `dd/mm/aaaa - <fonte> | Economia`
  - marcações entre colchetes (`[...]`)
- **Rodapés editoriais** (`Leia também`, `Fonte:` etc.).
- **Espaços e quebras de linha irregulares**, inclusive espaço não separável (`&nbsp;`).

**Caso extremo (id 47).** A notícia tem o texto `Dólar.` (uma palavra), título "Nota curta", fonte `Desconhecida` e nenhuma categoria. Ela é um outlier de tamanho (na EDA, o box plot do número de palavras mostra esse ponto isolado).

---

### 2. Decisões de tratamento

**2.1 Separar rotuladas e sem rótulo antes de qualquer tratamento.** A partição (`df_labeled`: 50 linhas; `df_unlabeled`: 13 linhas) é feita no `data_quality.ipynb`. A limpeza é aplicada de forma idêntica aos dois grupos, para que o texto das notícias a classificar tenha a mesma distribuição do texto de treino. A limpeza não usa nenhuma informação do rótulo, então não há vazamento.

**2.2 Duplicatas: remover só no treino, e só no pré-processamento.** Na análise de qualidade, apenas sinalizei os títulos repetidos, sem alterá-los. A remoção ocorre no `preprocessing.ipynb`, onde excluo as cópias `Replicado de …` (ids 32 e 52). Mantive a versão original porque as duplicatas, se ficassem, contariam o mesmo conteúdo duas vezes e poderiam inflar as métricas do modelo, caso uma cópia caísse no treino e outra na validação. As duas cópias removidas são rotuladas, por isso a remoção se aplica ao treino (50 → 48 linhas).

**2.3 Limpeza por expressões regulares (`limpar_texto`), em ordem.**

1. Remove blocos `<script>`, `<style>` e comentários HTML (por precaução; o conteúdo deles não é texto de notícia).
2. Remove as tags HTML e converte entidades para caracteres reais com `html.unescape`. A ordem importa: remover as tags antes evita que `&lt;` seja interpretado como uma tag.
3. Corta o rodapé editorial: tudo a partir de `Leia também`, `Assine`, `Receba as notícias`, `Proibida a reprodução`, `Todos os direitos`, `Publicidade` ou `Fonte:`.
4. Normaliza espaços (`" ".join(texto.split())`, que também elimina o espaço não separável) e remove o espaço antes de pontuação.
5. Remove o cabeçalho com data no início do texto, nos formatos listados na seção 1.

**2.4 O que decidi não fazer.**

- **Não remover o outlier (id 47).** Ele é uma notícia legítima, não um erro de coleta, e é um dos itens sem rótulo. Removê-lo faria perder justamente uma das 13 observações que o desafio pede para classificar. O custo é que o embedding de um texto de uma palavra tende a ser pouco informativo; por isso a previsão para esse item deve ser lida com cautela.
- **Não imputar `categoria`.** Os 13 ausentes são o alvo da Etapa 4, não uma falha de coleta a ser preenchida.
- **Não usar `data` e `fonte` como variáveis do modelo.** Na EDA não vi associação clara delas com a categoria, e o desafio pede a classificação a partir do texto. Isso é tratado na `feature_eng.ipynb`.
- **Não normalizar caixa, acentos nem remover stopwords nesta etapa.** Os modelos de embeddings usam o texto em linguagem natural, e essas transformações poderiam piorar a representação. Se a etapa de TF-IDF exigir, isso é decidido na Etapa 4.

---

### 3. Validação

No `preprocessing.ipynb`:

- **Contagem:** 63 notícias − 2 duplicatas = 61 = **48** rotuladas + **13** sem rótulo. A impressão do `shape` confirma `(48, 7)` e `(13, 7)`.
- **Teste automático (`assert`):** nenhum texto limpo, em nenhum dos dois conjuntos, contém `<`, entidades HTML (`&...;`), `Leia também` ou `Fonte:`.
- **Conferência adicional:** rodei a função nas 63 notícias brutas e verifiquei que não restou cabeçalho com data, espaço não separável nem sinal `&`. A única notícia com menos de 15 palavras é a do id 47.

### 4. Saída

Os dados tratados são salvos localmente em `data/processed/`:

- `train_limpo.csv` (48 linhas, com a coluna nova `texto_limpo`)
- `unlabeled_limpo.csv` (13 linhas, com a coluna nova `texto_limpo`)

O texto original (`texto`) é mantido nas duas tabelas para rastreabilidade.

### 5. Limitações

- As expressões regulares foram escritas para os formatos de cabeçalho e rodapé **observados nestas 63 notícias**. Em dados novos, com outros formatos, seria preciso revisar os padrões; uma solução mais robusta usaria um parser HTML (por exemplo, BeautifulSoup) combinado com regras por fonte.
- Com apenas 48 notícias de treino, qualquer decisão de limpeza afeta uma fração relevante da amostra. Por isso priorizei regras explícitas e verificáveis (com `assert`) em vez de transformações agressivas.


---

## Etapa 2 — Geração de Embeddings

**Objetivo:** representar cada notícia como um vetor numérico com a biblioteca `sentence-transformers`, de modo que textos com significado parecido fiquem próximos no espaço vetorial. Esses vetores alimentam a busca semântica (Etapa 3) e a classificação de temas (Etapa 4). Nesta seção também justifico o modelo escolhido.

**Arquivos desta etapa**

| Arquivo | Função |
|---|---|
| `source/embeddings.py` | Gera os vetores de cada combinação modelo × tamanho máximo de entrada |
| `data/processed/embeddings_<modelo>_<tamanho>.npy` | Matriz de vetores (uma linha por notícia) |
| `data/processed/corpus.csv` | Notícias na mesma ordem dos vetores (linha *i* do CSV = vetor *i*) |
| `data/processed/resumo_embeddings.csv` | Dimensão, tamanho máximo em tokens, textos cortados e tempo de cada combinação |

---

### 1. Como os embeddings foram gerados

**Entrada.** Cada notícia vira um único texto: `título + ". " + texto_limpo` (coluna `texto_modelo`, criada na `feature_eng.ipynb`). Usei o título junto do corpo porque ele costuma resumir o tema da notícia. O corpus tem as **61 notícias** (48 rotuladas + 13 sem rótulo), todas vetorizadas juntas e de forma idêntica. Esta etapa não usa a variável `categoria`, então não há vazamento de informação do rótulo.

**Modelos comparados.** Testei quatro modelos multilíngues (que suportam português), todos abertos e gratuitos:

| Nome no projeto | Modelo | Prefixo no texto |
|---|---|---|
| `minilm` | `paraphrase-multilingual-MiniLM-L12-v2` | nenhum |
| `mpnet` | `paraphrase-multilingual-mpnet-base-v2` | nenhum |
| `e5-small` | `intfloat/multilingual-e5-small` | `query: ` |
| `e5-base` | `intfloat/multilingual-e5-base` | `query: ` |

O prefixo `query: ` é a convenção dos modelos E5, treinados para receber esse marcador no início do texto. Os modelos `paraphrase-*` não usam prefixo.

**Tamanho máximo de entrada (`max_seq_length`).** Cada modelo lê apenas os primeiros *N* tokens de um texto e corta o resto. Testei 128, 256 e 512 tokens. A coluna `cortadas` da tabela abaixo informa quantas notícias passam do limite, e é por ela que sei se o corte chega a perder informação. O maior texto do corpus tem 137 tokens (140 nos modelos E5, que usam outro tokenizador e o prefixo `query: `). Com 128 tokens, 1 ou 2 das 61 notícias são cortadas; com 256 e 512, nenhuma. Como 256 e 512 geram exatamente os mesmos textos de entrada, os vetores e os resultados são iguais nesses dois tamanhos.

**Normalização.** Os vetores são normalizados (`normalize_embeddings=True`), isto é, têm norma 1. Com isso, a similaridade de cosseno é igual ao produto escalar, o que simplifica a busca (Etapa 3) e deixa as distâncias comparáveis entre textos.

**Resumo das combinações geradas.** Tabela produzida pelo `embeddings.py` (arquivo `resumo_embeddings.csv`):

| modelo | max_seq_length | dimensão | max_tokens | cortadas | tempo_s |
|---|---|---|---|---|---|
| minilm | 128 | 384 | 137 | 1 | 5,7 |
| minilm | 256 | 384 | 137 | 0 | 4,2 |
| minilm | 512 | 384 | 137 | 0 | 4,3 |
| mpnet | 128 | 768 | 137 | 1 | 15,2 |
| mpnet | 256 | 768 | 137 | 0 | 14,7 |
| mpnet | 512 | 768 | 137 | 0 | 14,5 |
| e5-small | 128 | 384 | 140 | 2 | 3,8 |
| e5-small | 256 | 384 | 140 | 0 | 4,7 |
| e5-small | 512 | 384 | 140 | 0 | 4,4 |
| e5-base | 128 | 768 | 140 | 2 | 12,9 |
| e5-base | 256 | 768 | 140 | 0 | 14,9 |
| e5-base | 512 | 768 | 140 | 0 | 14,7 |

`dimensão` é o tamanho de cada vetor, `max_tokens` é o maior texto do corpus em tokens e `tempo_s` é o tempo para vetorizar as 61 notícias em CPU. O tempo varia com a máquina e a primeira execução inclui o aquecimento do modelo, então serve apenas para comparar a ordem de grandeza: os modelos de 768 dimensões (`mpnet` e `e5-base`) levam cerca de 13 a 16 s, e os de 384 dimensões (`minilm` e `e5-small`), cerca de 4 a 5 s.

---

### 2. Como o modelo foi escolhido

A escolha segue critérios definidos **antes** de olhar os resultados, em ordem de prioridade:

1. **Funciona em português.** Todos os candidatos são multilíngues.
2. **Roda localmente, sem custo.** Nenhum precisa de API paga nem de chave de acesso (ver seção 3).
3. **Qualidade para a tarefa.** O critério principal é o **F1 macro** obtido ao classificar os vetores de cada combinação (regressão logística e SVM linear), com a mesma validação cruzada estratificada e repetida da Etapa 4 (4 partes × 10 repetições). Usei F1 macro porque as seis categorias têm o mesmo peso e a amostra é pequena; a acurácia esconderia erros em classes específicas.
4. **Custo computacional.** Dimensão do vetor e tempo de geração.
5. **Desempate.** O script escolhe a combinação com o maior F1 macro médio. Ao comentar o resultado, verifico se a diferença para as demais é menor que o desvio padrão; nesse caso trato como empate, e o custo computacional (critério 4) decide se vale trocar. Neste corpus de 61 textos, a diferença de custo é de segundos e não pesa.

**Resultado da comparação** (F1 macro, média ± desvio padrão entre as repetições da validação cruzada):

| modelo | max_seq_length | SVM linear | Regressão logística |
|---|---|---|---|
| minilm | 128 | 0,851 ± 0,088 | 0,814 ± 0,092 |
| minilm | 256 | 0,848 ± 0,086 | 0,816 ± 0,095 |
| minilm | 512 | 0,848 ± 0,086 | 0,816 ± 0,095 |
| mpnet | 128 | 0,878 ± 0,082 | 0,839 ± 0,111 |
| mpnet | 256 | 0,873 ± 0,080 | 0,834 ± 0,106 |
| mpnet | 512 | 0,873 ± 0,080 | 0,834 ± 0,106 |
| e5-small | 128 | 0,832 ± 0,136 | 0,815 ± 0,124 |
| e5-small | 256 | 0,831 ± 0,137 | 0,815 ± 0,126 |
| e5-small | 512 | 0,831 ± 0,137 | 0,815 ± 0,126 |
| e5-base | 128 | 0,844 ± 0,129 | 0,835 ± 0,139 |
| e5-base | 256 | 0,847 ± 0,125 | 0,835 ± 0,139 |
| e5-base | 512 | 0,847 ± 0,125 | 0,835 ± 0,139 |

Cada vetor foi classificado com regressão logística e com SVM linear, na mesma validação cruzada da Etapa 4 (4 partes × 10 repetições). A SVM linear foi melhor que a regressão logística nos quatro modelos (média de 0,850 contra 0,825).

**Modelo escolhido: `paraphrase-multilingual-mpnet-base-v2` (`mpnet`) com `max_seq_length = 128`, classificado com SVM linear.**

**Justificativa.** Essa combinação teve o maior F1 macro médio (0,878 ± 0,082), e também o menor desvio entre as melhores. Mas a vantagem é pequena: o 2º modelo (`minilm`, 0,851 ± 0,088) está 0,027 abaixo, bem menos que um desvio padrão, e os quatro modelos ficam dentro de 0,046 entre si. Em termos estatísticos, os modelos estão praticamente empatados neste corpus. Mantive o de maior F1 porque o custo extra do `mpnet` é de poucos segundos para vetorizar as 61 notícias (cerca de 15 s contra 5 s do `minilm`); num corpus bem maior, o `minilm` seria a alternativa mais econômica.

Quanto ao tamanho, 128 e 256 dão resultados equivalentes (0,878 contra 0,873 no `mpnet`), e a diferença vem apenas de uma notícia cortada com 128 tokens. Mantive o 128, que foi o escolhido pelo critério, e registro que 256 evitaria qualquer corte, sem mudar a conclusão.

**Cuidados com a interpretação.** São 12 configurações (4 modelos × 3 tamanhos) avaliadas em apenas 48 notícias rotuladas, em média cerca de 8 por categoria. Isso traz duas consequências:

- **Viés de seleção.** Escolher o melhor entre 12 resultados tende a produzir um desempenho otimista: o máximo de várias estimativas ruidosas supera a média verdadeira. O F1 reportado deve ser lido como um limite superior, não como uma previsão do desempenho em dados novos.
- **Diferenças pequenas não são evidência.** Com amostra tão pequena, a variação entre repetições da validação cruzada é grande. Por isso reporto o desvio padrão e trato como empate as diferenças menores que ele, o que acontece entre quase todos os modelos desta tabela.

---

### 3. Reprodutibilidade: roda na máquina de quem avalia

- **Sem API paga e sem chave.** Os modelos são abertos e executados localmente com `sentence-transformers`. Não há nenhuma chamada a serviços externos pagos.
- **Download na primeira execução.** Na primeira vez, a biblioteca baixa os pesos de cada modelo do Hugging Face Hub, que é público e gratuito, e os guarda em cache. Os modelos *base* têm cerca de 1 GB e os *small* e *MiniLM*, menos. Depois do primeiro download, tudo roda **offline**.
- **Roda em CPU.** São apenas 61 textos curtos, então GPU não é necessária.
- **Dependências:** `sentence-transformers`, `pandas` e `numpy` (instaladas com `pip install -r requirements.txt`).
- **Como executar**, a partir da raiz do projeto (a Etapa 1 precisa ter sido rodada antes):

```bash
python source/embeddings.py
```

Para testar rápido ou gerar só o modelo final, edite a variável `APENAS` no topo do script (por exemplo, `APENAS = ["e5-small"]`).

**Verificações automáticas no script:**

- o corpus tem exatamente 61 notícias (48 + 13) e nenhum texto vazio;
- cada matriz de vetores tem 61 linhas, uma por notícia, na mesma ordem do `corpus.csv`.

---

### 4. Limitações

- Os modelos são usados **como vêm** (pré-treinados), sem ajuste fino. Com 48 exemplos rotulados, o ajuste fino provavelmente causaria sobreajuste.
- A notícia de id 47 (`Dólar.`, título "Nota curta") gera um vetor com pouca informação, então qualquer previsão ou resultado de busca para ela deve ser lido com cautela. Numa execução preliminar da busca semântica (Etapa 3) com outro modelo, ela chegou a aparecer em 1º lugar para uma consulta que continha a palavra "dólar", apenas pela coincidência da palavra e não pelo conteúdo; isso não ocorreu com o modelo escolhido, mas o risco existe.
- A comparação entre modelos vale para este corpus pequeno e de notícias econômicas, e pode não se repetir em outros domínios ou em um volume maior de textos.

---

## Etapa 3 — Motor de Busca Semântico

**Objetivo:** receber uma consulta em texto livre e devolver as 3 notícias mais relevantes do corpus, cada uma com seu score, usando similaridade semântica entre os embeddings da Etapa 2.

**Arquivos desta etapa**

| Arquivo | Função |
|---|---|
| `source/busca.py` | Motor de busca: recebe a consulta e imprime as 3 notícias mais próximas com o score |
| `data/processed/resultados_busca.csv` | Top 3 de cada consulta de validação (id, título, categoria, score, consulta) |

---

### 1. Como o motor funciona

1. **Corpus.** A busca percorre as **61 notícias** do `corpus.csv`, ou seja, as 48 rotuladas e as 13 sem rótulo. A busca não usa a categoria, então as notícias sem rótulo também podem aparecer.
2. **Consulta → vetor.** A consulta é transformada em vetor pelo mesmo modelo da Etapa 2 (`paraphrase-multilingual-mpnet-base-v2`, ou `mpnet`, com `max_seq_length = 128` e sem prefixo), com o mesmo prefixo e a mesma normalização usados no corpus. Usar o mesmo tratamento nos dois lados é o que torna a comparação válida.
3. **Similaridade.** Calculo a similaridade de cosseno entre o vetor da consulta e o de cada notícia. Quanto maior, mais parecidos são os significados.
4. **Resultado.** Ordeno do maior para o menor score e retorno as 3 primeiras, com id, título e score.

Para executar (na raiz do projeto, depois de rodar o `embeddings.py`):

```bash
python source/busca.py                  # roda as 4 consultas de validação e salva o CSV
python source/busca.py "juros altos"    # busca uma consulta digitada
```

---

### 2. Resultados e comentários

Validei o motor com as 3 consultas do desafio e uma de minha escolha ("custo de vida das famílias"), usando o modelo escolhido na Etapa 2. A coluna **Avaliação** é uma leitura minha: ✅ relevante, ⚠️ parcialmente relevante, ❌ não relevante. Julguei pelo título e pela categoria (quando existe), então é uma avaliação subjetiva.

#### Consulta 1: "déficit fiscal e endividamento do governo"

| Pos. | id | Título | Categoria | Score | Avaliação |
|---|---|---|---|---|---|
| 1 | 40 | Governo central tem déficit primário de R$ 18,4 bilhões em maio | Contas Públicas | 0,830 | ✅ |
| 2 | 1 | Despesa com juros da dívida pública chega a 6,2% do PIB em doze meses | Contas Públicas | 0,818 | ✅ |
| 3 | 39 | Projeção de déficit primário para 2025 sobe para 0,7% do PIB, mostra consenso de mercado | Contas Públicas | 0,759 | ✅ |

**Comentário:** os três resultados são de Contas Públicas e tratam de déficit e de dívida, as duas ideias da consulta. Ficou de fora a notícia de id 60, "Dívida bruta do governo geral sobe para 78,1% do PIB" (sem rótulo), que fala diretamente de endividamento; a Etapa 4 a classificou como Contas Públicas, o que confirma que ela era um bom candidato.

#### Consulta 2: "queda da atividade industrial"

| Pos. | id | Título | Categoria | Score | Avaliação |
|---|---|---|---|---|---|
| 1 | 48 | Produção industrial recua 0,9% em abril e interrompe sequência de altas | Atividade Econômica | 0,733 | ✅ |
| 2 | 63 | Indústria fecha vagas em dois meses seguidos, mostram dados do Caged | Mercado de Trabalho | 0,719 | ⚠️ |
| 3 | 28 | Subutilização da força de trabalho cai para 15,7% e é a menor desde 2015 | Mercado de Trabalho | 0,567 | ❌ |

**Comentário:** o 1º resultado é exatamente o esperado. O 2º fala de indústria, mas o assunto é emprego, não produção. O 3º é de mercado de trabalho e não tem relação com a consulta; o score dele cai bastante em relação ao anterior (de 0,719 para 0,567), o que sinaliza um resultado fraco. Ao verificar o corpus, há uma notícia mais adequada que ficou de fora: o id 59, "Uso da capacidade instalada da indústria sobe para 81,6% em junho" (Atividade Econômica), que trata de atividade industrial, embora com alta e não com queda.

#### Consulta 3: "valorização do dólar e impacto nas exportações"

| Pos. | id | Título | Categoria | Score | Avaliação |
|---|---|---|---|---|---|
| 1 | 38 | Importações de bens de capital caem 5% e refletem juros elevados | Setor Externo e Câmbio | 0,630 | ⚠️ |
| 2 | 22 | Dólar fecha acima de R$ 5,50 com aversão a risco no exterior | sem rótulo | 0,597 | ✅ |
| 3 | 24 | Balança comercial tem superávit de US$ 8,3 bilhões em agosto | Setor Externo e Câmbio | 0,588 | ✅ |

**Comentário:** os três resultados são de comércio exterior e câmbio, e a consulta tem duas ideias que foram cobertas: o id 22 trata do dólar e o id 24 do saldo comercial, que depende das exportações. O 1º lugar é parcial, porque fala de importações e de juros, não de dólar nem de exportações. As notícias que falam explicitamente de exportações (ids 18, "Exportações de petróleo batem recorde…", e 45, "Exportações de carne bovina para a China crescem 18%…") ficaram fora do top 3. A notícia de id 47 (texto só "Dólar.") não apareceu com este modelo.

#### Consulta 4 (minha escolha): "custo de vida das famílias"

| Pos. | id | Título | Categoria | Score | Avaliação |
|---|---|---|---|---|---|
| 1 | 49 | Rendimento médio real dos trabalhadores atinge o maior valor da série | Mercado de Trabalho | 0,586 | ⚠️ |
| 2 | 8 | Expectativa de inflação dos consumidores recua em setembro, aponta sondagem | Inflação | 0,566 | ✅ |
| 3 | 20 | Inflação de serviços segue resistente e preocupa analistas | Inflação | 0,535 | ✅ |

**Comentário:** escolhi essa consulta porque ela não usa a palavra "inflação", e o modelo ainda assim encontrou duas notícias de Inflação (ids 8 e 20), o que mostra que ele captura significado e não apenas palavras. O 1º resultado é de renda do trabalhador: tem relação com o orçamento das famílias, mas não com o custo de vida, e provavelmente foi atraído pela palavra "famílias". Os scores dessa consulta são os mais baixos (0,535 a 0,586), o que combina com uma consulta mais vaga.

---

### 3. Observações gerais

- **Resumo da avaliação (12 resultados):** 8 relevantes, 3 parcialmente relevantes e 1 não relevante. Como são só 4 consultas e 12 resultados, e a avaliação é minha, esse número é uma ilustração e não uma medida de desempenho.
- **Os scores não são comparáveis entre consultas.** O score do 1º resultado varia de 0,83 (consulta 1) a 0,59 (consulta 4), conforme o quanto a consulta se parece com algum texto específico. Por isso não existe um limiar de corte único: o resultado irrelevante da consulta 2 (0,567) tem score maior que dois resultados relevantes da consulta 4 (0,566 e 0,535). Dentro de uma mesma consulta, uma queda grande de score ajuda a identificar um resultado fraco (consulta 2: de 0,719 para 0,567), mas isso não vale sempre: nas consultas 3 e 4, os resultados parciais têm scores quase iguais aos dos relevantes.
- **Acerta o assunto geral, mas deixa de fora notícias muito específicas.** Em três consultas, uma notícia diretamente relacionada ficou de fora do top 3 (ids 60, 59 e 18/45), enquanto notícias de temas vizinhos, como emprego, ocuparam posições do ranking.
- **Efeito do modelo.** Numa execução preliminar com outro modelo, a notícia de id 47 (texto só "Dólar.") chegou ao 1º lugar na consulta 3 por coincidência de palavra. Com o `mpnet` isso não aconteceu, mas mostra que a busca pode ser sensível a textos muito curtos, dependendo do modelo.

---

### 4. Limitações e possíveis melhorias

- **O corpus é pequeno (61 notícias).** Para alguns temas há poucas notícias, então um erro de ranking pode refletir a falta de candidatos e não só o modelo.
- **Notícias muito curtas podem distorcer o ranking.** O id 47 é o exemplo: um texto de uma palavra pode aparecer no topo por coincidência. Uma precaução simples é ignorar na busca as notícias com poucas palavras, ou sinalizá-las no resultado.
- **A busca só olha o significado geral.** Uma busca híbrida, combinando embeddings com busca por palavras (como BM25), ajudaria a trazer notícias que citam explicitamente os termos da consulta, como as de exportações (ids 18 e 45) na consulta 3.
- **Validação feita à mão.** Para avaliar com mais rigor seria preciso definir antes, para cada consulta, quais notícias são relevantes, e então calcular métricas como precisão@3. Isso exigiria mais consultas do que as 4 usadas aqui.

---

## Etapa 4 — Classificação de Temas

**Objetivo:** prever a categoria das 13 notícias sem tema (`categoria: null`) com um classificador do `scikit-learn`, usando o texto representado por TF-IDF, e avaliar o modelo de forma criteriosa antes de aplicá-lo.

**Arquivos desta etapa**

| Arquivo | Função |
|---|---|
| `source/classificacao.py` | Compara os modelos, avalia, analisa os erros e gera as previsões |
| `previsoes.csv` | Previsões para as 13 notícias sem categoria (colunas `id` e `categoria_prevista`) |
| `matriz_confusao.png` | Matriz de confusão das previsões de validação |
| `data/processed/resultados_classificacao_embeddings.csv` | Bônus: resultado de cada embedding da Etapa 2 |
| `data/processed/embedding_escolhido.csv` | Bônus: combinação de embedding com maior F1 macro |

---

### 1. Dados e representação

- **Treino e avaliação:** as **48 notícias rotuladas**, depois da remoção das duplicatas (Etapa 1). As seis categorias têm exatamente 8 notícias cada, ou seja, as classes são perfeitamente balanceadas.
- **Para prever:** as **13 notícias sem categoria**.
- **Texto de entrada:** `título + ". " + texto limpo` (coluna `texto_modelo`), o mesmo texto usado nos embeddings.
- **Representação (TF-IDF):** testei duas formas, e o próprio procedimento de validação escolhe a melhor:
  - **Palavras:** unigramas e bigramas, com lista de *stopwords* em português (o `scikit-learn` não traz uma) e `sublinear_tf=True`, que reduz o peso de palavras muito repetidas num mesmo texto.
  - **Caracteres:** n-gramas de 3 a 5 caracteres dentro das palavras (`char_wb`), que toleram variações de flexão e de grafia.

### 2. Modelos comparados

Quatro classificadores, combinados com as duas representações (8 combinações no total):

| Classificador | Observação |
|---|---|
| Regressão logística, `alpha = 1` | Linear, regularização padrão |
| Regressão logística, `alpha = 0,1` | Linear, regularização mais fraca (quanto maior o `alpha`, mais simples o modelo) |
| SVM linear (`LinearSVC`) | Linear, comum em classificação de texto |
| `ComplementNB` | Naive Bayes indicado para texto com poucos exemplos por classe |

Escolhi modelos lineares e simples porque, com 48 exemplos e milhares de atributos esparsos (palavras e n-gramas), modelos mais flexíveis tendem a sobreajustar.

### 3. Como avaliei

- **Métrica: F1 macro.** É a média do F1 de cada categoria, com o mesmo peso para todas. Usei essa métrica porque as seis categorias têm a mesma importância e porque ela mostra se alguma categoria específica está sendo sacrificada, o que a acurácia pode esconder.
- **Validação cruzada aninhada.** Com poucos dados, escolher o melhor modelo e medir o desempenho na mesma validação produz um resultado otimista. Por isso uso dois níveis:
  - **Nível externo (avaliação):** validação cruzada estratificada em 4 partes, repetida 10 vezes (40 avaliações). A estratificação mantém a proporção das categorias em cada parte (2 notícias de cada categoria por parte de teste).
  - **Nível interno (escolha):** dentro de cada parte de treino, uma validação cruzada em 3 partes escolhe a melhor das 8 combinações. A parte de teste externa nunca participa dessa escolha.
- **Repetições.** Com 12 notícias por parte de teste, o resultado muda bastante conforme o sorteio das partes. Repetir 10 vezes e reportar média e desvio padrão reduz essa dependência da sorte.
- **Sem vazamento de informação.** O TF-IDF fica dentro do `Pipeline`, então o vocabulário e os pesos são calculados só com os dados de treino de cada parte. Os embeddings usados no bônus são gerados sem usar as categorias.
- **Baseline.** Um classificador que sorteia a categoria respeitando as proporções (`DummyClassifier`). Com 6 classes balanceadas, espera-se um F1 macro em torno de 0,17. Qualquer modelo útil precisa superar isso com folga.

### 4. Resultados

| modelo | f1_macro (média ± dp) |
|---|---|
| TF-IDF (validação aninhada) | 0,78 ± 0,12 |
| Baseline aleatório | 0,14 ± 0,11 |

O TF-IDF obtém um F1 macro mais de cinco vezes maior que o do acaso, então o classificador aprende o tema a partir do texto. O desvio de 0,12 é grande: com apenas 12 notícias em cada parte de teste, um único erro muda bastante o F1 da parte.

O desvio padrão é a variação do F1 entre as 40 partes de teste, **não** um intervalo de confiança: como as repetições reaproveitam as mesmas 48 notícias, as partes não são independentes e o desvio é apenas uma medida de instabilidade.

**Combinação escolhida pelo modelo final** (treinado com as 48 notícias rotuladas):

**`ComplementNB` com TF-IDF de caracteres** (`char_wb`, n-gramas de 3 a 5 caracteres).

Esse resultado vem do ajuste final feito com as 48 notícias. Na validação aninhada, a combinação vencedora pode mudar de uma parte para outra, então o F1 de 0,78 mede o **procedimento completo** (escolher entre as 8 combinações e treinar), e não esta combinação isolada.

### 5. Onde o modelo erra

O relatório por categoria e a matriz de confusão (`matriz_confusao.png`) vêm de uma única partição em 4 partes, em que cada notícia é prevista por um modelo que não a viu. Como é uma só partição, esses números são mais ruidosos que o F1 médio acima e servem para entender o tipo de erro, não para medir o desempenho.

Nessa partição o modelo acertou 39 das 48 notícias (acurácia de 0,81). Resultado por categoria:

| categoria | precisão | recall | F1 |
|---|---|---|---|
| Atividade Econômica | 0,71 | 0,62 | 0,67 |
| Contas Públicas | 0,70 | 0,88 | 0,78 |
| Inflação | 0,80 | 1,00 | 0,89 |
| Mercado de Trabalho | 1,00 | 0,88 | 0,93 |
| Política Monetária | 0,78 | 0,88 | 0,82 |
| Setor Externo e Câmbio | 1,00 | 0,62 | 0,77 |

As 9 notícias classificadas errado:

| id | título | categoria real | previsto |
|---|---|---|---|
| 6 | Real tem a maior desvalorização entre moedas emergentes em 2024 | Setor Externo e Câmbio | Política Monetária |
| 11 | Banco Central ajusta regras de depósito compulsório sobre depósitos à vista | Política Monetária | Contas Públicas |
| 23 | Reajustes salariais em negociações coletivas superam a inflação pelo décimo mês seguido | Mercado de Trabalho | Inflação |
| 34 | Safra recorde de soja eleva a projeção de crescimento do PIB agropecuário | Atividade Econômica | Contas Públicas |
| 35 | Câmara aprova regulamentação da reforma tributária e define alíquota de referência | Contas Públicas | Atividade Econômica |
| 38 | Importações de bens de capital caem 5% e refletem juros elevados | Setor Externo e Câmbio | Atividade Econômica |
| 43 | IBC-Br indica expansão de 0,3% da atividade econômica em setembro | Atividade Econômica | Política Monetária |
| 48 | Produção industrial recua 0,9% em abril e interrompe sequência de altas | Atividade Econômica | Inflação |
| 50 | Déficit em transações correntes soma US$ 3,9 bilhões em setembro | Setor Externo e Câmbio | Contas Públicas |

![Matriz de confusão](matriz_confusao.png)

**Comentário.**

- **Categorias mais difíceis:** Atividade Econômica (F1 0,67) e Setor Externo e Câmbio (recall 0,62, com 3 de 8 notícias perdidas). Inflação tem recall 1,00 mas precisão 0,80, porque recebe notícias de outras categorias (ids 23 e 48).
- **Sem confusão dominante.** Os 9 erros se espalham por pares de categorias diferentes, e nenhum par concentra os erros. Isso é coerente com categorias que se sobrepõem em vez de uma falha sistemática.
- **Erros plausíveis, mesmo para um leitor humano.** Os ids 23, 38 e 50 têm no título um termo típico de outra categoria ("inflação", "juros elevados", "déficit"), e é natural que o modelo siga essa pista. O id 38, por exemplo, é de comércio exterior mas fala de juros e de investimento.
- **Erros que parecem falha do modelo.** Os ids 48 ("Produção industrial recua…", previsto como Inflação) e 43 ("IBC-Br indica expansão da atividade econômica", previsto como Política Monetária) são claramente de Atividade Econômica e não trazem termos de outra categoria.

### 6. Previsões para as 13 notícias sem categoria

As previsões estão em `previsoes.csv`, com as colunas `id` e `categoria_prevista`.

| id | título | categoria prevista |
|---|---|---|
| 4 | Vendas no varejo avançam 0,7% em julho com impulso do comércio de supermercados | Atividade Econômica |
| 16 | Juros futuros sobem após fala de dirigente do Banco Central | Política Monetária |
| 22 | Dólar fecha acima de R$ 5,50 com aversão a risco no exterior | Setor Externo e Câmbio |
| 27 | Tesouro capta R$ 31 bilhões em leilão de títulos públicos com alta nas taxas | Contas Públicas |
| 29 | Número de trabalhadores por aplicativo passa de 1,7 milhão, aponta IBGE | Mercado de Trabalho |
| 31 | Confiança do comércio cai pelo segundo mês seguido, aponta sondagem | Inflação |
| 33 | Taxa de desocupação cai para 6,6% no trimestre encerrado em abril | Mercado de Trabalho |
| 37 | Fed mantém juros nos EUA e Copom avalia impacto sobre a política monetária brasileira | Política Monetária |
| 41 | INCC-M sobe 0,62% e custo da construção reflete reajuste da mão de obra | Inflação |
| 42 | IPA agropecuário recua e reduz pressão sobre os preços ao consumidor | Inflação |
| 47 | Nota curta | Setor Externo e Câmbio ⚠️ não confiável |
| 60 | Dívida bruta do governo geral sobe para 78,1% do PIB | Contas Públicas |
| 61 | Banco Central faz leilão de linha de US$ 2 bilhões para conter volatilidade do câmbio | Setor Externo e Câmbio |

**O que achei e o quanto confio.**

Pelo título, 11 das 13 previsões parecem coerentes. A dúvida é o **id 31** ("Confiança do comércio cai…"), previsto como Inflação, quando eu esperaria Atividade Econômica; e o **id 47**, que não é confiável (ver abaixo). As previsões também são coerentes com a busca da Etapa 3: o id 22 (dólar) aparece no top 3 da consulta sobre dólar e exportações e foi previsto como Setor Externo e Câmbio, e o id 60 (dívida bruta), que trata de endividamento, foi previsto como Contas Públicas.

Quanto à confiança, o melhor guia é o F1 macro da validação aninhada (0,78 ± 0,12): espero acertar o tema de cerca de três em cada quatro notícias novas, com uma incerteza grande por causa da amostra pequena. Como os erros do conjunto rotulado se concentram em Atividade Econômica e Setor Externo e Câmbio, as previsões nessas categorias (ids 4, 22 e 61) merecem um segundo olhar, mesmo parecendo coerentes pelo título.

Pontos de cautela, independentes do resultado:

- **Id 47 (`Dólar.`):** o texto tem uma palavra só (o script o sinaliza para revisão manual). A previsão para ele não tem base suficiente e não deve ser tomada como resultado.
- **Sem medida de confiança por notícia.** O script reporta o desempenho médio do método, mas não a probabilidade de cada previsão individual. Uma notícia prevista corretamente e uma prevista por sorte aparecem iguais em `previsoes.csv`.
- **Amostra pequena.** Com 48 notícias, o F1 de um novo conjunto pode ficar bem diferente do estimado aqui.

### 7. Bônus: embeddings como outra representação do texto

Como a Etapa 2 já gera vetores para as 61 notícias, testei esses vetores como entrada de dois classificadores (regressão logística e SVM linear), com a **mesma validação cruzada** do TF-IDF (4 partes × 10 repetições), para os números serem comparáveis. São 4 modelos × 3 tamanhos × 2 classificadores = 24 combinações. A classificação oficial continua sendo o TF-IDF.

Referência: TF-IDF com F1 macro de 0,783 (validação aninhada).

As 8 melhores das 24 combinações (a tabela completa está em `data/processed/resultados_classificacao_embeddings.csv`):

| modelo | max_seq_length | classificador | f1_macro | desvio |
|---|---|---|---|---|
| mpnet | 128 | SVM linear | 0,878 | 0,082 |
| mpnet | 256 | SVM linear | 0,873 | 0,08 |
| mpnet | 512 | SVM linear | 0,873 | 0,08 |
| minilm | 128 | SVM linear | 0,851 | 0,088 |
| minilm | 256 | SVM linear | 0,848 | 0,086 |
| minilm | 512 | SVM linear | 0,848 | 0,086 |
| e5-base | 256 | SVM linear | 0,847 | 0,125 |
| e5-base | 512 | SVM linear | 0,847 | 0,125 |

**Comparação com o TF-IDF.** Todas as 24 combinações com embeddings (F1 macro de 0,814 a 0,878) ficaram acima do TF-IDF (0,783). A melhor, `mpnet` com 128 tokens e SVM linear (**0,878 ± 0,082**), foi a combinação escolhida pelo script (`embedding_escolhido.csv`) e fica 0,095 acima do TF-IDF.

Esse resultado indica que os embeddings tendem a representar melhor o tema das notícias, mas a comparação precisa de cautela:

- **A comparação não é justa.** O 0,783 do TF-IDF vem de uma validação aninhada, em que a escolha do modelo é feita dentro de cada parte. Já o 0,878 é o máximo de 24 resultados avaliados nas mesmas 48 notícias, então tende a ser otimista. Mesmo assim, o pior dos 24 (0,814) está acima do TF-IDF, o que sugere uma vantagem real, mas pequena (cerca de 0,03 a 0,09).
- **Os 24 resultados não são 24 confirmações independentes.** Eles usam os mesmos textos e as mesmas partições, e os tamanhos 256 e 512 são idênticos entre si.
- **A diferença é comparável ao desvio** (0,08 a 0,14), então com 48 notícias não dá para afirmar que um método seja superior.

**Cuidados com a leitura.** A combinação com maior F1 é escolhida entre 24 resultados avaliados nas mesmas 48 notícias, então ela é um pouco otimista. Quando a diferença para as vizinhas é menor que o desvio padrão, trato os resultados como empate: a ordem da tabela não é evidência de que um modelo seja de fato melhor.

---

## Avaliação crítica

### O que funcionou

- **Limpeza verificável.** A função de limpeza resolveu todos os formatos de cabeçalho, rodapé e entidades HTML presentes nas 63 notícias, e a conferência automática (`assert`) garante que nada ficou para trás.
- **Busca por significado.** A busca recuperou notícias do tema certo mesmo sem coincidência de palavras (por exemplo, "custo de vida" encontrou duas notícias de inflação), e na consulta sobre déficit e endividamento os três resultados foram relevantes.
- **Avaliação sem autoengano.** A validação cruzada aninhada, estratificada e repetida, o baseline e o TF-IDF dentro do `Pipeline` evitam que a escolha do modelo infle o resultado.

- **Classificação acima do acaso.** O TF-IDF atingiu F1 macro de 0,78 ± 0,12, contra 0,14 ± 0,11 do baseline.

### O que não funcionou bem

- **Notícias diretamente relacionadas ficam de fora.** Na consulta sobre dólar e exportações, as notícias que falam explicitamente de exportações (ids 18 e 45) não entraram no top 3; o mesmo ocorreu com a de capacidade instalada da indústria (id 59) e com a de dívida bruta (id 60) nas consultas correspondentes.
- **Temas vizinhos.** Em "queda da atividade industrial", uma notícia sobre subutilização da força de trabalho (id 28) entrou no top 3, ocupando o lugar de notícias mais próximas da consulta.
- **Texto curto (id 47).** Um texto de uma palavra não permite uma previsão confiável de categoria e, numa execução preliminar da busca com outro modelo, chegou ao 1º lugar por coincidência de palavra. Com o modelo escolhido isso não ocorreu, mas o risco permanece.
- **Scores sem limiar de corte.** Os scores da busca variam de 0,53 a 0,83 conforme a consulta, e um resultado irrelevante de uma consulta (0,567) pode ter score maior que resultados relevantes de outra (0,535 e 0,566), então não é possível definir um limiar único de relevância.
- **Escolha do modelo com pouca evidência.** São muitas configurações avaliadas em poucas notícias, de modo que a configuração vencedora é otimista e as diferenças pequenas entre modelos não são conclusivas.

### O que eu melhoraria com mais tempo

1. **Mais dados rotulados.** É a melhoria de maior impacto: com apenas 48 notícias, o desempenho esperado em dados novos é incerto.
2. **Avaliação da busca com gabarito.** Definir antes, para um conjunto maior de consultas, quais notícias são relevantes e medir precisão@3, em vez da leitura qualitativa de 12 resultados.
3. **Busca híbrida.** Combinar embeddings com busca por palavras (BM25) para tratar melhor consultas com dois conceitos, e ignorar ou sinalizar textos muito curtos.
4. **Probabilidades nas previsões.** Usar um classificador com probabilidades calibradas para indicar, notícia por notícia, o quanto confiar, e encaminhar as incertas para revisão manual.
5. **Intervalos de confiança.** Reportar o desempenho com bootstrap em vez de só média e desvio padrão da validação cruzada.
6. **Limpeza mais robusta.** Trocar as expressões regulares por um parser HTML (BeautifulSoup) com regras por fonte, para funcionar em formatos novos.
