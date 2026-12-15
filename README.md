## Análise da qualidade dos dados

O notebook `data_quality.ipynb` faz a primeira inspeção de `data/raw/noticias_brutas.json`. Ele não altera o conteúdo das notícias: apenas verifica a qualidade e separa os dados.

| Verificação | Resultado |
|---|---|
| Dimensão | 63 notícias e 6 colunas (`id`, `titulo`, `texto`, `categoria`, `data`, `fonte`) |
| Tipos | `id` é inteiro; as demais colunas são texto |
| Linhas duplicadas | Nenhuma linha idêntica |
| Identificador | 63 `id` únicos |
| Títulos | 61 distintos, ou seja, há repetições |
| Valores ausentes | Apenas em `categoria` (13 notícias) |
| Categorias | 6 temas, em 50 notícias rotuladas |
| Datas | 54 distintas |
| Fontes | 7 valores distintos |

As categorias ausentes não foram imputadas nem descartadas, pois o objetivo é prevê-las.

### Saídas

Os dados são separados conforme a presença de categoria e salvos em `data/processed/`:

- `df_labeled.csv`: 50 notícias com categoria
- `df_unlabeled.csv`: 13 notícias sem categoria

## Análise exploratória

O notebook `EDA.ipynb` explora principalmente as 50 notícias com categoria e faz uma checagem de qualidade das 13 sem categoria. A limpeza usada nele é provisória; a definitiva fica no pré-processamento.

### Problemas no texto bruto

| Problema | Rotuladas (50) | Sem categoria (13) |
|---|---|---|
| Tags HTML | 50 | 13 |
| Espaços repetidos | 50 | 13 |
| Entidades HTML | 43 | 11 |
| "Fonte:" no texto | 22 | 8 |
| Rodapé e chamadas | 16 | 6 |
| Blocos `<script>` | 10 | 1 |
| Comentários HTML | 9 | 3 |

### Principais achados

- **Duplicatas:** há dois títulos repetidos, ambos entre as rotuladas. A leitura dos textos confirmou que trazem a mesma informação (ids 9/52 e 32/55), e as cópias 52 e 32 são removidas depois.
- **Categorias:** são equilibradas. Sem as duplicatas, ficam 48 notícias, 8 por categoria.
- **Tamanho:** os títulos têm de 7 a 16 palavras e, após a limpeza provisória, os textos rotulados têm de 45 a 75 (média de 60).
- **Datas:** as rotuladas vão de março a novembro de 2024, com distribuição irregular (mais concentradas em junho e outubro).
- **Texto sem conteúdo:** o id 47 contém apenas "Dólar." e tem fonte "Desconhecida". Foi mantido, pois o desafio pede previsão para todas as notícias sem categoria, mas essa previsão não é confiável.

### Relação com a categoria

- **Palavras no título:** não há evidência de diferença entre as médias das categorias (ANOVA, p ≈ 0,66). Com 8 ou 9 notícias por grupo, o teste tem pouco poder.
- **Palavras no texto:** Política Monetária e Inflação têm textos um pouco maiores e Atividade Econômica, menores, mas as distribuições se sobrepõem.
- **Data e fonte:** não mostraram associação clara com o tema.

### O que o texto indica (TF-IDF)

As palavras de maior peso são coerentes com os temas, como "selic" em Política Monetária, "ipca" em Inflação e "exportações" em Setor Externo. Na projeção em duas dimensões (PCA), Política Monetária e Inflação aparecem mais separadas, enquanto Atividade Econômica e Mercado de Trabalho se misturam. Os dois eixos explicam só 7% da variância, então essa visão é parcial.

**Conclusão:** o sinal para a classificação deve estar no conteúdo do texto, e não em título (tamanho), data ou fonte.

## Pré-processamento e limpeza do texto

O notebook `preprocessing.ipynb` remove as duplicatas e aplica a mesma limpeza às notícias com e sem categoria, usando a função `limpar_texto` (`source/limpeza.py`).

### Duplicatas

Os ids 32 e 52, republicações das notícias 55 e 9, são removidos. A exclusão é feita só entre as rotuladas, onde estão os títulos repetidos.

### Etapas da limpeza, na ordem

1. Remove blocos `<script>`, `<style>` e comentários HTML, incluindo o conteúdo.
2. Remove as demais tags e converte entidades HTML em caracteres (ex.: `&ccedil;` vira "ç").
3. Corta os rodapés ("Leia também", newsletter, avisos de direitos, "Publicidade", "Fonte:") e o que vem depois deles.
4. Normaliza os espaços e remove os que sobram antes da pontuação.
5. Remove cabeçalhos com data e autoria no início do texto.

Acentos, maiúsculas, pontuação e números foram preservados, pois carregam informação para os modelos. A remoção de stopwords, quando usada, fica na etapa de modelagem.

### Saídas

Em `data/processed/`, com o texto tratado na coluna `texto_limpo`:

- `train_limpo.csv`: 48 notícias com categoria
- `unlabeled_limpo.csv`: 13 notícias sem categoria

### Limitação

As regras de rodapé e cabeçalho foram escritas para os padrões encontrados nesta base. Em textos de outras fontes, precisam ser revistas: o corte de rodapé, por exemplo, removeria um trecho legítimo que usasse a palavra "Publicidade".

## Engenharia de atributos

O notebook `feature_eng.ipynb` parte dos dados limpos e cria duas variáveis, da mesma forma para as notícias com e sem categoria:

| Variável | Construção | Uso |
|---|---|---|
| `texto_modelo` | `titulo` + ". " + `texto_limpo` | Entrada da classificação, pois o título costuma resumir o tema |
| `n_palavras` | Número de palavras de `texto_limpo` | Identificar textos muito curtos |

`fonte` e `data` não são usadas: não mostraram associação clara com a categoria na análise exploratória, e o desafio pede a classificação a partir do texto. `n_palavras` também não entra no modelo, já que em um teste à parte piorou o F1 macro.

### Saídas

Em `data/processed/`:

- `train_features.csv`: 48 notícias com categoria
- `unlabeled_features.csv`: 13 notícias sem categoria

## Geração de embeddings

O script `source/embeddings.py` transforma cada notícia em um vetor numérico (embedding) com a biblioteca `sentence-transformers`. Como não há um critério óbvio para escolher o modelo, esta etapa foi tratada como um pequeno experimento: levantar hipóteses, gerar vários embeddings e decidir só depois, com os resultados da busca (Etapa 3) e da classificação (Etapa 4).

Para gerar tudo, rode `python source/embeddings.py` na raiz do projeto.

### Entrada e saídas

- **Entrada:** as 61 notícias de `train_limpo.csv` (48 com categoria) e `unlabeled_limpo.csv` (13 sem categoria). Cada notícia vira um texto único, título + texto limpo, como na engenharia de atributos, pois o título costuma resumir o tema.
- **Saídas** em `data/processed/`:
  - `embeddings_{modelo}_{tamanho}.npy`: um arquivo por combinação, com os vetores na mesma ordem de `corpus.csv`;
  - `corpus.csv`: as notícias na ordem dos vetores;
  - `resumo_embeddings.csv`: dimensão do vetor, tamanho dos textos em tokens, quantos foram cortados e tempo de cada combinação.

### O que o desafio permite

O desafio exige `sentence-transformers` e que o projeto rode na máquina de quem avalia, sem API paga nem chave de acesso. Por isso, só entraram modelos abertos e gratuitos, que rodam em CPU. Eles são baixados na primeira execução (cerca de 3 GB no total, então é preciso ter internet). Embeddings de serviços comerciais, que exigem chave, ficaram de fora.

### Hipóteses e modelos testados

Os quatro modelos são multilíngues, pois os textos estão em português. Eles formam um desenho 2×2, para que cada comparação isole um fator: a família do modelo e o tamanho.

| Modelo | Família | Tamanho (parâmetros, aprox.) | Prefixo | Papel no teste |
|---|---|---|---|---|
| `paraphrase-multilingual-MiniLM-L12-v2` | paraphrase | 118 mi | nenhum | ponto de partida, leve |
| `paraphrase-multilingual-mpnet-base-v2` | paraphrase | 278 mi | nenhum | mesma família, modelo maior |
| `multilingual-e5-small` | E5 | 118 mi | `query: ` | outra família, mesmo tamanho do MiniLM |
| `multilingual-e5-base` | E5 | 278 mi | `query: ` | E5 maior |

- **H1, tamanho:** um modelo maior capta mais nuances e deveria separar melhor temas parecidos. Na EDA, Atividade Econômica e Mercado de Trabalho se misturavam, e esse é o tipo de caso em que um modelo maior pode ajudar. Compara-se MiniLM com mpnet e e5-small com e5-base.
- **H2, família:** os modelos paraphrase foram treinados para reconhecer frases com o mesmo sentido, o que combina com comparar uma consulta curta a uma notícia. Os E5 foram treinados para recuperar documentos e esperam prefixos (`query: ` e `passage: `). As duas ideias são plausíveis e não há hipótese forte sobre qual vence. Compara-se MiniLM com e5-small e mpnet com e5-base.
- **H3, custo:** com apenas 61 textos, a diferença entre os modelos deve ser pequena, e o ganho de um modelo maior precisa compensar o download e o tempo.

O `multilingual-e5-large` (cerca de 2 GB) ficou de fora: seria o mais pesado de baixar e rodar, e o ganho em uma base tão pequena dificilmente justificaria o custo.

### Tamanho máximo do texto (`max_seq_length`)

Os modelos só leem os primeiros tokens (pedaços de palavra) de cada texto, e o que passa do limite é cortado.

| `max_seq_length` | Por que testar | Hipótese |
|---|---|---|
| 128 | Valor padrão dos modelos paraphrase | Corta os textos mais longos. Na primeira versão do script, esse padrão cortava o maior texto |
| 256 | Valor adotado inicialmente | Suficiente: os textos têm de 45 a 75 palavras e os títulos de 7 a 16 (EDA), e em português uma palavra costuma virar mais de um token |
| 512 | Em torno do limite máximo dessas arquiteturas | Igual a 256, pois serve para confirmar que nada além de 256 se perde |

A hipótese é verificada no `resumo_embeddings.csv`: `max_tokens` mostra o maior texto em tokens e `cortadas` mostra quantas notícias passam do limite. Se 256 e 512 derem o mesmo resultado, o menor é preferível, por ser mais rápido.

### Limitações

- **Esta etapa não diz qual embedding é melhor.** Um embedding só é bom ou ruim para uma tarefa, e por isso a avaliação fica para a busca (Etapa 3) e para a classificação (Etapa 4).
- **Prefixo dos E5:** `query: ` foi usado em todos os textos. Usar `passage: ` nas notícias seria outra variação, que não foi testada.
- **Quatro modelos:** é um recorte pequeno dos modelos disponíveis, escolhido para ter um desenho simples e rodar em qualquer máquina.

O modelo escolhido para a busca será definido na seção da Etapa 3, depois de comparar todas as combinações.
