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
