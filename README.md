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

O script `source/embeddings.py` transforma cada notícia em um vetor numérico (embedding) com a biblioteca `sentence-transformers`. Como não há um critério óbvio para escolher o modelo, esta etapa foi tratada como um pequeno experimento: levantar hipóteses, gerar vários embeddings e decidir só depois, com os resultados da busca (Etapa 3) e da classificação com embeddings (bônus da Etapa 4).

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

- **Esta etapa não diz qual embedding é melhor.** Um embedding só é bom ou ruim para uma tarefa, e por isso a avaliação fica para a busca (Etapa 3) e para a classificação com embeddings (bônus da Etapa 4).
- **Prefixo dos E5:** `query: ` foi usado em todos os textos. Usar `passage: ` nas notícias seria outra variação, que não foi testada.
- **Quatro modelos:** é um recorte pequeno dos modelos disponíveis, escolhido para ter um desenho simples e rodar em qualquer máquina.

O embedding escolhido será definido com base na métrica da Etapa 4.


## Classificação de temas

O script `source/classificacao.py` prevê a categoria das 13 notícias sem tema a partir do texto, representado com TF-IDF e treinado nas 48 notícias com categoria. Para rodar, use `python source/classificacao.py` na raiz do projeto, depois da engenharia de atributos. O bônus com embeddings só roda se `source/embeddings.py` já tiver sido executado; sem ele, o script avisa e segue normalmente. Requer `scikit-learn` 1.10 ou superior.

Saídas:

- `previsoes.csv`: `id` e `categoria_prevista` das 13 notícias sem categoria;
- `matriz_confusao.png`: erros e acertos de cada categoria na validação;
- `data/processed/resultados_classificacao_embeddings.csv` e `embedding_escolhido.csv`: resultados do bônus.

### Abordagem

A entrada é `texto_modelo` (título + texto limpo). O TF-IDF dá mais peso a termos frequentes em uma notícia e raros no conjunto, o que ajuda a diferenciar os temas. Como não há um modelo óbvio para 48 textos, foram testadas 8 combinações de representação e classificador, e o código escolhe a melhor dentro da validação.

| Representação (TF-IDF) | Classificadores |
|---|---|
| Palavras e pares de palavras, sem stopwords | Regressão logística (`alpha` 1 e 0,1) |
| Sequências de 3 a 5 letras | SVM linear |
| | Complement Naive Bayes |

- **Hipótese dos classificadores:** modelos lineares costumam funcionar bem com poucos exemplos e muitos atributos, e o Complement NB foi desenhado para classificação de texto.
- **Hipótese das letras:** sequências de letras captam variações da mesma palavra (como "inflação" e "inflacionário"), o que pode ajudar quando há poucos exemplos.

### Validação e métricas

- **Validação cruzada estratificada, 4 partes repetidas 10 vezes.** São só 48 notícias (8 por tema), então cada parte de teste tem 12 notícias e um único sorteio mudaria muito o resultado. A repetição estabiliza a média, e "estratificada" mantém os temas na mesma proporção em todas as partes.
- **Validação aninhada.** A escolha da melhor combinação é feita só com os dados de treino de cada parte, e a parte de teste nunca participa dela. Escolher o modelo e medi-lo nos mesmos dados daria um número otimista.
- **Sem vazamento.** O TF-IDF fica dentro de um pipeline e é ajustado só com o treino de cada parte.
- **Métrica principal: F1 macro**, a média do F1 de cada tema com o mesmo peso, o que evita que um tema bem previsto esconda outro mal previsto. Também são mostrados a acurácia, a precisão e o recall por tema.
- **Baseline:** um palpite aleatório, para saber o que significa "melhor que nada".

### Resultados

| Modelo | F1 macro |
|---|---|
| TF-IDF (validação aninhada) | 0,79 ± 0,12 |
| Baseline aleatório | 0,12 ± 0,09 |

O desvio é entre as 40 partes de teste, cada uma com 12 notícias, e por isso é alto: o resultado real fica em uma faixa larga em torno de 0,79. O modelo escolhido para as previsões foi o **Complement NB com TF-IDF de letras (3 a 5)**.

A matriz de confusão e o relatório por tema vêm de uma única divisão em 4 partes: acurácia de 0,81 (39 acertos em 48) e F1 macro de 0,81, coerentes com a média de 0,79.

| Tema | Precisão | Recall | F1 |
|---|---|---|---|
| Atividade Econômica | 0,71 | 0,62 | 0,67 |
| Contas Públicas | 0,70 | 0,88 | 0,78 |
| Inflação | 0,80 | 1,00 | 0,89 |
| Mercado de Trabalho | 1,00 | 0,88 | 0,93 |
| Política Monetária | 0,78 | 0,88 | 0,82 |
| Setor Externo e Câmbio | 1,00 | 0,62 | 0,77 |

![Matriz de confusão](matriz_confusao.png)

### Onde o modelo erra

Foram 9 erros em 48 notícias:

| id | Título | Tema real | Previsto |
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

- **Atividade Econômica e Setor Externo e Câmbio** têm o menor recall (0,62), com 3 erros cada. Atividade Econômica já aparecia misturada com outros temas na EDA, e o resultado confirma essa dificuldade.
- **Inflação e Contas Públicas** recebem notícias de outros temas (precisão de 0,80 e 0,70).
- **Hipótese para os erros:** o termo mais forte do título parece pesar mais que o assunto principal. É o caso de "inflação" (id 23) e "déficit" (id 50). Essa é uma leitura dos títulos, não um teste.

### Previsões e confiança

| id | Título | Categoria prevista |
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
| 47 | Nota curta | Setor Externo e Câmbio |
| 60 | Dívida bruta do governo geral sobe para 78,1% do PIB | Contas Públicas |
| 61 | Banco Central faz leilão de linha de US$ 2 bilhões para conter volatilidade do câmbio | Setor Externo e Câmbio |

A confiança é **moderada**. Pela validação, o esperado é acertar cerca de 8 em cada 10 notícias, ou seja, 2 a 3 erros entre as 13, com uma margem de incerteza grande por causa do tamanho da base. O Complement NB não fornece probabilidades confiáveis, então não há uma nota de confiança por notícia.

- **id 47:** o texto tem uma única palavra ("Dólar.") e não há conteúdo para classificar. A previsão não tem base, e o código sinaliza textos com menos de 10 palavras para revisão manual.
- **id 31:** a previsão (Inflação) parece duvidosa. Uma sondagem de confiança do comércio parece mais próxima de Atividade Econômica.
- **As outras 11:** os temas previstos combinam com os títulos. Esta é uma leitura minha, e não um rótulo verdadeiro.

Por isso, as previsões servem como uma primeira triagem, e o ideal é revisar as notícias 31 e 47 antes de usá-las.

### Bônus: embeddings como outra forma de representar o texto

Como bônus do desafio, os 12 embeddings da Etapa 2 (4 modelos × 3 tamanhos) foram usados como atributos de uma regressão logística e de um SVM linear, com a mesma validação de 4 partes × 10 repetições do TF-IDF. Essa comparação **não é aninhada**: a melhor entre 24 combinações tende a ser otimista.

| Modelo | `max_seq_length` | Reg. logística | SVM linear |
|---|---|---|---|
| mpnet | 128 | 0,870 ± 0,08 | 0,862 ± 0,09 |
| mpnet | 256 | 0,866 ± 0,09 | 0,862 ± 0,09 |
| mpnet | 512 | 0,866 ± 0,09 | 0,862 ± 0,09 |
| minilm | 128 | 0,831 ± 0,10 | 0,849 ± 0,10 |
| minilm | 256 | 0,829 ± 0,10 | 0,847 ± 0,10 |
| minilm | 512 | 0,829 ± 0,10 | 0,847 ± 0,10 |
| e5-base | 128 | 0,835 ± 0,14 | 0,844 ± 0,13 |
| e5-base | 256 | 0,835 ± 0,14 | 0,847 ± 0,12 |
| e5-base | 512 | 0,835 ± 0,14 | 0,847 ± 0,12 |
| e5-small | 128 | 0,815 ± 0,12 | 0,832 ± 0,14 |
| e5-small | 256 | 0,813 ± 0,13 | 0,831 ± 0,14 |
| e5-small | 512 | 0,813 ± 0,13 | 0,831 ± 0,14 |

- **256 e 512 deram resultados idênticos** nos 8 pares (4 modelos × 2 classificadores). Isso indica que nenhum texto passa de 256 tokens, o que pode ser conferido na coluna `cortadas` do `resumo_embeddings.csv`. O 128 muda o resultado em 6 dos 8 casos, por no máximo 0,004, em qualquer direção, e isso indica que cortar o final dos textos quase não altera a classificação. A hipótese é que o título e o início da notícia já carregam o tema.
- **H1, tamanho:** os modelos maiores ficaram na frente, por pouco: mpnet contra MiniLM (0,866 contra 0,847) e e5-base contra e5-small (0,847 contra 0,831), sempre no melhor classificador com 256. O sentido é o previsto, mas a diferença de cerca de 0,02 é bem menor que o desvio (0,09 a 0,14).
- **H2, família:** os modelos paraphrase ficaram ligeiramente acima dos E5 nos dois pares de mesmo tamanho (MiniLM contra e5-small, mpnet contra e5-base), por 0,016 a 0,019. Uma explicação possível é o treino para reconhecer frases com o mesmo sentido, mas esta base não permite testá-la.
- **H3, custo:** o ganho de um modelo maior é pequeno diante do ruído, e o mpnet tem mais que o dobro do tamanho do MiniLM (278 mi contra 118 mi de parâmetros).

**Embedding escolhido.** A regra do código é ficar com o maior F1 macro médio, e ela escolhe o **`paraphrase-multilingual-mpnet-base-v2` com `max_seq_length` 128 e regressão logística** (0,870 ± 0,08). Três ressalvas:

- A diferença para o mesmo modelo com 256 (0,866) é de 0,004 e está no ruído.
- O mpnet ficou na frente do MiniLM por cerca de 0,02, também no ruído, e se o peso do modelo importar, o MiniLM (0,847) é uma alternativa defensável.
- Os resultados de todos os embeddings ficam entre 0,81 e 0,87, acima dos 0,79 do TF-IDF, mas essa comparação favorece os embeddings (não é aninhada e há 24 combinações). Eles provavelmente ajudam, mas não está comprovado.

As previsões do `previsoes.csv` continuam vindo do TF-IDF, como pede o desafio, e o embedding escolhido é o que segue para a busca.

### Limitações

- **Poucos dados:** 48 notícias de treino e 12 em cada parte de teste, então todos os números têm uma margem de incerteza grande.
- **Escolhas feitas olhando os dados:** a lista de stopwords e os candidatos foram definidos depois de testes nos mesmos dados, o que pode deixar o F1 do TF-IDF um pouco otimista.
- **Sem rótulo verdadeiro** para as 13 notícias: a leitura dos títulos não é uma métrica.
- **Com mais tempo:** rotular mais notícias (principalmente de Atividade Econômica), testar `passage: ` nos modelos E5 e revisar as previsões de tema ambíguo antes de usá-las.
