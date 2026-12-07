# S2.5: dados ricos (07 dez 2026)

Caminhos relativos a `genui/`. Os dados ficam em `data/runs/rich_v2/` e no dataset privado `Lucasllfs/inkling-ui-data` (pasta `rich/`); as respostas brutas do Firecrawl não sobem.

## Estado

| Item | Estado |
|---|---|
| 0. Diagnóstico | feito |
| 1. Dados reais | feito: 1.538 cenários de treino |
| 2. Enriquecimento | feito: 2.748 de 2.884 elegíveis |
| 3. Exemplos de design | feito: 55 UIs escolhidas pelo Lucas; `prompt/teacher_prompt_v2.txt` |
| 4. A/B v1 × v2 | feito; nos pares às cegas o Lucas preferiu o v2 em 13 de 19 |
| 5. Juiz visual | validado e **não usado**: concordância igual ao acaso nos 50 casos |
| 6. Eval real | feito: `eval/real/items.jsonl` |
| 7. Run cheio | feito: 17.108 respostas (N=4 nos 4.277 cenários), 13.208 aprovadas |

## Antes e depois

Antes: respostas de UI do SFT v0 que têm resultado de tool (3.247, `data/results/rich_v2/diagnosis_before_tool_only.json`). Depois: a primeira resposta aprovada de cada cenário do run cheio (3.861, `diagnosis_after.json`). Os dois conjuntos diferem nos dados, na mistura de famílias e no prompt ao mesmo tempo, então a tabela não isola o efeito do v2.

| | antes | depois |
|---|---|---|
| linhas (mediana) | 27 | 29 |
| tokens (mediana) | 975 | 1.101 |
| componentes distintos (mediana) | 12 | 13 |
| contextos com imagem | 27,3% | 61,1% |
| respostas que usam imagem | 5,6% | 12,9% |
| usa imagem quando o contexto tem | 20,7% | 21,1% |

A última linha quase não mudou no agregado, e o agregado esconde movimentos opostos. Parte das respostas que usam imagem, por família (denominador: todas as respostas da família):

| família | antes | depois |
|---|---|---|
| hotel_search | 27,5% | 92,0% |
| product_search | 25,1% | 71,1% |
| local_places | 13,8% | 53,3% |
| news_feed | 11,1% | **5,2% (piorou)** |
| web_search | 0,5% | 3,0% |

- Nas famílias enriquecidas as imagens são sobretudo avatares, logos e miniaturas de apoio, e as respostas aprovadas as usam em 5,8% dos cenários (`image_use.json`).
- Notícias: cada artigo tem `urlToImage`, mas o único exemplo de notícias dentro do v2 não usa imagem. As escolhas de notícias com imagem passavam do limite de 2.800 tokens por exemplo (`build_teacher_v2.py`).
- Componentes que aparecem em menos de 1% das respostas: 41 antes, 40 depois. Carousel, Accordion e Form continuam praticamente ausentes. TagBlock caiu de 11,7% para 1,4%; ListBlock subiu de 20,8% para 39,5% e Callout de 13,2% para 33,2%.

Cenários (`data/results/rich_v2/scenarios_after.json`):

| | cenários com tool | com imagem | mediana do resultado (caracteres) |
|---|---|---|---|
| antes (cenários do SFT v0) | 4.608 | 24,9% | 1.534 |
| reais, busca | 1.331 | 77,5% | 4.201 |
| reais, página (`open_page`) | 207 | 78,3% | 2.617 |
| enriquecidos | 2.748 | 50,9% | 2.587 |
| **novos, total** | **4.286** | **60,5%** | |

## Dados reais (Firecrawl)

- Consultas: 150 de eval (temas só do eval) e 1.385 de treino, escritas por DeepSeek V4 Flash; depois 40 páginas de eval e 230 de treino.
- Filtros: redes sociais, veículos com paywall, páginas de perfil e de busca de pessoas, PDFs, resultados com e-mail, temas reservados; telefones removidos; imagem só se responder a um HEAD com `image/*`. Excluir domínios na própria busca zerava as notícias e devolvia links de redirecionamento, por isso o filtro é local.
- O que fica: título, URL, trecho curto, data, fonte, URL da imagem; de página, até 2.000 caracteres.
- `required_facts`: escolhidos por DeepSeek V4 Flash e conferidos por código no resultado.

## Eval real (para o S2)

`eval/real/items.jsonl`: 150 itens (notícias 30, web 46 das quais 25 de `open_page`, produtos 28, lugares 23, hotéis 23; 124 en, 26 pt). Só entraram itens com 3 ou mais fatos conferidos. Rodam sem chave:

```
bash genui/eval/run_eval.sh --label <rotulo> --seed 0 --items genui/eval/real/items.jsonl --out-dir genui/eval/runs/<rotulo>/real_seed0
```

Reportar como subconjunto "dados reais", separado do gerador programático. São famílias que o treino também tem, de temas diferentes. Nenhuma URL dos itens aparece nos 1.538 cenários reais de treino (o `build_real_items.py` falha se aparecer; uma miniatura de notícia repetida foi pega assim e removida do treino). Contaminação contra SFT v0 + cenários novos (`data/results/rich_v2/contamination_real_eval.json`): 0 itens sinalizados, 0 exatos, Jaccard máximo de 5-gramas 0,109.

Para o S2: o `teacher_prompt_v2` é o quarto baseline, config `teacher_v2` em `eval/run_eval.py` (os padrões não mudaram). Ainda não rodado.

## Exemplos de design

- Modelo: `deepseek-ai/DeepSeek-V4-Pro-0813`, escolhido num piloto de 6 cenários contra GLM-5.3 e Kimi-K3 (`data/runs/rich_v2/design/pilot*.jsonl`).
- 63 cenários × 3 variantes: 146 de 189 passam no parser e nos filtros; imagem usada em 80 de 141 respostas com imagem disponível. Neste conjunto o marcador de vazamento `actually ` é ignorado (frase comum no texto desse modelo); o filtro de treino não mudou.
- Regras de estilo: `prompt/design_rules.txt`. Escolhas: `data/runs/rich_v2/design/choices.json`.
- `teacher_prompt_v2` = v1 + regras de estilo + 12 das 55 escolhas (orçamento de 20 mil tokens de exemplos; 37,2 mil tokens no total, 51 componentes, 5 exemplos com imagem). Os exemplos foram selecionados por código para variar famílias e componentes, com os dados de tool reduzidos ao que a resposta usa (`data/build_teacher_v2.py`, lista em `prompt/teacher_prompt_v2.meta.json`).

## A/B v1 × v2

40 cenários (20 reais, 16 enriquecidos, 4 sem tool), 1 resposta cada, nenhum usado nos exemplos (`data/results/rich_v2/ab_summary.json`, respostas em `data/runs/rich_v2/ab_out/`).

| | v1 low | v2 low | v1 medium | v2 medium |
|---|---|---|---|---|
| aprovadas nos filtros | 23/40 | 24/40 | 21/40 | 21/40 |
| chamou a tool de novo | 12,5% | 12,5% | 37,5% | 32,5% |
| usa imagem quando há (aprovadas) | 4/17 | 6/18 | 2/13 | 8/15 |
| componentes distintos por resposta | 11,4 | 12,1 | 13,0 | 13,2 |
| itens do resultado mostrados | 42% | 48% | 33% | 49% |
| tokens de saída (mediana) | 1.022 | 1.113 | 878 | 1.246 |

Com esse tamanho, 23 contra 24 aprovadas não separa os prompts; a diferença de riqueza aponta a favor do v2, com amostras pequenas.

Regra de lançamento, escrita antes de ver o v2: usar o v2 num nível de esforço só se ele aprovasse pelo menos tanto quanto o v1 nesse nível; entre os níveis que passam, o que aprova mais, e `low` se a diferença fosse de até 2. Resultado: v2 `low`.

Pares às cegas, julgados pelo Lucas depois do lançamento (v1 com tools × v2 sem tools, só cenários em que os dois passam): v2 13, v1 6 (`data/results/rich_v2/pair_votes.json`). Com 19 pares, essa diferença ainda pode ser sorte (teste de sinal, p ≈ 0,17).

## Run cheio

A primeira tentativa (`6b162fb05f905d980063fa2b`, 01:01 BRT) foi cancelada: o template do Inkling escreve as tools antes do system prompt e 924 cenários têm tools únicas, então o cache de prefixo acertava 5% (`vllm.log`) e o ritmo (345 respostas em cerca de 26 min) daria pouco mais de uma resposta por cenário em 8 h.

Correção: o pedido de geração não declara as tools; a chamada e o resultado continuam no histórico. Validada nos 40 cenários do A/B antes de seguir (regra, escrita antes: manter só com 24 ou mais aprovadas). `data/results/rich_v2/ab_summary_notools.json`:

| v2 low | com tools declaradas | sem |
|---|---|---|
| aprovadas nos filtros | 24/40 | 27/40 |
| tentou chamar a tool de novo | 5 | 2 |
| usa imagem quando há (aprovadas) | 6/18 | 9/19 |
| componentes distintos por resposta | 12,1 | 12,6 |
| itens do resultado mostrados | 48% | 40% |
| cobertura de fatos | 0,91 | 0,88 |

Sem as tools declaradas, a tentativa de chamar de novo volta como resposta **vazia**, não como `tool_calls`. Na primeira versão desta tabela contei só `tool_calls` e escrevi 0; o certo é 2. A decisão usou a contagem de aprovadas, que não muda.

### Resultado

HF Jobs `6b1637fbdccc34da945c862e`, RTX PRO 6000, 5 h 58 min, terminou sozinho. 4.277 cenários (reais e enriquecidos, menos os exemplos do v2), `teacher_v2`, `low`, N=4, seed 41 (`train/sampling/s25_full.json`). 17.108 respostas, nenhum erro de API, 1 cortada por tamanho. O cache de prefixo ficou em 95% e as 4 passadas completaram, acima da estimativa de cerca de 2 feita nos primeiros minutos.

| | reais | enriquecidos | total |
|---|---|---|---|
| respostas aprovadas | 65,2% | 83,9% | 77,2% (13.208) |
| cenários com ao menos uma | 1.271 de 1.533 | 2.590 de 2.744 | 3.861 de 4.277 (90,3%) |

Aprovadas por cenário: 0 em 416, 1 em 254, 2 em 384, 3 em 706, 4 em 2.517 (`full_run_counts.json`).

Reprovadas por um único motivo (3.900 no total, as demais acumulam): fidelidade 718, vazia 624, cobertura 579, marcador de vazamento 548, componente esperado 463, modo errado 378, UI inválida 229, URL 45.

## Juiz visual

Kimi-K3 com `prompt/judge_rubric.txt`, escrita antes de ver os votos. Regra fixada antes de rodar: usar só com 70% ou mais de concordância nos 50 casos de design em que o Lucas escolheu algumas candidatas aprovadas e não todas (`data/results/rich_v2/judge_agreement.json`).

| conjunto | o 1º do juiz é uma escolha do Lucas | acaso |
|---|---|---|
| 50 casos de design (UIs do DeepSeek V4 Pro, não às cegas) | 19 (38%) | 38% |
| 19 pares v1 × v2 (UIs do Inkling, às cegas) | 14 (74%) | 50% |

Reprovou no critério e não é usado. Nos 50 casos, o Lucas escolheu a resposta mais longa 28 vezes e o juiz 18; a rubrica manda desconfiar de resposta longa. Não ajustei a rubrica porque seria ajustá-la nos mesmos votos usados para medir.

## Para o S3

- Cenários: `data/runs/rich_v2/full_inputs/full.jsonl`. Respostas com raciocínio: `full_out/full_teacher_v2_low.jsonl`. Notas dos filtros: `full_out/full.scored.jsonl` (junta por `scenario_id` + `sample_idx`). No dataset privado, em `rich/`.
- `tools_declared: false` marca as respostas sem tools; as 380 sem esse campo são da primeira tentativa, com tools. O formato das linhas de treino é decisão do S3; o alvo foi gerado sem as declarações no pedido.
- Sugestão de desempate entre aprovadas, sem juiz: preferir a que usa imagem quando o dado tem imagem. Pegando a primeira aprovada, 498 de 2.360 cenários com imagem a usam; escolhendo entre as aprovadas, 668 (`image_use.json`).
- O marcador de vazamento `actually ` é frase comum: 521 das 548 reprovações só por vazamento o contêm. O filtro não foi alterado.

## Ressalvas

- Os termos do Firecrawl não dizem nada específico sobre redistribuir resultados num dataset público; decidir antes de publicar. Trechos e imagens são das fontes.
- Hotéis reais são resultados de busca, não disponibilidade (`live_availability: false`).
- As imagens da busca web vêm numa lista separada, quase sem ligação com os resultados.
- Writeup: declarar o `teacher_prompt_v2` e que a geração não declarou as tools.
- Notícias com imagem pioraram (ver Antes e depois). Corrigir pede um v2 com outro exemplo de notícias e nova geração dessa família (346 cenários); não foi feito.

## Custos

Detalhe em `COSTS.md`.

| Plataforma | Uso | Gasto |
|---|---|---|
| Firecrawl | buscas e páginas reais | 4.950 créditos (teto 6.000) |
| Baseten | enriquecimento, fatos, exemplos de design e juiz | US$ 9,14 |
| HF Jobs (RTX PRO 6000, preço de tabela) | A/B e run cheio, 7,08 h | US$ 19,46 |
