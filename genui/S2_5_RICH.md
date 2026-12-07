# S2.5: dados ricos (parcial, 07 dez 2026)

Caminhos relativos a `genui/`. Os dados ficam em `data/runs/rich_v2/` e no dataset privado `Lucasllfs/inkling-ui-data` (pasta `rich/`); as respostas brutas do Firecrawl não sobem.

## Estado

| Item | Estado |
|---|---|
| 0. Diagnóstico | feito |
| 1. Dados reais | feito: 1.538 cenários de treino |
| 2. Enriquecimento | feito: 2.748 de 2.884 elegíveis |
| 3. Exemplos de design | feito: 55 UIs escolhidas pelo Lucas; `prompt/teacher_prompt_v2.txt` |
| 4. A/B v1 × v2 | números prontos; pares às cegas (v1 × v2 sem tools declaradas) à espera do Lucas |
| 5. Juiz visual | código e rubrica prontos (`data/judge.py`, `prompt/judge_rubric.txt`), não rodado |
| 6. Eval real | feito: `eval/real/items.jsonl` |
| 7. Run cheio | rodando desde 07 dez 01:37 BRT (ok do Lucas dado antes de ele ver os pares) |

## Antes e depois

Respostas do SFT v0 (`data/results/rich_v2/diagnosis_before.json`, 5.141 respostas de UI): mediana de 28 linhas, 985 tokens e 12 componentes distintos; 17,21% dos contextos têm imagem; 3,56% das respostas usam imagem (20,68% quando há imagem). O "depois" das respostas sai com o run cheio.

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

Para o S3: 5 das 16 reprovações do v2 `low` são o marcador de vazamento `actually ` dentro de frases normais (falso positivo). O filtro não foi alterado.

## Run cheio

A primeira tentativa (`6b162fb05f905d980063fa2b`, 01:01 BRT) foi cancelada: o template do Inkling escreve as tools antes do system prompt e 924 cenários têm tools únicas, então o cache de prefixo acertava 5% (`vllm.log`) e o ritmo (345 respostas em cerca de 26 min) daria pouco mais de uma resposta por cenário em 8 h.

Correção: o pedido de geração não declara as tools; a chamada e o resultado continuam no histórico. Validada nos 40 cenários do A/B antes de seguir (regra, escrita antes: manter só com 24 ou mais aprovadas). `data/results/rich_v2/ab_summary_notools.json`:

| v2 low | com tools declaradas | sem |
|---|---|---|
| aprovadas nos filtros | 24/40 | 27/40 |
| chamou a tool de novo | 5 | 0 |
| usa imagem quando há (aprovadas) | 6/18 | 9/19 |
| componentes distintos por resposta | 12,1 | 12,6 |
| itens do resultado mostrados | 48% | 40% |
| cobertura de fatos | 0,91 | 0,88 |

Cache de prefixo passou a 94,5%. O ritmo segue limitado pelo prompt de 37 mil tokens (geração média de cerca de 400 tokens/s nos primeiros minutos), então o N=4 não deve completar; uma passada por índice de amostra garante que todos os cenários recebem a primeira antes de qualquer um receber a segunda.

- `train/sampling/s25_full.json`: 4.277 cenários (reais e enriquecidos, menos os exemplos do v2), `teacher_v2`, `low`, até N=4, seed 41.
- HF Jobs `6b1637fbdccc34da945c862e`, RTX PRO 6000, timeout de 435 min (somado à tentativa cancelada, fica dentro das 8 h); saída em `hf://buckets/Lucasllfs/genui-runs/s25_full/full_teacher_v2_low.jsonl`.
- No arquivo, `tools_declared: false` marca as respostas sem tools; as cerca de 380 sem esse campo são da primeira tentativa, com tools.
- Antes do primeiro lançamento: 38 cenários de `open_page` com `id` repetido foram renomeados (o conteúdo não mudou; `make_pages.py` corrigido), e o gerador passou a escapar U+2028 e afins.

Para o S2: o baseline `teacher_v2` no eval, com as tools declaradas como nos outros baselines, vai ter o mesmo cache quase sem acerto; conte com um run bem mais lento que o do `teacher`.

## Ressalvas

- Os termos do Firecrawl não dizem nada específico sobre redistribuir resultados num dataset público; decidir antes de publicar. Trechos e imagens são das fontes.
- Hotéis reais são resultados de busca, não disponibilidade (`live_availability: false`).
- As imagens de busca vêm numa lista separada, quase sem ligação com os resultados.

## Custos

Ver `COSTS.md`.
