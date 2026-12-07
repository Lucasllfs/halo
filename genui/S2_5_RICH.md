# S2.5: dados ricos (parcial, 07 dez 2026)

Caminhos relativos a `genui/`. Os dados ficam em `data/runs/rich_v2/` e no dataset privado `Lucasllfs/inkling-ui-data` (pasta `rich/`); as respostas brutas do Firecrawl não sobem.

## Estado

| Item | Estado |
|---|---|
| 0. Diagnóstico | feito |
| 1. Dados reais | feito: 1.538 cenários de treino |
| 2. Enriquecimento | feito: 2.748 de 2.884 elegíveis |
| 3. Exemplos de design | 146 UIs aprovadas à espera da escolha do Lucas |
| 4. A/B v1 × v2 | preparado (`train/sampling/s25_ab.json`, `data/runs/rich_v2/ab_inputs/ab.jsonl`) |
| 5. Juiz visual | código e rubrica prontos (`data/judge.py`, `prompt/judge_rubric.txt`), não rodado |
| 6. Eval real | feito: `eval/real/items.jsonl` |
| 7. Run cheio | não começado |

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

Quando o `teacher_prompt_v2` existir, ele entra como quarto baseline: falta acrescentar a config em `eval/run_eval.py`.

## Exemplos de design

- Modelo: `deepseek-ai/DeepSeek-V4-Pro-0813`, escolhido num piloto de 6 cenários contra GLM-5.3 e Kimi-K3 (`data/runs/rich_v2/design/pilot*.jsonl`).
- 63 cenários × 3 variantes: 146 de 189 passam no parser e nos filtros; imagem usada em 80 de 141 respostas com imagem disponível. Neste conjunto o marcador de vazamento `actually ` é ignorado (frase comum no texto desse modelo); o filtro de treino não mudou.
- Regras de estilo: `prompt/design_rules.txt`. Escolhas: `data/runs/rich_v2/design/choices.json`.
- O `teacher_prompt_v2` leva um subconjunto das escolhas dentro de 14 mil tokens (`data/build_teacher_v2.py`, lista em `prompt/teacher_prompt_v2.meta.json`).

## Ressalvas

- Os termos do Firecrawl não dizem nada específico sobre redistribuir resultados num dataset público; decidir antes de publicar. Trechos e imagens são das fontes.
- Hotéis reais são resultados de busca, não disponibilidade (`live_availability: false`).
- As imagens de busca vêm numa lista separada, quase sem ligação com os resultados.

## Custos

Ver `COSTS.md`.
