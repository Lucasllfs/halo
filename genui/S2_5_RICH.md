# S2.5: dados ricos (relatório parcial, 06/dez 21:05 BRT)

Interrompida por limite de uso. Caminhos relativos a `genui/data/`; `runs/` está só nesta máquina (não subiu ao HF).

## Estado

| Item | Estado |
|---|---|
| 0. Diagnóstico | feito: `results/rich_v2/diagnosis_before.json` |
| 1. Firecrawl | consultas prontas (150 eval, 1.385 treino); coleta em segundo plano: 81/150 eval e 12/1.385 treino (`runs/rich_v2/collect.log`) |
| 2. Enriquecimento | piloto de 50 aprovou 42; run cheio em segundo plano, 854 linhas em `runs/rich_v2/enriched.jsonl` |
| 3. Exemplos de design | gerador, regras (`../prompt/design_rules.txt`) e comparador prontos; falta gerar os ~62 cenários e o Lucas escolher |
| 4 a 7 | não começados |

Diagnóstico (SFT v0, 5.141 respostas de UI): mediana de 28 linhas, 985 tokens e 12 componentes distintos; 17,21% dos contextos têm imagem; 3,56% das respostas usam imagem (20,68% quando há imagem).

Piloto de modelos (`runs/rich_v2/design/pilot*.jsonl`): escolhido `deepseek-ai/DeepSeek-V4-Pro-0813`. Amostra pequena (6 cenários). Imagens de busca real vêm numa lista separada, quase sem ligação com os resultados, e quase não foram usadas (DeepSeek: 1 de 6 no terceiro piloto).

## Retomar

Em `genui/data/`, com `set -a && . ../../.env && set +a`. Python: `../.venv/bin/python`. Coleta e enriquecimento retomam de onde pararam.

```
sh runs/rich_v2/collect.sh
python enrich_scenarios.py --out runs/rich_v2/enriched.jsonl --cap-usd 14 --concurrency 40
python build_real.py search --specs runs/rich_v2/queries_eval.jsonl --raw runs/rich_v2/raw_eval.jsonl --out runs/rich_v2/real_eval_search.jsonl
python build_real.py search --specs runs/rich_v2/queries_train.jsonl --raw runs/rich_v2/raw_train.jsonl --out runs/rich_v2/real_train_search.jsonl --exclude runs/rich_v2/raw_eval.jsonl
python design_examples.py select --real runs/rich_v2/real_train_search.jsonl --out runs/rich_v2/design/scenarios.jsonl
python design_examples.py generate --model deepseek-ai/DeepSeek-V4-Pro-0813 --scenarios runs/rich_v2/design/scenarios.jsonl --out runs/rich_v2/design/deepseek.jsonl --cap-usd 8
python design_examples.py review --scenarios runs/rich_v2/design/scenarios.jsonl --samples runs/rich_v2/design/deepseek.jsonl --out runs/rich_v2/design/compare.json
python ../tools/viewer/compare.py --data runs/rich_v2/design/compare.json --choices runs/rich_v2/design/choices.json
```

Páginas (`open_page`): `make_pages.py` (40 eval, ~220 treino), `firecrawl_collect.py scrape`, `build_real.py pages`. O treino exclui, via `--exclude`, os arquivos do eval (buscas e páginas).

Pendente antes de publicar: os termos do Firecrawl não dizem nada específico sobre redistribuir resultados num dataset público.
