# S2: eval (06 dez 2026)

## O que foi feito
- `eval/gen_items.py` (gerador `eval-items-v3`): itens programáticos, sem LLM, com seed. São 28 famílias com templates EN/PT escritos à mão, resultados de tools aleatórios e gabarito estrutural. Cada seed tem 396 itens: 300 de famílias vistas e 96 das 4 reservadas.
- `eval/run_eval.sh` (régua em `metrics.py` e no validador): validade, fidelidade, cobertura, adequação de componente, modo e eficiência, mais o UI Score com e sem component_fit. Modos: `none`, `trigger`, `official`, `teacher`.
- `eval/run_general.sh`: roda sem gatilho. IFEval completo (541 itens, checker original vendorizado), MMLU-Pro (500), GSM8K (500) e BFCL v3 (300, checagem AST simplificada nossa, não o scorer oficial).
- `eval/dedup.py` e `data/contamination_check.py`: relatórios em `eval/results/contamination/`.
- `eval/serve_and_eval.py` e `tools/hfjobs.py eval`: sobem o vLLM e rodam o eval num único job do HF Jobs.
- GPU: a imagem fixada só traz kernels Blackwell. Isso está declarado em `run_eval.sh` e `competition/SUBMISSION.md`.
- Hopper: a nightly `vllm/vllm-openai:nightly-c0e35334…` (0.35.0rc1) serviu o Mini num H200, com chat e tool call ok (`eval/hopper_probe/`).

## Baselines (Inkling 2 Mini base, RTX PRO 6000, imagem por digest, 3 seeds)
Fonte: `eval/results/eval_report_base.md` e `.json`, a partir de `eval/results/base/*/summary.json`. Média ± desvio padrão entre os seeds 0, 1 e 2.

| | none | trigger | official | teacher |
|---|---|---|---|---|
| UI Score | 0.061 ± 0.001 | 0.082 ± 0.003 | 0.775 ± 0.006 | 0.898 ± 0.013 |
| UI Score sem component_fit | 0.061 ± 0.001 | 0.093 ± 0.005 | 0.793 ± 0.013 | 0.914 ± 0.013 |
| UI Score, famílias vistas / reservadas | 0.080 / 0.001 | 0.104 / 0.013 | 0.767 / 0.801 | 0.886 / 0.935 |
| (1) Conformidade de modo | 0.999 ± 0.001 | 0.215 ± 0.022 | 0.822 ± 0.015 | 0.941 ± 0.011 |
| (2) Qualidade dado UI | — | 0.141 ± 0.008 | 0.939 ± 0.015 | 0.951 ± 0.003 |
| Dado UI: válido | — | 0.000 | 0.960 ± 0.023 | 0.971 ± 0.009 |

- No modo `none` não se espera UI, então a conformidade de modo é trivial.
- Com o `trigger`, o base inventa a sintaxe (XML ou JSON dentro do bloco) e nenhuma UI dele é válida.

Suíte geral do base, sem gatilho, 3 seeds:

| IFEval prompt strict | MMLU-Pro | GSM8K | BFCL |
|---|---|---|---|
| 0.910 ± 0.008 | 0.827 ± 0.006 | 0.970 ± 0.004 | 0.853 ± 0.009 |

## Tempo e custo
- Seed 0: job de 31m02s. O vLLM subiu em 332 s, as 4 configs levaram 1022,5 s e a suíte geral 479,6 s (`job_report` no bucket `eval_base_s0`).
- Seeds 1–2: job de 48m44s. Eval de 905,2 s e 711,6 s; suíte geral de 495,5 s e 453,8 s.
- Nosso modelo (`trigger,none` mais a suíte geral) deve levar cerca de 21 min por seed, bem abaixo do limite de 2 h. Isso é estimativa a partir dos tempos acima e ainda não foi medido.
- Custo a preço de tabela, ver `COSTS.md`: US$ 4,0901 no HF Jobs (RTX PRO 6000 1,4144 h; H200 0,0402 h) e US$ 0,0248 no OpenRouter (dev).

## Contaminação (seeds 0–2 × `sft_v0` train+validation)
- `contamination_check.py`: 0 itens sinalizados, 0 exatos, Jaccard máximo de 5-gramas 0,167.
- `dedup.py`: 6 itens com cosseno ≥ 0,95, todos `user_data_viz` com CSV, em que o embedding é dominado por dígitos. A sobreposição de n-gramas desses itens fica em ~0,01.
- A v2 tinha templates quase iguais a pedidos do treino (por exemplo "revenue by region last quarter"). Eles foram reescritos na v3, guiados só pela sobreposição com o treino e nunca pelo desempenho do modelo.

## Pendente e limitações
- O prompt oficial manda "generate realistic/plausible data" e responde perguntas só em texto. Isso explica parte da perda de modo dele.
- component_fit e cobertura são heurísticas; a primeira usa as mesmas classes do filtro de treino, por isso o UI Score também sai sem component_fit.
- Uma UI inválida ainda soma cobertura no UI Score do item. Isso ficou assim na régua congelada e merece revisão com motivo.
- O TTFT do `official` foi medido sem cache de prefixo (0,85 s).
- Falta medir o tempo real do nosso modelo (fica para o S3/S4).
- A chave do OpenRouter tem só US$ 0,50 restantes.
