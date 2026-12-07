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
| UI Score | 0.061 ± 0.000 | 0.060 ± 0.001 | 0.755 ± 0.013 | 0.882 ± 0.016 |
| UI Score sem component_fit | 0.061 ± 0.000 | 0.060 ± 0.001 | 0.776 ± 0.015 | 0.901 ± 0.015 |
| UI Score, famílias vistas / reservadas | 0.080 / 0.000 | 0.079 / 0.000 | 0.750 / 0.772 | 0.876 / 0.901 |
| (1) Conformidade de modo | 0.999 ± 0.001 | 0.215 ± 0.022 | 0.822 ± 0.015 | 0.941 ± 0.011 |
| (2) Qualidade dado UI | — | 0.000 | 0.912 ± 0.028 | 0.933 ± 0.008 |
| Dado UI: válido | — | 0.000 | 0.960 ± 0.023 | 0.971 ± 0.009 |

- No modo `none` não se espera UI, então a conformidade de modo é trivial.
- Com o `trigger`, o base inventa a sintaxe (XML ou JSON dentro do bloco) e nenhuma UI dele é válida.

Suíte geral do base, sem gatilho, 3 seeds:

| IFEval prompt strict | MMLU-Pro | GSM8K | BFCL |
|---|---|---|---|
| 0.910 ± 0.008 | 0.827 ± 0.006 | 0.970 ± 0.004 | 0.853 ± 0.009 |

## Correção da régua: validade passa a valer o item (07 dez, antes de existir modelo treinado)

**Motivo.** Uma UI que o parser reprova ainda somava os pontos de conteúdo no UI Score. No base, as UIs inválidas dos modos `official` e `teacher` marcavam em média 0,65 e 0,63 por item, com cobertura, fidelidade numérica e adequação de componente altas sobre um programa que não passa. Um programa inválido não entrega o que contém, e o item respondido sem UI já valia 0.

**Mudança** (`eval/run_eval.py`, `score_item`): quando o programa é inválido, `ui_score`, `ui_score_no_fit` e `quality` do item valem 0. As métricas separadas (cobertura, fidelidade, adequação) continuam registradas como antes. O filtro dos dados de treino (`metrics.score`) não mudou, e ele já exige UI válida.

A falha anotada citava a cobertura; o portão foi aplicado também à fidelidade e à adequação, porque são a mesma falha. As duas versões, nas mesmas respostas salvas dos 3 seeds (`eval/results/ruler_validity_gate_base.json`):

| UI Score do base | none | trigger | official | teacher |
|---|---|---|---|---|
| régua anterior | 0,061 | 0,082 | 0,775 | 0,898 |
| só a cobertura zerada | 0,061 | 0,060 | 0,767 | 0,892 |
| **portão de validade (adotado)** | 0,061 | 0,060 | 0,755 | 0,882 |

A repontuação usou as respostas salvas, sem GPU (`run_eval.py --rescore`; com a régua anterior ele reproduz os `summary.json` commitados). A partir daqui a régua não muda mais.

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
- O TTFT do `official` foi medido sem cache de prefixo (0,85 s).
- Falta medir o tempo real do nosso modelo (fica para o S3/S4).
- A chave do OpenRouter tem só US$ 0,50 restantes.
