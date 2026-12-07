# S4: treino SFT (07 dez 2026)

Caminhos relativos a `genui/`. Todo número aponta o arquivo ou log de onde vem.

## Regras fixadas antes de qualquer resultado treinado

Escritas em 07/dez, antes da primeira sonda de um checkpoint.

- **Sonda** (`train/probe/`): 240 linhas da validação do SFT v1, sorteadas com a seed 20261207 (`train/probe/meta.json`). 150 de UI (6 ou 7 por família, as 23 famílias), 22 de texto, 18 de tool call, 20 follow-ups (8 edições, 8 perguntas, 4 cliques) e 30 de replay sem gatilho (10 com tool call no alvo). Nenhum item do eval.
- **Métrica principal:** UI Score da sonda = média do `ui_score` do `run_eval.py` (`score_item`, a régua congelada) nos itens de UI, texto e follow-up. Os itens de tool call contam só na decisão. Uma edição é validada como patch do programa anterior.
- Com as respostas-alvo das próprias linhas, a sonda dá UI Score 0,976, 150/150 UIs válidas e decisão 210/210 (`train/probe/results/oracle/report.md`). Esse é o teto da sonda: fidelidade e cobertura são heurísticas.
- **Escolha do checkpoint:** maior UI Score da sonda (gatilho), desde que a decisão UI × texto × tool e o chat sem gatilho (raciocina; chama a tool quando o alvo chama) não fiquem abaixo do checkpoint anterior além do ruído de uma amostra. Só a validação entra na escolha.
- **Parada:** no checkpoint de ~45% da época, UI válida < 50% na sonda, ou validade que não sobe entre dois checkpoints seguidos, cancela o job.

## Receita

`train/inkling2-mini-genui-sft.yaml`, rodada por `train/run_sft.sh` (o `run.command` da submissão). LoRA r32/alpha 64 só na atenção do texto (a regex da S1/S3), lr 2e-4 cosine, warmup 3%, 1 época, packing em 8.192, batch 1 × GA 4 (~32 mil tokens por passo), seed 42, checkpoint (adapter + otimizador) e perda de validação a cada 15% da época. Mantidos da S3: campos de conversa, tools e esforço, `assistant_message_template`, `train_on_last_assistant_only: true`.

O `run_sft.sh` baixa o modelo (`fcd43a42`) e os dados (`Lucasllfs/inkling-ui-data@7705ce28`, `sft_v1/`), para se o `halo` não vier do checkout, confere os rótulos de 64 linhas (turno final com raciocínio na loss, `tools/check_labels.py`), treina e faz o merge na atenção. Tudo fica em `GENUI_OUT`, fora do repo, e nada é enviado. No job, `tools/push_checkpoints.py` roda ao lado e sobe cada checkpoint para o repo privado `Lucasllfs/inkling-2-mini-openui` (`sft1/checkpoint-N/`).

Teste do caminho inteiro com 4 passos (`train/logs/sft_check.log`, commit `8b68ed26`): rc 0. 2.845 linhas empacotadas, ou seja, 712 passos por época. Avaliação dos 161 pacotes da validação em 137,8 s.

## Treino 1 (`sft1`, commit `a7568ac1`, `git archive`, 1× H200)

Log: `train/logs/sft1_train.log` (de dentro do job) e `train/logs/sft1.log` (stream). Curvas em `train/logs/sft1_curves.json`.

- Ritmo: 12,35 s/passo, ~2.530 tokens de entrada/s.
- Perda de treino (média de 5 passos): 0,517 no passo 5, 0,23–0,29 entre 15% e 45% da época, 0,245–0,255 de 55% a 75%.
- Perda de validação: 0,2595 (107), 0,2488 (214), 0,2434 (321), 0,2381 (428), 0,2364 (535).

### Checkpoints na sonda (1 amostra, seed 0)

Tabela completa, com erros por tipo e validade por família, em `train/probe/results/sft1_table.md` (`train/probe/compare.py`). Merge verificado em cada um: 1.178 tensores idênticos, 120 fundidos, 0 problemas (`train/probe/results/sft1-*/merge_verify.log`).

| | base, gatilho | base, oficial | 107 | 214 | 321 | 428 |
|---|---|---|---|---|---|---|
| UI Score da sonda | 0,187 | 0,796 | 0,353 | 0,572 | 0,755 | 0,751 |
| UI válida, 1º turno | 0/150 | 121/150 | 46/150 | 89/150 | 121/150 | 118/150 |
| Decisão UI × texto × tool | 87/210 | 185/210 | 189/210 | 194/210 | 192/210 | 196/210 |
| Pedido de texto respondido em texto | 30/33 | 32/33 | 20/33 | 21/33 | 24/33 | 26/33 |
| Sem gatilho: raciocina / chama a tool quando deve | 30/30, 10/10 | — | 30/30, 10/10 | 30/30, 10/10 | 30/30, 10/10 | 30/30, 10/10 |
| Sem gatilho: OpenUI | 0/30 | — | 0/30 | 0/30 | 0/30 | 0/30 |
| Cortadas em `max_tokens` | 0 | 0 | 0 | 0 | 3 | 1 |

### Parada

No checkpoint 428, a UI válida foi de 121 para 118 de 150. A regra ("não sobe entre dois checkpoints seguidos") mandou cancelar, e o job foi cancelado às 19:25 UTC, durante a avaliação do passo 535 e antes de ele ser salvo. A diferença está dentro do ruído de uma amostra de 150 (cerca de ±5 itens), e a perda de validação ainda caía.

Análise dos erros (321 e 428):
- Os erros de biblioteca caíram de 97 UIs inválidas no 107 para 22 no 321 e 26 no 428. O que sobra é assinatura: argumentos a mais em `ListItem`, `StepsItem` e `SnippetCardItem`; tipos trocados em `IconText` (`bold`/`subtitle`), `ContextCardItem`, `AreaChart` (rótulos numéricos) e `HorizontalBarChart`; e `TableRow`, que não existe.
- A decisão por texto melhora devagar (20 → 26 de 33), e ainda saem UIs para perguntas curtas ("is postgres better than mysql", uma piada). Um dos "erros" é um clique que pede uma tabela, onde a UI é defensável: o rótulo da sonda vem do alvo do treino.
- Respostas sem fim no raciocínio (3 no 321 e 1 no 428, de 210): laços de repetição em esforço low.
