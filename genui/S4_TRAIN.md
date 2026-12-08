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

### Retomada do 428 até o fim da época (ok do Lucas em 07/dez)

Job `sft1_resume428` (`6b172d08`), commit `eb6ef279`. Em relação a `a7568ac1`, ele só muda `tools/hfjobs.py` e `tools/push_checkpoints.py`: a receita, `halo/` e `scripts/` são idênticos (`git diff a7568ac1 eb6ef279`). O job baixa `sft1/checkpoint-428` do repo privado e roda `run_sft.sh --resume_from_checkpoint=<checkpoint-428>`. Log: `train/logs/sft1_resume428.log`, com cópia de dentro do job em `train/logs/sft1_resume428_train.log`.

- O Trainer pulou 1.712 lotes (428 passos × GA 4) e restaurou adapter, otimizador, scheduler e RNG.
- Nos 22 registros que os dois runs compartilham (passos 430 a 535), a norma do gradiente é idêntica em todos. A perda é idêntica em 21; a exceção é o primeiro registro, porque a média do log cobre os passos 426–430 no treino 1 e só 429–430 na retomada. A perda de validação no passo 535 é a mesma nos dois (0,2364). A retomada é exata. As curvas estão em `train/logs/sft1_curves.json` (`resume_from_428`).
- Perda de validação: 0,2364 (535), 0,2353 (642), 0,2351 (712). `train_runtime` da retomada: 3.905 s. A perda de treino média dos passos 429–712 foi 0,2493.

| | 535 | 642 | 712 |
|---|---|---|---|
| UI Score da sonda (seed 0) | 0,775 | 0,805 | 0,774 |
| UI válida, 1º turno (seed 0) | 124/150 | 125/150 | 123/150 |
| Decisão (seed 0) | 192/210 | 196/210 | 189/210 |

### Escolha do checkpoint: 642

Os três últimos checkpoints passaram pela sonda com mais 2 seeds de amostragem (1 e 2). Média ± desvio amostral das 3 seeds em `train/probe/results/sft1_seeds.md` (`train/probe/seeds.py`). O base com o prompt oficial também tem 3 seeds (0, 1 e 2; as seeds 1 e 2 rodaram em 08/dez, job `probe_base_official_s12`, depois da escolha). Com o gatilho, o base tem 1 seed.

| | base, gatilho (1 seed) | base, oficial (3 seeds) | 535 | 642 | 712 |
|---|---|---|---|---|---|
| UI Score da sonda | 0,187 | 0,759 ± 0,034 | 0,780 ± 0,005 | **0,793 ± 0,013** | 0,784 ± 0,013 |
| UI Score, UI de 1º turno | 0,000 | 0,715 ± 0,038 | 0,772 ± 0,003 | 0,777 ± 0,014 | 0,776 ± 0,014 |
| UI válida, 1º turno (de 150) | 0 | 114,0 ± 6,2 | 123,0 ± 1,0 | 124,0 ± 1,0 | 124,7 ± 2,9 |
| Decisão UI × texto × tool (de 210) | 87 | 180,3 ± 4,0 | 192,0 ± 1,0 | 194,7 ± 1,5 | 192,3 ± 3,1 |
| Pedido de texto em texto (de 33) | 30 | 31,0 ± 1,0 | 27,7 ± 0,6 | 29,0 ± 1,0 | 27,3 ± 0,6 |
| Cortadas em `max_tokens` (de 210) | 0 | 0,3 ± 0,6 | 2,0 ± 1,7 | 0,0 ± 0,0 | 0,7 ± 1,2 |
| Sem gatilho: raciocina (de 30) | 30 | 30,0 | 30,0 | 30,0 | 30,0 |
| Sem gatilho: tool quando deve (de 10) | 10 | 10,0 | 9,7 ± 0,6 | 9,3 ± 0,6 | 9,7 ± 0,6 |
| Sem gatilho: tool quando não deve / OpenUI | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

O 642 tem o maior UI Score e a melhor decisão, sem resposta cortada. No chat sem gatilho, faltou a tool em 2 de 30 casos nas 3 seeds:
- `expense_tracker` ("groceries spend by month since june"): o modelo pediu o período antes de chamar a tool. O 712 fez o mesmo nesse item.
- `inbox_messages`, seed 2: um laço no raciocínio que lista nomes de tools até 8.192 tokens.

A diferença para o 535 e o 712 é de 1 item em 30 e fica dentro do ruído de uma amostra, então a regra fixada escolhe o 642.

### Suíte geral no 642 (sem gatilho, 3 seeds)

Resultados em `eval/results/sft1-642/general_seed{0,1,2}/summary.json` (seed 0 no job `general_sft1_642`; seeds 1 e 2 no job `general_sft1_642_s12`, em 08/dez; merge verificado em `eval/results/sft1-642/merge_verify.log`). O base vem de `eval/results/base/general_seed{0,1,2}/summary.json`.

| | base, seeds 0/1/2 | base, média ± dp | 642, seeds 0/1/2 | 642, média ± dp | diferença |
|---|---|---|---|---|---|
| IFEval prompt strict | 0,9187 / 0,9020 / 0,9094 | 0,9100 ± 0,0084 | 0,9057 / 0,8928 / 0,8928 | 0,8971 ± 0,0074 | −0,0129 |
| MMLU-Pro (500) | 0,834 / 0,822 / 0,826 | 0,8273 ± 0,0061 | 0,814 / 0,824 / 0,810 | 0,8160 ± 0,0072 | −0,0113 |
| GSM8K (500) | 0,974 / 0,968 / 0,968 | 0,9700 ± 0,0035 | 0,974 / 0,976 / 0,972 | 0,9740 ± 0,0020 | +0,0040 |
| BFCL (300) | 0,8600 / 0,8567 / 0,8433 | 0,8533 ± 0,0088 | 0,8333 / 0,8167 / 0,8167 | 0,8222 ± 0,0096 | −0,0311 |

- **Respostas mais longas e mais cortes no limite de 4.096 tokens.** `finish_length` no MMLU-Pro é 0,032 nas 3 seeds do 642 (16 de 500), contra 0,024 / 0,016 / 0,022 no base. No IFEval é 0,022 / 0,024 / 0,026, contra 0,015 / 0,013 / 0,009. A resposta média no MMLU-Pro passou de 667–691 para 748–760 tokens, e no IFEval de 782–800 para 838–841. Na seed 0 do MMLU-Pro, os 16 cortes estão todos errados e nenhum repete trecho no fim: são raciocínios longos em itens de engenharia e física.
- **BFCL:** na seed 0, a queda se concentra em `parallel_multiple` (0,84 nas 3 seeds do base, 0,78 no 642).
- IFEval, MMLU-Pro e BFCL ficam abaixo do base por mais que o desvio entre seeds do base (1,5, 1,9 e 3,5 dp do base). GSM8K fica igual.

## Gate G2 (08/dez, atualizado com 3 seeds do base + oficial e da suíte geral)

1. **UI Score da sonda, nosso só com o gatilho × base com o prompt oficial:** 0,793 ± 0,013 × 0,759 ± 0,034, ambos com 3 seeds. O nosso fica acima. A seed 0 do base (0,796) era a mais alta das três (0,796, 0,729, 0,751; `train/probe/results/base/{,seed1/,seed2/}report.json`). Nos itens de UI de 1º turno: 0,777 × 0,715. O nosso ainda faz UI em mais pedidos de texto (29,0 × 31,0 de 33 respondidos em texto).
2. **UI válida e decisão:** 124,0 × 114,0 de 150 UIs válidas e 194,7 × 180,3 de 210 decisões certas. O nosso fica à frente nas duas.
3. **Suíte geral:** três quedas maiores que o desvio entre seeds do base: IFEval (−0,013), MMLU-Pro (−0,011) e BFCL (−0,031). GSM8K não cai.

Riqueza das UIs válidas na sonda (`train/probe/richness.py`, fora da régua; `train/probe/results/richness_sft1.md`): componentes distintos 13,13 no 642 × 12,60 no base + oficial; imagem usada quando o dado tem uma em 43 de 191 × 19 de 190; fração dos registros mostrada 0,435 × 0,423; mediana de 1.109 × 1.046 tokens por UI.

## Rodada 2: DPO a partir do 642 (critérios fixados em 08/dez, antes de qualquer amostra)

Ok do Lucas em 08/dez. Tetos novos: +US$ 30 de GPU além dos US$ 40 dos passos 1–5, e Nebius até US$ 3. O 642 fica como reserva: se o DPO não passar na regra de aceite abaixo, a submissão é o 642.

**Regras comuns.**
- Só cenários do split de treino do SFT v1 (`data/runs/sft_v1/train.jsonl`), que não tem as famílias reservadas. Os cenários novos de (c) passam por `data/reserved.py` e pelo dedup contra o eval antes de entrar.
- Régua determinística, sem juiz LLM:
  - validade pelo validador do eval (`validate_many`, edições validadas como patch do programa anterior);
  - decisão como na sonda (tool call → tool; bloco de código → UI; senão texto);
  - métricas de `eval/metrics.py` e de `data/ab_report.py` (`items_shown`, `uses_image`).
- Amostragem do 642 como na sonda: temperatura 0,8, top_p 0,95, `max_tokens` 8.192, o esforço de raciocínio da própria linha, seed 20261208.
- Pares renderizados como texto (`prompt`/`chosen`/`rejected`, como `render_pair` da S3), com o gatilho como system em (a)–(c) e sem gatilho em (d). Pares acima de 8.192 tokens (prompt + resposta mais longa) ficam de fora e são contados.

**(a) Correção, on-policy.** Uma amostra do 642 por linha de treino dos tipos ui, text e followup (o turno que a linha treina). Vira par quando:
- o alvo é UI e a saída é UI inválida;
- o alvo é UI e a saída é texto;
- ou o alvo é texto e a saída é UI.

A escolhida é a resposta-alvo do SFT (com o raciocínio da linha); a rejeitada é a saída do 642. Saída com tool call, ou alvo com tool call, não vira par. Uma segunda amostra só nos cenários que falharam, e só se faltarem pares.

**(b) Riqueza.** Só quando as duas respostas são UIs válidas e a decisão está certa (alvo UI, primeiro turno). Vira par se o alvo for claramente mais rico em pelo menos um critério, sem perder em nenhum:
- **imagem:** o dado tem URL de imagem (`has_image_data`), o alvo usa imagem e o 642 não;
- **itens:** `items_shown` do alvo ≥ `items_shown` do 642 + 0,25, com pelo menos 2 registros a mais;
- **componentes:** o alvo usa pelo menos 3 componentes distintos a mais e não tem `component_fit` menor.

"Sem perder" quer dizer que o 642 não vence em nenhum dos três e que o `ui_score` do alvo é ≥ ao do 642. Comprimento não entra em nada. Os pares de (b) são no máximo 40% do total. Se passarem disso, a seleção é determinística, com seed 20261208 e prioridade imagem > itens > componentes.

**(c) Componentes raros.**
- **Cenários:** ~800 novos, gerados pelo `data/gen_scenarios.py` na Nebius com um modelo barato e só famílias de treino. Cada pedido deve pedir naturalmente um destes: Carousel, Accordion, Tabs, Form, Steps, ImageGallery, BarChart, LineChart, AreaChart, PieChart. Os cenários passam pelo filtro de temas reservados e pelo dedup contra o eval e a validação.
- **Escolhida:** Inkling 2 Mini base com `prompt/teacher_prompt_v2.txt`, 1 resposta por cenário. Ela precisa passar no filtro de aprovação da S3 e usar de fato o componente pedido. O raciocínio passa pelo mesmo `citations()` da S3: se citar o prompt do professor, é reescrito com `data/rewrite_reasoning.py` ou o par cai.
- **Rejeitada:** a saída do 642 com o gatilho, se for inválida, se errar a decisão, ou se for mais pobre. "Mais pobre" é o critério de (b) ou não usar o componente pedido que a escolhida usa, com `ui_score` da escolhida ≥ ao do 642. Sem diferença, sem par.

**(d) Âncora sem gatilho.** Linhas de replay do treino cujo alvo não chama tool. Amostro o 642 e o base, sem gatilho, com o esforço da linha. Vira par quando o base termina (`finish_reason` stop, sem tool call) e o 642:
- sai cortado (`finish_reason` length);
- ou gasta ≥ 1,5× os tokens do base e pelo menos 400 tokens a mais.

A escolhida é a resposta do base; a rejeitada, a do 642.

**Total:** até ~2.500 pares, contados por tipo e família. Se passar, corto primeiro (b), até o limite de 40%, e depois (a), por amostragem estratificada por família com a mesma seed. Os pares e o código que os gera vão para o dataset privado (`Lucasllfs/inkling-ui-data`, pasta `dpo_v1/`).

**Ajuste por orçamento (08/dez, 14:20 UTC, antes de montar qualquer par).** Até aqui a rodada gastou US$ 13,09 dos US$ 30 extras (`train/logs/hfjobs_costs_dpo_partial.json`, preço de lista). A amostragem do 642 nos 10.556 itens do pool rende ~43 itens/min (`train/logs/dpo_pool642.log`): fazer tudo levaria ~4 h (~US$ 11) e, somado ao DPO com 2.500 pares e às avaliações, passaria do teto. Para caber:
- (a) e (b) usam só os cenários de treino com gatilho que o 642 responder até ~4.300 itens ou até 15:15 UTC, o que vier antes; depois o job é cancelado. A ordem do pool é embaralhada (seed do `build_pool.py`), então o prefixo cobre as 24 famílias. O que fica de fora: os itens ainda em geração no corte, que tendem a ser os de resposta mais longa.
- O replay sem gatilho do 642, usado em (d), roda num job próprio (`dpo_replay642`), com a mesma seed.
- O teto de pares passa de ~2.500 para 1.600. A ordem dos cortes continua a mesma.

**Treino.**
- Partida: o 642 fundido na atenção (`merge_attn_lora.py`). Treino um LoRA novo na atenção (mesma regex, r 32, alpha 64), e a referência do DPO é esse modelo fundido com o adapter desligado.
- Perda `[sigmoid, sft]` com `loss_weights` `[1,0, 0,2]` (o termo de SFT na escolhida mantém o formato), beta 0,1, lr 5e-6 cosine com warmup de 10%, 1 época, batch 1 × GA 8, seed 42, `max_length` 8.192.
- O modelo final é o LoRA novo fundido sobre o 642 fundido.
- O `run.command` encadeia SFT (até o checkpoint 642) + DPO num script só.

**Avaliação.**
- Sonda com 3 seeds (0, 1, 2).
- Métricas de riqueza na sonda, que não mudam a régua: componentes distintos por UI, uso de imagem quando o dado tem, `items_shown` e tokens da UI, comparados ao 642 nas mesmas 3 seeds.
- Suíte geral com 3 seeds.

**Regra de aceite.** O DPO substitui o 642 só se, na média das 3 seeds:
- o UI Score da sonda, a UI válida do 1º turno e a decisão UI × texto × tool forem ≥ aos do 642;
- e nenhuma nota da suíte geral (IFEval, MMLU-Pro, GSM8K, BFCL) ficar abaixo da do 642 por mais que o ruído.

"Mais que o ruído" é uma diferença de médias maior que o maior desvio amostral entre seeds dos dois modelos naquela nota. Se qualquer condição falhar, fica o 642.

### Pares (`dpo_v1`, 08/dez)

Amostras em `train/dpo/samples/` (fora do git; respostas no bucket `genui-runs`, jobs `dpo_pool642`, `dpo_replay642`, `dpo_poolbase`, `dpo_rare642` e `dpo_rareteacher`, seed 20261208). Pares em `Lucasllfs/inkling-ui-data`, pasta `dpo_v1/`, revisão `6b8fe5ab3d305490860db2f633bd4b5caf2a5b58`, com o código que os gera (`dpo_v1/code/`). Contagens em `train/dpo/pairs/specs_stats.json` (antes da renderização) e `train/dpo/pairs/train_stats.json` (depois).

- **Pool do 642:** o corte disparou às 14:39 UTC (`train/logs/dpo_pool642.log`). Chegaram ao bucket 4.202 dos 8.651 cenários com gatilho, sem erro: 4.142 com `stop`, 56 com chamada de tool e 4 cortados em `max_tokens`.
- **(a) correção:** 355 UIs inválidas, 143 textos quando o alvo era UI e 51 UIs quando o alvo era texto. As 56 saídas com chamada de tool ficaram fora. O 642 falha em 549 de 4.202 cenários de treino (13.1%).
- **(b) riqueza:** 765 candidatos passaram no critério; 307 foram descartados porque o alvo tinha `ui_score` menor. O limite de 40%, reaplicado depois dos descartes por comprimento, deixou 480.
- **(c) componentes raros:** dos 831 cenários, o professor foi reprovado no filtro em 233 e não usou o componente pedido em 499; em 36 não houve diferença para o 642. Sobraram 54 pares. Outros 12 caíram porque o raciocínio do professor cita o prompt, e ficam 42.
- **(d) âncora:** 172 pares: 39 com o 642 cortado e 133 com o 642 pelo menos 1,5× mais longo. Os 39 cortados passam de 8.192 tokens com o prompt e caem pela regra de comprimento; ficam 133.
- **Total:** 1.200 pares, abaixo do teto de 1.600. Prompt + resposta mais longa: mediana de 2.403 tokens, máximo de 8.179, soma de 3.094.211.
- **Checagem no Halo:** `tools/check_pairs.py` rodou nos 1.200 pares (job `dpo_v1_pairs_check`, imagem `hopper-1.3.0`, CPU). O texto que o pipeline de preferência do Halo renderiza é igual ao nosso e os ids são idênticos em todos (`train/logs/dpo_v1_pairs_check.log`). O DPO do Halo aplica o chat template a todo par, então os pares vão como conversa, no formato das linhas do SFT.

Por família:

| família | (a) | (b) | (c) | (d) | total |
|---|---|---|---|---|---|
| `calendar_agenda` | 20 | 17 | 0 | 0 | 37 |
| `comparison` | 22 | 15 | 0 | 0 | 37 |
| `concept_explainer` | 43 | 9 | 0 | 0 | 52 |
| `currency_crypto` | 14 | 22 | 0 | 0 | 36 |
| `database_query` | 8 | 9 | 1 | 0 | 18 |
| `expense_tracker` | 17 | 5 | 2 | 0 | 24 |
| `fitness_health` | 9 | 7 | 1 | 0 | 17 |
| `flight_search` | 13 | 22 | 0 | 0 | 35 |
| `hotel_search` | 30 | 53 | 0 | 0 | 83 |
| `how_to_guide` | 65 | 12 | 3 | 0 | 80 |
| `inbox_messages` | 16 | 35 | 0 | 0 | 51 |
| `info_collection_form` | 34 | 11 | 11 | 0 | 56 |
| `local_places` | 17 | 33 | 0 | 0 | 50 |
| `news_feed` | 18 | 36 | 0 | 0 | 54 |
| `planning_calculator` | 30 | 22 | 2 | 0 | 54 |
| `product_search` | 24 | 44 | 0 | 0 | 68 |
| `project_tasks` | 13 | 29 | 0 | 0 | 42 |
| `replay_everyday-conversations` | 0 | 0 | 0 | 1 | 1 |
| `replay_numina-cot-100k` | 0 | 0 | 0 | 15 | 15 |
| `replay_self-oss-instruct` | 0 | 0 | 0 | 38 | 38 |
| `replay_smol-magpie-ultra` | 0 | 0 | 0 | 61 | 61 |
| `replay_systemchats-30k` | 0 | 0 | 0 | 12 | 12 |
| `replay_toolcall` | 0 | 0 | 0 | 6 | 6 |
| `stock_market` | 14 | 15 | 3 | 0 | 32 |
| `text_only` | 33 | 0 | 0 | 0 | 33 |
| `text_summary` | 22 | 11 | 0 | 0 | 33 |
| `travel_itinerary` | 21 | 26 | 6 | 0 | 53 |
| `user_data_viz` | 17 | 2 | 9 | 0 | 28 |
| `weather_forecast` | 4 | 7 | 4 | 0 | 15 |
| `web_search` | 41 | 38 | 0 | 0 | 79 |
| **total** | 545 | 480 | 42 | 133 | 1.200 |

**Limite de 6.144 tokens.** As contagens acima são da primeira versão, com limite de 8.192 tokens (1.200 pares, revisão `6b8fe5ab`). Nessa versão, o treino `dpo1` (job `6b1819d7…`, commit `b34881a8`) parou no passo ~105 de 150 por falta de memória. O forward de um par longo tentou alocar 12,19 GiB para os logits de vocabulário cheio, com 132,4 GiB já em uso num H200 de 139,8 GiB (`train/logs/dpo1.log`). Só o `checkpoint-75` foi salvo; ele não é usado. A correção foi baixar o `max_length` do DPO para 6.144 e descartar os pares acima disso, a mesma regra de comprimento com o novo limite. Caem mais 20 pares pelo comprimento (3 de (a), 6 de (b), 11 de (d)), e o corte de 40% em (b) tira mais 4. Ficam 1.176: (a) 542, (b) 470, (c) 42, (d) 122 (`train/dpo/pairs/train_stats.json`; revisão `d7cd8cbe09a5ec33c602764c6fba14c6416ab618` do dataset). Os 1.176 estão entre os 1.200 que passaram pela checagem no Halo, com a mesma renderização. Treino `dpo2`: commit `fa8d507a`, do zero, 1 época.

### Resultado do DPO (`dpo2`) e regra de aceite (08/dez)

**Treino.** `dpo2` (job `6b182328`, commit `fa8d507a`, 1× H200): 147 passos (1.176 pares, batch efetivo 8), `train_runtime` 2.890 s, `train_loss` 0,6488 (`train/logs/dpo2.log`; curva em `train/logs/dpo2_curve.json`, um ponto a cada 5 passos). A acurácia das recompensas foi de 0,475 no primeiro ponto para 0,825 no último, e a margem de 0,074 para 0,544. Adapter em `Lucasllfs/inkling-2-mini-openui`, `dpo2/checkpoint-147`.

**Avaliação.** Job `eval_dpo2` (`6b182f36`): o 642 fundido na atenção e o adapter do DPO fundido por cima, sonda e suíte geral, 3 seeds cada. O primeiro merge verifica `ok`. O segundo verifica os 1.178 tensores fora da atenção idênticos aos do 642 fundido e os 120 da atenção fundidos; o único "problema" acusado é o `genui_merge.json`, que o segundo merge reescreve (`train/probe/results/dpo2/merge_verify{_0,}.log`).

Sonda (`train/probe/results/dpo2_seeds.md`; média ± dp, 3 seeds):

| | base + oficial | 642 | dpo2 |
|---|---|---|---|
| UI Score da sonda | 0,759 ± 0,034 | **0,793 ± 0,013** | 0,775 ± 0,016 |
| UI Score, UI de 1º turno | 0,715 ± 0,038 | 0,777 ± 0,014 | 0,760 ± 0,005 |
| UI válida, 1º turno (de 150) | 114,0 ± 6,2 | **124,0 ± 1,0** | 121,3 ± 1,2 |
| Decisão UI × texto × tool (de 210) | 180,3 ± 4,0 | 194,7 ± 1,5 | **196,0 ± 2,6** |
| Pedido de texto em texto (de 33) | 31,0 ± 1,0 | 29,0 ± 1,0 | 28,0 ± 2,6 |
| Cortadas em `max_tokens` (de 210) | 0,3 ± 0,6 | 0,0 ± 0,0 | 1,0 ± 1,0 |
| Sem gatilho: tool quando deve (de 10) | 10,0 | 9,3 ± 0,6 | 9,7 ± 0,6 |
| Sem gatilho: raciocina / OpenUI (de 30) | 30 / 0 | 30 / 0 | 30 / 0 |

Riqueza das UIs válidas (`train/probe/results/richness_dpo2.md`):

| | base + oficial | 642 | dpo2 |
|---|---|---|---|
| componentes distintos | 12,60 | 13,13 | 13,20 |
| imagem usada quando o dado tem | 19/190 (10%) | 43/191 (23%) | 39/189 (21%) |
| fração dos registros mostrada | 0,423 | 0,435 | 0,460 |
| mediana de tokens por UI | 1.046 | 1.109 | 1.147 |

Suíte geral (`eval/results/dpo2/general_seed{0,1,2}/summary.json`):

| | 642, seeds 0/1/2 | 642 | dpo2, seeds 0/1/2 | dpo2 | diferença | ruído (maior dp) |
|---|---|---|---|---|---|---|
| IFEval | 0,9057 / 0,8928 / 0,8928 | 0,8971 | 0,8983 / 0,8799 / 0,8946 | 0,8909 | −0,0062 | 0,0097 |
| MMLU-Pro | 0,814 / 0,824 / 0,810 | 0,8160 | 0,812 / 0,820 / 0,816 | 0,8160 | 0,0000 | 0,0072 |
| GSM8K | 0,974 / 0,976 / 0,972 | 0,9740 | 0,968 / 0,978 / 0,972 | 0,9727 | −0,0013 | 0,0050 |
| BFCL | 0,8333 / 0,8167 / 0,8167 | 0,8222 | 0,8167 / 0,8200 / 0,8333 | 0,8233 | +0,0011 | 0,0096 |

O `finish_length` do MMLU-Pro ficou em 0,038 / 0,032 / 0,032, contra 0,032 nas 3 seeds do 642: a âncora (d) não reduziu os cortes.

**Regra de aceite: não passa.** A decisão sobe (196,0 × 194,7), mas o UI Score da sonda (0,775 × 0,793) e a UI válida (121,3 × 124,0) ficam abaixo do 642. Na suíte geral, nenhuma nota cai além do ruído e nenhuma melhora. **Fica o 642.**

**Análise de erros.** Nas 3 seeds, o dpo2 tem 63 UIs inválidas em pedidos de UI com resposta em UI, contra 48 do 642. Os erros do validador somam 153 `type-mismatch` contra 109, 49 `excess-args` contra 42 e 27 `unknown-component` contra 29. As decisões erradas em pedidos de UI caem: 19 contra 23 em texto e 4 contra 7 em tool. Hipótese, não testada: os pares de riqueza (b), 40% do total, puxam para UIs maiores (mais registros mostrados, mais tokens por UI), e cada argumento a mais é outra chance de errar o tipo; as correções de (a) não compensam isso. Um teste seria uma rodada só com (a), (c) e (d), sem orçamento nesta rodada.
