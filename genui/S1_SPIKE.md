# S1: spike do Inkling 2 Mini (treinar, mergear, servir, avaliar)

Sessão de 06/dez/2026. Modelo `thinkingmachines/Inkling-2-Mini` na revisão fixada `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. Todo número abaixo aponta o arquivo de onde saiu. Os caminhos são relativos a `genui/`.

## Recomendação: GO (Inkling 2 Mini), com serving em Blackwell

- **Treinar:** o SFT LoRA só na atenção roda num H200 com a imagem `hopper-1.3.0`. O SFT v0 inteiro passa no bake do Halo.
- **Mergear:** a ferramenta é exata no release real e o modelo mergeado reproduz o adapter.
- **Servir:** o vLLM do upstream serve o Mini numa RTX PRO 6000 (Blackwell, sm_120), com reasoning e tool calls. No H200 ele não serve: a imagem só tem kernels Blackwell (detalhe abaixo).
- **Preferência:** DPO e GRPO offline rodam no Mini.

Caminho de serving escolhido: **vLLM upstream (`vllm/vllm-openai:inkling-2-mini`, fixado por digest), base e merge BF16 da atenção, numa RTX PRO 6000 do HF Jobs (US$ 2,75/h)**. Os fallbacks B (merge BF16 do Halo) e C (`--enable-lora`) não foram necessários.

Números-chave (detalhe e fontes nas seções abaixo):
- **SFT LoRA:** 2.666 tokens/s num H200, pico de 90,6 GB.
- **Merge:** com o LoRA zerado, 15 de 15 arquivos idênticos. Nos logprobs dos 20 prompts fixos, o merge mantém 99,3% do ganho do adapter no transformers e 101,3% no vLLM.
- **vLLM na RTX PRO 6000, prompt do professor:** 1.606 pedidos/h e 406 tokens de saída/s com concorrência 64.
- **TTFT:** 0,043 s com o gatilho, contra 0,808 s com o prompt oficial (16.729 tokens) sem prefix cache e 0,076 s com cache.

## Onde rodou

O Modal recusou funções com GPU ("Please add a payment method to use H200 GPU functions"): o cartão do Lucas aparece como inválido lá e o suporte está corrigindo. Com o ok do Lucas, a GPU foi para o **Hugging Face Jobs**, na conta `Lucasllfs`. O Modal ficou só com o volume e as checagens em CPU.

- `tools/hfjobs.py` monta uma cópia mínima de `genui/` e lança o job com o token como secret. Monta o bucket privado `hf://buckets/Lucasllfs/genui-runs` em `/outputs`.
- Os scripts que rodam dentro do container são os mesmos nas duas plataformas: `train/spike_tasks.py` (imagem do Halo) e `tools/vllm_session.py` e `tools/serve_and_sample.py` (imagem do vLLM). `train/modal_halo.py` e `tools/modal_vllm.py` são lançadores finos para quando o Modal liberar GPU.
- Os logs de cada job estão em `spike/hfjobs/<tag>.log`. Os arquivos que o job copiou para o bucket estão em `spike/hfjobs/<tag>/`.

## 0. O release: só os experts são quantizados

Header do safetensors lido pelo Hub, sem baixar pesos (`spike/release_dtypes.json`):

| Grupo | dtypes |
|---|---|
| Atenção (`model.llm.layers.N.attn.*`) | 332 tensores, todos BF16 |
| Experts roteados | U8 (NVFP4, 48), F8_E4M3 (MXFP8, 48) e escalas F32 (80) |
| Roteador | BF16 (24) e F32 (24) |
| Normas, embeddings, convs curtas, controllers, torre de visão | BF16 |
| `attn_res.*` e queries do loop | F32 |

`verify_names` constrói a classe do Halo no meta device e passa os 120 módulos-alvo do LoRA pela grafia de hub do próprio Halo (`_build_hub_respeller`). Os 120 caem, por renomeação pura, num tensor BF16 de mesma forma, e batem com as regras embutidas do merge: 0 problemas (`spike/verify_names.log`, de novo em `spike/hfjobs/halo_spike_1/pipeline_results.json`). O mapa ficou em `tools/inkling2_mini_attn_name_map.json`.

## 1. SFT LoRA só na atenção (1× H200, `hopper-1.3.0`)

Config `train/spike/sft_toy.yaml`:
- **Dados:** 100 linhas do SFT v0, estratificadas: ui 50, followup 15, replay 15, toolcall 10, text 10.
- **LoRA:** r16, alpha 32, na atenção do texto (`q/k/v_proj`, `relative_position_bias`, `o_proj`).
- **Treino:** packing em 8192 tokens, batch 1, gradient checkpointing reentrante, lr 2e-4, 20 passos.

| Medida | Valor | Fonte |
|---|---|---|
| Resultado | rc 0, 20 passos | `spike/hfjobs/halo_spike_1/pipeline_results.json` |
| Regime (passos 3–20) | 3,055 s/passo, **2.666 tokens de entrada/s** | `spike/hfjobs/halo_spike_1/sft_toy/checkpoint-20/trainer_state.json` |
| `train_runtime` total | 84,56 s para 162.963 tokens de entrada (92.259 de saída com máscara) | `spike/hfjobs/halo_spike_1.log` |
| Memória de pico (nvidia-smi, amostra de 1 s) | 90.588 MiB de 143.771 | `spike/hfjobs/halo_spike_1/sft_toy.smi.csv` |
| Loss | 0,6167 no passo 1 e 0,2851 no passo 20 | `trainer_state.json` |

O SFT v0 inteiro passa no bake do Halo (`prepare_dataset.py` com as mesmas chaves do YAML, `spike/prep_check_sft_v0_full.log`):
- 2 de 8.752 linhas passam de 8192 tokens e saem.
- As restantes viram **1.587 linhas empacotadas**.

A 3,055 s/passo, uma época do SFT v0 leva cerca de 81 min de H200, ou ~US$ 6,7 no HF Jobs. É uma estimativa: o regime medido foi em linhas de brinquedo.

O bake achou um bug real nos dados, já corrigido em `data/assemble_sft.py`:
- **Causa:** cada tipo de linha tinha colunas diferentes (`followup_type` e `source` só em algumas). O loader tipa a coluna pelas primeiras linhas e quebra.
- **Correção:** toda linha agora leva todas as colunas, com o vazio do próprio tipo.
- Com o `eval/` commitado, o `assemble_sft` corrigido reproduz o `train.jsonl` do S0 linha a linha (8.752 linhas, 0 diferenças além das colunas vazias acrescentadas).
- Com a cópia de trabalho atual do `eval/`, onde outra sessão mudou `metrics.py` e o validador sem commitar, ele dá 36 linhas de UI a mais.
- O `train.jsonl` do S0 não foi reescrito. O S3 remonta o conjunto quando for treinar, já com as amostras novas da seção 6.

## 2. Merge do LoRA (`tools/merge_attn_lora.py`)

Soma `W += B·A·(alpha/r)` em fp32 sobre os tensores BF16 de atenção do safetensors original e arredonda para BF16 (par mais próximo). Só os intervalos de bytes dos alvos mudam; o header fica igual. Todo o resto é copiado byte a byte: experts, `mtp.safetensors`, configs, tokenizer e chat template. Testes sintéticos em `tools/test_merge_attn_lora.py` (todos passam).

No release real (`spike/hfjobs/halo_spike_1/pipeline_results.json`, passo `merge_tests`):

| Teste | Resultado |
|---|---|
| (a) adapter com `lora_B` zerado | **15 de 15 arquivos idênticos** (sha256) |
| (b) tensores e arquivos fora do alvo | `verify` rc 0: todo tensor não-alvo e todo arquivo sem safetensors byte a byte iguais; os alvos recalculados batem |
| merge do adapter de 20 passos | 20,3 s; sha256 do safetensors mergeado `8401db5c…4a77` |

(c) Logprobs nos 20 prompts fixos: linhas da validação do SFT v0 (ui 12, followup 3, text 3, toolcall 2), nunca itens do eval, 18.738 tokens do assistente. Transformers em bf16, com os experts dequantizados como o Halo treina (`spike/hfjobs/halo_spike_1/hf_logprobs_sft_toy.json`):

| Variante | logprob médio por token do assistente |
|---|---|
| base | -0,5437 |
| base + adapter (PEFT, sem merge) | -0,3235 |
| merge carregado do disco | -0,3250 |

- O merge preserva 99,3% do ganho do adapter: (0,5437 − 0,3250) / (0,5437 − 0,3235).
- |adapter − merge| por token: mediana 0,00009, p90 0,085, p99 0,51, máximo 6,99. 43 tokens passam de 1, provavelmente onde o roteamento do MoE vira em bf16.
- Para comparar, o adapter move o base em 0,296 por token em média.
- Média por prompt: a diferença fica abaixo de 0,02 nos 20.

No vLLM (seção 3), o mesmo merge rodou de novo dentro do job do vLLM e deu o mesmo sha256. Os logprobs nos mesmos 20 prompts (`spike/logprobs_cross_engine.json`, gerado por `train/spike/compare_logprobs.py`):

| Variante | logprob médio |
|---|---|
| vLLM, base | -0,5471 |
| vLLM, merge | -0,3240 |

- O ganho do merge no vLLM equivale a **101,3%** do ganho do adapter no transformers.
- |adapter no HF − merge no vLLM| por token: média 0,044, mediana 0,00013, p90 0,126, p99 0,70.
- Isso é menor que o ruído entre as duas engines com o mesmo base, |base no HF − base no vLLM|: média 0,066, p90 0,167, p99 1,01. Ali o vLLM roda os experts NVFP4/MXFP8 nativos, e o transformers os dequantiza para bf16.
- O modelo que o vLLM serve depois do merge é, dentro do ruído da engine, o que o Halo treinou.

## 3. Serving no vLLM

Imagem `vllm/vllm-openai@sha256:a485440c62099c39659a7b723636073ed726dcb41f94cf6326e16af3a1d6f6bc` (tag `inkling-2-mini`, vLLM `0.1.dev25855+g7cb5dae22`). Flags: `--reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice --max-model-len 65536 --gpu-memory-utilization 0.92` (`tools/vllm_session.py`, `vllm_command`).

**H200: não serve.**
- O motor morre na inicialização com `no kernel image is available for execution on the device` no kernel `inkling2/conv_mix.cu` (`spike/hfjobs/vllm_base_1/vllm_0_inkling-2-mini.log`).
- Uma sonda em CPU (`spike/hfjobs/arch_probe_upstream_mini.log`) mostra `TORCH_CUDA_ARCH_LIST=10.0+PTX 10.3+PTX`, ou seja, só Blackwell.
- A imagem do Halo para Inkling (`halo:vllm-0.1.dev25249-1.3.0`) tem a mesma lista (`spike/hfjobs/arch_probe_halo_vllm_inkling2.log`).
- O código do modelo no vLLM tem um ramo explícito para a família sm_120 (`spike/hfjobs/src_probe_upstream_mini.log`).

**RTX PRO 6000 (sm_120, 96 GB, US$ 2,75/h no HF Jobs): serve.**
- Modelo em 18,19 GiB.
- Subida em 328,9 s na primeira vez: compilação, captura de 51 CUDA graphs e JIT de kernels Triton (`spike/hfjobs/vllm_base_rtx6000_1/results.json`).

| Teste | Base | Merge (20 passos de SFT de brinquedo) |
|---|---|---|
| Chat simples | ok; raciocínio separado em `reasoning_content` (150 tokens) | ok; **0 tokens de raciocínio** |
| Tool call (`get_weather`) | `finish_reason=tool_calls`, argumentos `{"city":"Lisbon"}` | igual |
| Gatilho + pedido de comparação | raciocina que não conhece a sintaxe do openui-lang e responde em markdown | responde com um bloco ```` ```openui-lang ```` (Card, Table, TextBlock) |

Fontes: `spike/hfjobs/vllm_base_rtx6000_1/results.json` e `spike/hfjobs/vllm_merged_rtx6000_1/results.json`.

Achado para o S3: os alvos do SFT v0 não levam raciocínio. Bastaram 20 passos para o modelo parar de raciocinar até no chat comum, com esforço `low` pedido. Isso pesa na decisão sobre raciocínio nos alvos e na checagem geral de regressão.

**DSpark (decodificação especulativa com `mtp.safetensors`): não sobe na RTX PRO 6000.** Dá `no kernel image` no draft head (`spike/hfjobs/vllm_base_rtx6000_1/vllm_2_inkling-2-mini.log`). Só em B200/B300.

O serving do base ficou reutilizável de duas formas:
- `tools/serve_and_sample.py` sobe o vLLM e roda o `data/sample_responses.py --base-url http://localhost:8000/v1` no mesmo job, de forma retomável. Foi o que a amostragem da seção 6 usou, confirmando que o `--base-url` funciona contra ele.
- `tools/modal_vllm.py::serve` é um endpoint que escala a zero, para quando o Modal tiver B200.

## 4. DPO e GRPO offline (1× H200)

Dados de brinquedo (`train/spike/make_spike_data.py`): 48 cenários de treino em que a primeira amostra do professor falhou e a segunda passou. Escolhido = a que passou (recompensa = `ui_score`); rejeitado = a que falhou (recompensa 0).

| Método | Config | Resultado | Fonte |
|---|---|---|---|
| DPO (sigmoid, beta 0,1) | `train/spike/dpo_toy.yaml`, 4 passos, GA 2 | rc 0; `train_runtime` 36,94 s; loss 0,6931 → 0,5632 → 0,6472 → 0,698; pico 77.584 MiB | `spike/hfjobs/halo_pref_2/dpo_toy.log` |
| GRPO offline (dapo) | `train/spike/grpo_offline_toy.yaml`, 4 passos, GA 2 | rc 0; `train_runtime` 13,34 s; loss 0,603 → 0,1211 → −0,04926 → 0,127; pico 65.260 MiB | `spike/hfjobs/halo_pref_2/grpo_offline_toy.log` |

Quatro passos só provam que o caminho roda. As losses não dizem nada sobre qualidade.

A primeira tentativa (`spike/hfjobs/halo_spike_1/dpo_toy.log`) falhou nos dois métodos, com `TypeError: TextEncodeInput`:
- **Causa:** prompts de cenários com tool call têm mensagens com chaves diferentes (`tool_calls`, `tool_call_id`), e o `datasets` tipa a coluna como `List(Json)`. O script de preferência renderiza o prompt como string, e a string volta a ser lida como lista de caracteres (aparece no log: `'prompt': ['<', '|', 'm', ...]`).
- **Contorno no spike:** só prompts sem turnos de tool.
- **Para a rodada 2:** pares com histórico de tool precisam de schema uniforme por mensagem, ou de pares já renderizados como texto (o DPO aceita as três colunas como strings). A decidir antes de usar preferência com tool.

## 5. Throughput e TTFT no vLLM

RTX PRO 6000, servidor base, `spike/hfjobs/vllm_base_rtx6000_1/results.json`.

**TTFT:** 21 pedidos sequenciais por variante, mesmos pedidos de usuário sem tools, `max_tokens` 8, esforço low. Mediana e p90 excluem o primeiro pedido, que vai na coluna "1º".

| System prompt | Tokens do prompt (mediana) | Prefix cache ligado: mediana / p90 | Desligado: mediana / p90 |
|---|---|---|---|
| Prompt oficial do OpenUI (`prompt/openui_system_prompt.txt`) | 16.729 | 0,076 / 0,083 s | **0,808 / 0,817 s** |
| Gatilho congelado (`prompt/trigger.txt`) | 87 | 0,043 / 0,049 s | 0,043 / 0,048 s |
| Sem system | 66 | 0,042 / 0,051 s | 0,041 / 0,047 s |

Primeiro pedido de cada variante:
- **Cache ligado:** 4,1–4,6 s em todas, inclusive na de 66 tokens. É aquecimento (o log do vLLM registra JIT de kernels Triton nos primeiros pedidos), não prefill.
- **Cache desligado:** 0,92 s com o prompt oficial e 0,10 s nas outras.

**Throughput de geração:**
- **Configuração:** 192 cenários de treino, prompt do professor (`prompt/teacher_prompt_v1.txt`), esforço low, `max_tokens` 4096, concorrência 64, prefix cache ligado.
- **Resultado:** 430,3 s; **406,3 tokens de saída/s; 1.606 pedidos/h**; 0 erros.
- **Tokens:** 3.375.461 de prompt (~17,6 mil por pedido, por causa do prompt do professor) e 174.797 de saída.
- **TTFT mediano sob carga:** 4,79 s.

Os ids dos pedidos estão em `spike/inputs/`.

Um SFT LoRA processa 2.666 tokens/s num H200. Gerar no vLLM em Blackwell rende 406 tokens de saída/s nesse teste curto com o prompt longo do professor. Numa fila longa, com o cache do prefixo quente, a amostragem da seção 6 chegou a ~4.580 pedidos/h.

## 6. Amostragem pós-GO

Feita depois do GO, no base servido como na seção 3 (`tools/serve_and_sample.py` + `data/sample_responses.py --base-url http://localhost:8000/v1`), numa RTX PRO 6000. O H200 não serve o modelo, e o custo por hora da RTX é 55% do H200.

**Conjuntos** (`data/runs/sampling_s1/`, montados de `runs/samples` e `runs/clean`):
- **(a) `retry2_pending.jsonl`:** os 547 cenários sem aprovação cuja segunda tentativa o S0 não chegou a fazer (o teto da chave estourou). 470 do grupo tool, 77 de texto.
- **(b) `one_pass.jsonl`:** os 6.364 cenários com exatamente uma amostra aprovada no S0, embaralhados com seed 5. Assim, se o deadline cortar, o recorte é aleatório.
- **(c) `replay_ext1.jsonl`:** 946 prompts novos de replay sem gatilho.
  - Gerados pelo mesmo `build_replay.py` com `--scale 1.6` e só os ids que o S0 não tinha: 766 do smoltalk e 180 tool calls nativas.
  - Respondidos pelo próprio base em esforço high.
  - Meta: levar o replay de 13,9% para ~20% do conjunto (resultado na rodada cheia).

**Parâmetros:** os do S0 (professor `teacher_prompt_v1`, esforço low, temperatura 0,8, top-p 0,95, `max_tokens` 8000), com seeds novas: 21, 22 e 23. Planos em `train/sampling/s1_pilot.json` e `train/sampling/s1_full.json`.

### Piloto de 50 (`spike/hfjobs/samp_pilot_1.log`)

Pontuação feita com a régua do S0: `analyze_samples.py`, `eval/metrics.py` e o validador na versão commitada pelo S0 (último commit em `genui/eval`: `4976ba8d`). A cópia de trabalho do `eval/` está sendo alterada por outra sessão.

| Conjunto | Pedidos | Tempo | Resultado | Fonte |
|---|---|---|---|---|
| (a) retry2, 50 cenários | 50 | 104,3 s | **36%** aprovadas (18/50); 11 respostas chamaram a tool de novo em vez de responder | `data/runs/sampling_s1/out_pilot/teacher_v1_retry2_low_local.scored.jsonl` |
| (b) N=4, 50 cenários | 200 | 377,4 s | **81%** das amostras aprovadas; 98% dos cenários com ao menos uma nova aprovada | `…/teacher_v1_onepass_n4_low_local.scored.jsonl` |
| (c) replay high | 50 | 138,4 s | 46 `stop`, 4 cortadas em 8.000 tokens, 2 sem conteúdo; raciocínio mediano de 628 tokens | `…/replay_ext1_high_local.jsonl` |

- **Ritmo das ondas de 50:** 1.300 a 1.900 pedidos/h.
- **Ritmo com fila cheia:** com 64 pedidos rodando, o vLLM gerou 1.400–1.740 tokens/s e usou só 19–28% do KV cache (`data/runs/sampling_s1/out_pilot/vllm.log`).
- A rodada cheia foi lançada com concorrência 160 (professor) e 128 (replay), e o KV cache saturou: 93–99% de uso e geração de ~60–600 tokens/s (`spike/hfjobs/samp_full_1.log`). Cancelei depois de ~15 min e relancei com 64 em tudo. O progresso no bucket foi aproveitado: a nova rodada começou com 175 dos 547 cenários de (a) já feitos.

### Rodada cheia

Job `6b15bb02` (`spike/hfjobs/samp_full_1b.log`, relatório em `data/runs/sampling_s1/out_full/report_1796586262.json`): concorrência 64 e deadline suave de 150 min. O vLLM subiu em 332,0 s. A ordem foi (a), (c) e depois (b), que rodou até o deadline (rc −15 é o SIGTERM do deadline, como previsto). Pontuação com a mesma régua do piloto, em `data/runs/sampling_s1/out_full/*.summary.json` e `*.scored.jsonl`.

**(a) Segunda tentativa nos 547 cenários sem aprovação.** 372 nesta rodada, em 629,4 s (~2.130 pedidos/h).
- **172 de 547 aprovadas (31,4%)**, 171 delas com `finish_reason=stop`: 135 do grupo tool (28,7% de 470) e 37 de texto (48,1% de 77).
- 160 das 547 respostas chamaram a tool de novo em vez de responder, mesmo com o resultado da tool já no histórico. Esses cenários são difíceis para o base e ficam para o SFT ou a preferência resolver.

**(c) Replay novo, sem gatilho, esforço high.** 946 pedidos (896 nesta rodada, em 712,5 s, ~4.530 pedidos/h). Um id aparece duas vezes na lista de entrada, porque o smoltalk repete um prompt (bug abaixo).
- `finish_reason`: 741 `stop`, 159 `tool_calls` e 46 cortadas em 8.000 tokens.
- Aproveitáveis pelas regras do S0, com o filtro corrigido: **884 de 945**. São 719 respostas de texto, 144 tool calls nativas válidas e 21 respostas em texto a prompts de tool. Saem 46 cortadas e 15 tool calls inválidas.

**(b) N=4 nos cenários com só uma aprovada.** 9.526 amostras em 2.383 dos 6.364 cenários (37,4%; 2.381 com as quatro amostras), num recorte aleatório pelo embaralhamento. 9.326 nesta rodada, em 7.325,2 s (~4.580 pedidos/h). Os cenários: 1.249 tool, 750 no_tool e 384 texto.
- **83,3% das amostras aprovadas; 97,1% dos cenários ganharam ao menos uma nova aprovada.**
- Aprovadas novas por cenário (com `stop`): 0 em 74, 1 em 138, 2 em 214, 3 em 486 e 4 em 1.471.
- Para o SFT, cada um desses cenários passa a ter até 5 candidatas, e o `assemble_sft` escolhe a melhor por `ui_score`.
- Para a rodada 2: 838 cenários têm ao mesmo tempo uma amostra nova aprovada e uma reprovada. São pares de preferência do mesmo cenário, gerados pelo próprio base.
- Os 3.981 cenários restantes podem ser completados depois com o mesmo plano: o job retoma do bucket.

**Dois bugs do S0 no replay do `data/assemble_sft.py`, corrigidos:**
- **Tool calls descartadas.** O filtro exigia `finish_reason == "stop"`, mas toda resposta com tool call nativa termina em `tool_calls`. Com isso, o ramo que aceita tool calls nunca rodava, e o SFT v0 ficou **sem nenhuma tool call nativa no replay**: as 262 respostas assim foram descartadas. Agora o filtro aceita `stop` e `tool_calls`.
- **Linhas duplicadas.** O smoltalk repete alguns prompts, e o id é um hash do prompt. O SFT v0 tem 10 linhas de replay duplicadas. O `build_replay.py` agora deduplica por id, mantendo a primeira cópia, e o `assemble_sft.py` usa uma resposta por id.
- **Efeito no SFT v0**, remontado com o `eval/` commitado (fora do repo, para medir): de 9.242 para **9.484 linhas**. O replay vai de 1.280 para 1.522 (16,0%), com **252 tool calls nativas** e 0 ids duplicados. As outras partes não mudam. O `train.jsonl` do S0 não foi reescrito.

**Replay depois da S1 (estimativa):**
- Conta: SFT v0 corrigido (9.484) + 884 replays novos + 171 primeiras respostas novas de (a) = 10.539 linhas, com 2.406 de replay, ou **~22,8%**.
- É uma estimativa: o filtro de temas reservados ainda tira algumas linhas.
- Passa um pouco da meta de 20%. O S3 decide se usa todo o replay ou uma amostra.

**Para o S3 incluir estas amostras:**
- O `assemble_sft.py` hoje lê só `runs/samples/*_low_flex.jsonl` e `runs/replay/{prompts,responses_high_flex}.jsonl`.
- As amostras da S1 estão em `data/runs/sampling_s1/` (prompts em `retry2_pending.jsonl`, `one_pass.jsonl` e `replay_ext1.jsonl`; respostas em `out_full/*_local.jsonl`, com sufixo `_local`). Também estão no dataset privado `Lucasllfs/inkling-ui-data`, em `samples/s1_local/` (`data/upload_hf.py --only sampling_s1`).
- O S3 precisa apontar o assemble para elas.

## Custos

Detalhe por job em `COSTS.md` (seção S1). As horas vêm da API do HF Jobs, ao preço de tabela de 06/dez (`tools/hfjobs_costs.py`, saída em `spike/hfjobs_costs.json`).

| Plataforma | Uso | US$ (tabela) |
|---|---|---|
| HF Jobs, H200 | 0,2243 h: SFT, merge e logprobs; DPO/GRPO; teste do vLLM | 1,1215 |
| HF Jobs, RTX PRO 6000 | 3,4490 h: serving, medições e amostragem | 9,4847 |
| HF Jobs, CPU | sondas das imagens | 0,0006 |
| Modal, CPU e memória | download do modelo, checagens (`spike/modal_billing_2026-12-06.json`) | 0,1155 |
| **Total** | | **10,72** |

- **Amostragem (piloto + rodada cancelada + rodada cheia):** 3,03 h de RTX PRO 6000, US$ 8,32. O teto era 3 h de H200 (US$ 15).
- Em horas, a amostragem passou o teto em 0,03 h. Em dólares, ficou em 55% dele.
- A rodada cancelada custou US$ 0,69.
- Nenhum gasto de API: todas as respostas vieram do base servido na nossa GPU.

## Pendências e avisos

- **Token do Modal:** foi colado no chat desta sessão, que vira trajetória pública. Revogue-o e gere outro (`modal token new` ou pelo painel) antes de publicar as trajetórias.
- **Modal:** GPU bloqueada até o cartão ser aceito. Quando liberar, os lançadores `train/modal_halo.py` e `tools/modal_vllm.py` rodam as mesmas tarefas, mas o vLLM do Inkling precisa de **Blackwell** (B200 no Modal), não de H200.
- Preferência com histórico de tool: ver a seção 4.
- **S3:** incluir as amostras da S1 no `assemble_sft` (seção 6), decidir o tamanho do replay e decidir sobre raciocínio nos alvos: 20 passos sem raciocínio já zeraram o raciocínio no chat comum (seção 3).
- **N=4:** 3.981 dos 6.364 cenários ficaram sem as amostras extras. Para completar, basta relançar `tools/hfjobs.py sample --tag samp_full_1 --plan train/sampling/s1_full.json`. Pelo ritmo medido, isso daria ~3,5 h de RTX PRO 6000 (~US$ 9,6).
- **`eval/`:** a pontuação desta sessão usou a versão commitada. Se a outra sessão mudar a régua, vale repontuar os `*.jsonl` de `data/runs/sampling_s1/out_full/` com o `analyze_samples.py` novo, sem gerar nada de novo.
