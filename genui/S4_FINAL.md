# S4 final: receita, modelo, eval final, reprodução (08 dez 2026)

Caminhos relativos a `genui/`. Todo número aponta o arquivo ou log de onde vem.

## Decisão

Do Lucas, em 08/dez: o modelo final é o SFT, checkpoint 642 (`sft1/checkpoint-642`). O DPO (`dpo2`) não passou na regra de aceite e fica como resultado negativo (`S4_TRAIN.md`). Nada mais é treinado.

## Fixado antes de rodar o eval final

Escrito antes de qualquer resposta de modelo nos itens novos.

- **Seed nova do gerador: 20261213** (`eval-items-v3`), nunca usada antes. Itens em `eval/results/final/seed20261213/items.jsonl`: 396 (300 de famílias vistas, 96 das reservadas).
- **Dedup e contaminação** contra `sft_v1` train e validation (revisão `7705ce28`) e `dpo_v1/train` (revisão `d7cd8cbe`), 13.375 linhas: 0 sinalizados, 0 exatos, Jaccard máximo de 5-gramas 0,1667, cosseno máximo 0,9329 (`eval/results/final/seed20261213/{dedup,contamination}.json`). Os 396 itens são todos pontuados.
- **Demo:** 64 pedidos sorteados dos itens da seed nova por `demo/select_requests.py` (`demo/requests.jsonl`): 2 por família de UI (27 famílias; escolha do Lucas, que tinha pedido ~24), 3 de texto com gatilho, 2 turnos que pedem tool, 2 follow-ups e 3 sem gatilho. Todos são gravados e publicados no arquivo, acertem ou não.

## 1. Receita final

```bash
SFT_CHECKPOINT=642 bash genui/train/run_sft.sh
```

Um H200, na imagem `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, com o checkout em `/workspace` (o script usa o `halo/` do checkout, igual ao de `base_commit`: `git diff 71fadc48 HEAD -- halo scripts` vazio). Receita: `train/inkling2-mini-genui-sft.yaml`, seed 42.

- O comando treina a época inteira (712 passos), salva a cada 107 e faz o merge do `checkpoint-642`. Ele não para no 642: parar antes mudaria o scheduler cosine e daria outros pesos.
- `run_all.sh` e `run_dpo.sh` ficam no repo como registro da rodada de DPO.
- Enquanto o dataset `Lucasllfs/inkling-ui-data` for privado, o comando precisa de `HF_TOKEN`. Para o rerun sem token ele tem de estar público.

## 2. Modelo no HF (privado)

`Lucasllfs/inkling-2-mini-openui`: raiz = merge para o vLLM, `adapter/` = LoRA do `checkpoint-642`, `README.md` = card (`MODEL_CARD.md`). Upload no commit `e7603bf9` (`train/logs/repro_final_upload.log`).

- Merge verificado: 1.178 tensores idênticos, 120 fundidos, 13 arquivos idênticos, 0 problemas (`train/logs/repro_final_merge_verify.log`).
- Os sha256 no Hub são os do job (`train/logs/repro_final_sha256.txt`).
- O repo ainda guarda as pastas `sft1/`, `dpo1/`, `dpo2/` e `dpo_smoke2/` (checkpoints e estado do otimizador). Se ele virar público como está, elas vão junto.

## 3. Eval final (modelo congelado)

Job `final_642` (`6b186020`, commit `6428713c`, 1× RTX PRO 6000, imagem vLLM por digest). O nosso modelo foi servido pelo ID do Hub com a mesma linha do `finetune.eval_command`. Resultados em `eval/results/final/`; relatórios em `report_ours.md`, `report_ours_real.md` e `report_new_seed.md`. Os baselines vêm de `eval/results/{base,base_real}/` (S2). Os itens das seeds 0–2 são os que o gerador produz para essas seeds, os mesmos do baseline.

### a) Itens do gerador, seeds 0, 1 e 2 (média ± dp)

| | base, gatilho | base, oficial | **642, gatilho** |
|---|---|---|---|
| UI Score | 0,0598 ± 0,0014 | 0,7549 ± 0,0128 | **0,7481 ± 0,0310** |
| famílias vistas | 0,0789 | 0,7495 | 0,8003 |
| famílias reservadas | 0,0000 | 0,7717 | 0,5848 |
| conformidade de modo | 0,215 | 0,822 | 0,933 |
| Dado UI: válido | 0,000 | 0,960 | 0,824 |
| Dado UI: cobertura | — | 0,953 | 0,966 |
| Dado UI: fidelidade numérica | — | 0,983 | 0,987 |
| Dado UI: adequação de componente | — | 0,882 | 0,850 |

Por seed, o 642 fez 0,7836 / 0,7339 / 0,7267 e o base com o oficial 0,7604 / 0,7640 / 0,7403.

**Leitura.** Contra o base com o mesmo gatilho, a diferença é grande. Contra o base com o prompt oficial, o 642 **não fica acima** no total: 0,007 abaixo, dentro do desvio entre seeds do 642. Ele fica acima nas famílias vistas e bem abaixo nas reservadas. A meta de qualidade pelo menos igual à do base com o prompt completo não foi demonstrada nestes itens. A sonda de validação (`S4_TRAIN.md`) mostrava o 642 à frente, mas ela só tem famílias de treino.

Famílias reservadas, 642 contra base + oficial (média das 3 seeds, `summary.json`): `quiz_flashcards` 0,141 × 0,782; `package_tracking` 0,562 × 0,898; `recipe` 0,773 × 0,581; `sports_stats` 0,862 × 0,826. Entre as vistas, as maiores perdas são `info_collection_form` (0,319 × 0,792), `travel_itinerary` (0,657 × 0,944) e `user_data_viz` (0,609 × 0,826).

### b) Itens reais (150, 3 seeds de amostragem)

| | base, gatilho | base, oficial | base, teacher_v2 | **642, gatilho** |
|---|---|---|---|---|
| UI Score | 0,0000 ± 0,0000 | 0,6065 ± 0,0068 | 0,7138 ± 0,0209 | **0,8194 ± 0,0267** |

As famílias dos itens reais são todas de treino. As URLs dos itens não estão no treino (`S2_EVAL.md`).

### c) Seed nova 20261213 (1 execução de cada)

| | base, gatilho | base, oficial | **642, gatilho** |
|---|---|---|---|
| UI Score (IC 95% bootstrap) | 0,0606 | 0,7557 (0,7145–0,7933) | **0,7105 (0,6719–0,7543)** |
| famílias vistas / reservadas | 0,080 / 0,000 | 0,740 / 0,806 | 0,773 / 0,514 |
| Tokens de prompt, mediana | 369 | 17.011 | 369 |

Nos itens novos o 642 fica 0,045 abaixo do base com o prompt oficial, com intervalos que se sobrepõem. O padrão é o das seeds 0–2.

### d) Suíte geral (sem gatilho, 3 seeds, já rodada em S4)

| | base | 642 | diferença |
|---|---|---|---|
| IFEval prompt strict | 0,9100 | 0,8971 | −0,0129 |
| MMLU-Pro (500) | 0,8273 | 0,8160 | −0,0113 |
| GSM8K (500) | 0,9700 | 0,9740 | +0,0040 |
| BFCL (300) | 0,8533 | 0,8222 | −0,0311 |

Fontes: `eval/results/{base,sft1-642}/general_seed{0,1,2}/summary.json`.

## Tempo do eval

De `eval/results/final/job_report_ours.json`, RTX PRO 6000, 396 itens por seed, amostragem e correção juntas:

- subida do vLLM, com o download do modelo do Hub: 344,1 s;
- seed 0: 466,3 s (inclui instalar as dependências do eval); seed 1: 267,8 s; seed 2: 316,7 s;
- uma seed por invocação, no pior caso: 810,4 s (13,5 min). Três seeds no mesmo servidor: 1.394,9 s (23 min). O limite é 2 h.

Comando (dentro da imagem vLLM, da raiz do repo):

```bash
python3 genui/eval/serve_and_eval.py --model Lucasllfs/inkling-2-mini-openui --work /tmp/genui-eval --sync-to /tmp/genui-eval-out --run "run_eval.sh --label ours --seed 0 --configs trigger"
```

Para o base: `--model thinkingmachines/Inkling-2-Mini` e `--label base`. Essa forma não fixa a revisão do base; o nosso job do base usou `fcd43a42` baixado antes.

## 4. Gravação da demo

`demo/examples.json` (formato em `demo/README.md`): os 64 pedidos, 642 com o gatilho e base com o prompt oficial, um pedido por vez. Contagens do próprio arquivo:

| Tipo | n | 642: com UI / válida | base + oficial: com UI / válida |
|---|---|---|---|
| UI | 54 | 50 / 47 | 50 / 50 |
| texto com gatilho (o certo é não ter UI) | 3 | 1 / 1 | 0 / 0 |
| turno que pede tool (chamaram a tool) | 2 | 2 chamadas | 2 chamadas |
| follow-up | 2 | 1 / 1 | 1 / 0 |
| sem gatilho (o certo é não ter UI) | 3 | 0 / 0 | 0 / 0 |

Medianas nos 61 pedidos com system prompt: TTFT 0,043 s × 0,115 s; latência total 6,98 s × 6,84 s; tokens de entrada 479 × 17.121; tokens de saída 932 × 814. O cache de prefixo do vLLM estava ligado, o que favorece o prompt longo no TTFT. Um pedido do 642 terminou sem resposta visível (`info_collection_form-008`).

## 5. Reprodução

Job `repro_final` (`6b185b2a`, commit `6428713c`, 1× H200). O código é o `git archive` do commit (checkout limpo, sem `.git`).

1. `SFT_CHECKPOINT=642 bash genui/train/run_sft.sh --max_steps=10`: rc 0. Com 10 passos não existe um `checkpoint-642` do próprio run, então o job copiou o do Hub para `run/` depois que o treino começou (o Halo recusa um `output_dir` não vazio na partida). O passo de merge do script fundiu esse checkpoint. Perdas nos passos 5 e 10: 0,4957 e 0,4655. Elas **não** batem com as do `sft1`, porque `--max_steps=10` encurta o warmup (lr 1,5e-4 no passo 5, contra 3,636e-5).
2. O mesmo comando, sem `SFT_CHECKPOINT`, com `--warmup_steps=22 --eval_strategy=no --save_strategy=no` (22 é o warmup do run completo):

| passo | `sft1_train.log` (perda / grad norm / lr) | reprodução |
|---|---|---|
| 5 | 0,5173 / 0,7943 / 3,636e-5 | 0,5173 / 0,7943 / 3,636e-5 |
| 10 | 0,5323 / 0,4062 / 8,182e-5 | 0,5323 / 0,4062 / 8,182e-5 |

Iguais em todas as casas que o log imprime. Logs: `train/logs/repro_final_{asis,warmup22}_train.log`. O segundo run termina com erro no merge, como esperado (não salva checkpoint).

Um primeiro job (`6b1859ce`) falhou em 74 s, antes de treinar, porque o `checkpoint-642` foi posto no `output_dir` antes da partida.

O treino completo de 712 passos não foi refeito nesta sessão.

### `run.minutes`

O manifesto registra **165 min**, o tempo do comando inteiro:

- preparação com o download do modelo: 102 s (log da reprodução);
- `train_runtime` de 1 a 712 com avaliações e saves: 9.740 s (5.835 s até o 428 em `sft1_train.log` + 3.905 s da retomada em `sft1_resume428_train.log`);
- merge: menos de 39 s.

Só até o passo 642 mais o merge seriam cerca de 147 min (8.755 s + merge). Não usamos esse número porque o comando continua até o 712.

## Custos

US$ 4,64 de GPU nesta sessão, a preço de lista, contra o teto de US$ 15 (`train/logs/hfjobs_costs_final.json`; detalhe em `COSTS.md`).

## 6. Manifesto

`competition/submission.yaml` e `competition/SUBMISSION.md` preenchidos, `final_review: false`, nada publicado. O YAML parseia e tem exatamente as chaves do template do tip de `competition`.

- `result`: baseline = base com o gatilho (0,0598); value = 642 com o gatilho (0,7481). A comparação com o base + prompt oficial está em `notes`.
- Em branco, para depois: `writeup`, `finetune.post`, `trajectories`, `partner_tracks` (e a seção `partner`).
- Para o Lucas confirmar: `builds_on`, `agents`, o nome do branch no fork público (`ft-inkling-genui`) e se entra em alguma trilha de parceiro.

## Adendo (12 dez 2026): espelho fora do HF

Em 10/dez o HF bloqueou a conta `Lucasllfs`; ela foi reativada em 12/dez, mas o modelo, o dataset e o Space seguem `disabled` (`resolve` dá 401 sem token; teste às 18:01 UTC). Nada foi enviado ao HF depois disso.

- **Espelho:** Release `genui-final` do fork público (`https://github.com/Lucasllfs/halo/releases/tag/genui-final`), com o adaptador do `checkpoint-642`, o `sft_v1` (train e validation), o dataset inteiro na revisão `fbf03228` (171 arquivos, cada um casado pelo hash do Hub com uma cópia local), os dois cards, a cópia do site do Space e `release/MANIFEST.sha256`.
- **Conferência:** `sft_v1/train.jsonl` e `validation.jsonl` baixados da revisão `7705ce28` (com token, só leitura) têm o mesmo sha256 da cópia local. `fetch_artifacts.py stream-verify` refez o merge com o base público `fcd43a42` passando em streaming, sem gravar o modelo: `model-00001-of-00001.safetensors` `301b2e81…` e `mtp.safetensors` `7c3b6513…`, iguais a `train/logs/repro_final_sha256.txt` (`train/logs/mirror_stream_verify.json`).
- **Merge independente do BLAS:** a primeira tentativa no Mac deu `5afd6d20…` (`train/logs/mirror_stream_verify_blas_matmul.json`). Num tensor da camada 0 (`wq_du`), 8 de 7.077.888 elementos arredondavam para outro bf16: o `b @ a` do Accelerate soma em outra ordem. `merge_attn_lora.py` passou a somar os termos de posto 1 em ordem, em fp32, o que reproduz o tensor do Hub sem diferença; o teste novo falha com o `b @ a` antigo.
- **Comandos sem o HF da conta:** `genui/tools/fetch_artifacts.py` (adaptador, dataset, modelo), `genui/eval/eval_from_artifacts.py` (refaz o modelo e chama `serve_and_eval.py` com o diretório local) e `GENUI_ARTIFACTS_URL` no `run_sft.sh`. Testados sem GPU: o fetch por URL local, a recusa de arquivo adulterado e o merge em streaming. **Não testados:** o `eval_from_artifacts.py` servindo no vLLM e o `run_sft.sh` com o espelho.

## Adendo (13 dez 2026): republicação no HF

Às 17:56 UTC os três repos originais seguiam `disabled`, sem resposta do HF. Antes do upload, o Lucas avisou o HF no caso N5KXZL-LVD05 (cópia para halo@whitecircle.ai) e o mesmo conteúdo foi republicado, do Mac e sem Jobs, em repos públicos novos:

- modelo `Lucasllfs/inkling-2-mini-intelligent-ui` (commit `0974ed1f`): o adaptador `68240ce5…`, `adapter_config.json`, `genui_merge.json` e o card. O modelo fundido (19,5 GB) não foi reenviado; `fetch_artifacts.py model` o refaz e confere o sha256;
- dataset `Lucasllfs/intelligent-ui-data` (commit `9da89fea`): os 171 arquivos da revisão `fbf03228`, só o card novo;
- Space `Lucasllfs/intelligent-ui` (commit `495e4b71`): o site refeito com os links novos.

Os 181 arquivos baixados sem token têm o sha256 esperado (`backup/republish/upload_hf.py verify`: ok 181, bad 0). Na Release `genui-final` foram trocados os dois cards, `writeup-site.tar.gz` e `MANIFEST.sha256`; os 10 arquivos conferem sem token. O manifesto passou ao caminho B: `eval_command` e `run.command` buscam o adaptador e os dados na Release.

**Teste em GPU (13 dez, S6d):** o `finetune.eval_command` do commit `344631ef` rodou inteiro num RTX PRO 6000 (job `6b1f2164`), com o vLLM ouvindo em 127.0.0.1 em vez de 0.0.0.0 (wrapper fora do checkout, ver o log), refez o modelo a partir da Release com o sha256 do modelo avaliado e deu UI Score 0,7432 na seed 0 (0,7836 no `final_642`), e o `run.command` com `--max_steps=10` e `SFT_CHECKPOINT=10` rodou num H200 (job `6b1f2516`): dados da Release com o sha256 certo, 10 passos e merge concluído (`train/logs/s6d_mirror_gpu_check.log`).
