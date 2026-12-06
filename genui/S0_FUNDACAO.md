# S0 — Fundação dos dados (05–06/dez/2026)

Sessão S0 do track `ft-inkling`. Objetivo: prompt congelado, validador, taxonomia e o primeiro conjunto completo de dados de treino. O Lucas autorizou a sessão a rodar sozinha durante a madrugada. Todo número abaixo aponta o arquivo de onde vem; as pastas `genui/data/runs/*` estão no dataset **privado** `Lucasllfs/inkling-ui-data` (HF, commit `b1b87079`), não no git.

## Pendências do Lucas (antes de qualquer push)

1. **Rotacionar as três chaves** (Nebius, OpenRouter, HF). Elas foram coladas no chat desta sessão, e a sessão vira trajetória pública. Depois de rotacionar, atualizar o `.env`.
2. **Acknowledgment do AGENTS.md** ("sim" explícito), a registrar em `competition/SUBMISSION.md`. Até lá os commits ficam só locais: **nada foi enviado por push** (branch `ft-inkling-genui`).
3. **Ok na linha-gatilho** (`genui/prompt/trigger.txt`).
4. **`modal setup`** no Mac: não há `~/.modal.toml` nem CLI. Sem isso o S1 não sobe GPU.
5. **Crédito na OpenRouter.** Restam ~US$ 0,52 do limite de US$ 10 da chave. Novas amostras vão para o vLLM no Modal, como previsto.

## A. Setup

- Setup checks do AGENTS.md: todos passaram. Sem mudança de regras na ponta do `competition`. O fork `Lucasllfs/halo` existe e é público. **Acknowledgment pendente** (item 2).
- Branch `ft-inkling-genui`; `competition/submission.yaml` com `track: ft-inkling`, título provisório e `base_commit`.
- `.env`: `HF_TOKEN`, `NEBIUS_API_KEY` e `OPENROUTER_API_KEY` presentes; `BASETEN_API_KEY` e `WHITECIRCLE_API_KEY` ausentes. Conferido sem imprimir valores.

## B. Fundação

### Prompt congelado (`genui/prompt/`)

- Versões fixadas: `@openuidev/lang-core` 1.2.1, `react-lang` 1.2.1 e `react-ui` 0.20.3 (`prompt_meta.json`, `tools/openui/package-lock.json`). Telemetria desligada; nunca `cloud: true`.
- Biblioteca: `openuiChatLibrary` + `openuiChatPromptOptions`, com `inlineMode: true`. Raiz `Card`, 84 componentes.
- Tamanho, medido com o tokenizer do Inkling 2 Mini (revisão `fcd43a42`; só os arquivos do tokenizer):

  | Variante | Caracteres | Tokens |
  |---|---|---|
  | Chat inline (`openui_system_prompt.txt`) | 54.342 | 16.660 |
  | Biblioteca completa inline (`*.full_inline*`, raiz `Stack`) | 37.103 | 10.946 |

- Gatilho proposto: `OpenUI mode: when an interface helps, answer with an openui-lang block.` (18 tokens).

### Validador (`genui/eval/validator/`)

- Usa `createParser` do lang-core com o JSON schema da biblioteca, empacotado com esbuild em `openui_validate.mjs`. O wrapper Python é `openui_validator.py`.
- Saída: `{valid, strict_valid, fatal, errors, components, literals, ...}`. Aceita `base` para validar um patch de edição mesclado ao programa anterior (`mergeStatements`).
- Testes (`test_result.json`): fixtures `spec/fixtures/1.0` do repo OpenUI 53/53; casos escritos à mão 8/8.

### Taxonomia (`genui/data/families.yaml`)

28 famílias, cada uma com descrição, slots de componente esperados, schema OpenAI das tools e split.

| Grupo | Treino | Só eval (nunca gerado para treino) |
|---|---|---|
| Com tool (17) | web_search, weather_forecast, stock_market, flight_search, product_search, hotel_search, calendar_agenda, expense_tracker, database_query, local_places, news_feed, fitness_health, currency_crypto, project_tasks, inbox_messages | package_tracking, sports_stats |
| Sem tool (10) | comparison, concept_explainer, how_to_guide, travel_itinerary, info_collection_form, text_summary, user_data_viz, planning_calculator | recipe, quiz_flashcards |
| Texto (1) | text_only (o gatilho está ligado, mas a resposta certa é texto) | |

Um regex de tópicos reservados (`clean_scenarios.RESERVED_RE`: receita, quiz, flashcard, rastreio, placar etc.) remove esses assuntos de **todas** as linhas de treino, inclusive do replay. Foram removidas 4 linhas do smoltalk que pediam receitas (`runs/sft_v0/stats.json`, `dropped_reserved_topic`).

## C. Dados

### Como os dados são feitos

1. **Cenários** (Nebius, `gen_scenarios.py`): pedido de chat realista, tools no formato OpenAI, `tool_calls` e `tool_results` mockados, `required_facts`, componentes esperados e follow-ups. A variedade vem de persona, estilo, complexidade e idioma (~15% pt). Há também APIs variantes (40% das famílias com tool), casos de borda (resultado vazio, erro ou parcial) e tools distratoras.
2. **Limpeza** (`clean_scenarios.py`):
   - schema de tool válido;
   - chamadas casando com o schema e resultados casando com as chamadas;
   - tópicos reservados fora;
   - dedup por 5-gramas entre os geradores.
3. **Professor = o próprio Inkling 2 Mini** (auto-destilação), via OpenRouter, provedor `primeintellect/flex` fixado e sem fallback, esforço `low`.
4. **Filtros determinísticos** (`analyze_samples.py` + `eval/metrics.py`), todos obrigatórios:
   - modo correto (UI × texto);
   - UI válida no parser;
   - fidelidade numérica ≥ 0,95 (números das tools ou do texto colado, ou derivações simples deles);
   - URLs só da conversa;
   - cobertura dos fatos ≥ 0,5;
   - adequação de componente ≥ 0,5;
   - sem raciocínio vazado.
5. **Seleção:** melhor amostra aprovada por cenário. O aluno vê **só o gatilho** no lugar do prompt (`assemble_sft.py`).

### Geradores de cenário

Piloto com 48 cenários por modelo (`runs/pilot/*`):

| Modelo | Cenários aproveitados | US$ | US$/1k |
|---|---|---|---|
| MiniMax-M3.1-Flash | 38 | 0,0259 | ≈ 0,68 |
| DeepSeek-V4.1-Flash | 36 | 0,1020 | ≈ 2,83 |
| GLM-5.3-Flash | 24 | 0,0616 | ≈ 2,57 |

O GLM foi descartado: estourava `max_tokens` no raciocínio e metade do JSON vinha ruim. Para diversidade de gerador, o run completo usou MiniMax, DeepSeek e Nemotron-3-Super (este depois de um piloto de 24 cenários em `runs/pilot/topup_*`).

Run completo (`runs/full/*`; limpeza em `runs/clean/scenarios.report.json`):

- 8.640 cenários gerados → **8.433 limpos**.
  - Por gerador: MiniMax 3.769, DeepSeek 3.034, Nemotron 1.630.
  - Por grupo: tool 4.608, sem tool 2.796, texto 1.029.
  - Por idioma: en 7.125, pt 1.308.
  - Casos de borda: 131 vazio, 106 erro, 126 parcial.
  - Modo das tools: 2.892 canônico, 1.716 com API variante.
- Principais descartes da limpeza: 94 com `parameters` sem schema de objeto e 39 por tópico reservado.

### Escolha do professor: prompt oficial vs. prompt de geração

- **Piloto de esforço** (`runs/sample_pilot/summary.json`; prompt oficial, 100 cenários × 4 amostras):

  | Métrica | `none` | `low` |
  |---|---|---|
  | Aprovação | 0,636 | 0,673 |
  | Cenários com ≥ 1 aprovada | 0,852 | 0,875 |

  Decisão: esforço `low`.
- **Baselines do modelo base** (`runs/sample_pilot/summary_baselines.json`, 2 amostras por cenário):

  | Configuração | UI válida | Modo correto |
  |---|---|---|
  | Só o gatilho | 0,0 | 0,335 |
  | Sem system | 0,0 | 0,205 |

  Com só o gatilho, o modelo inventa uma sintaxe tipo XML dentro da cerca. É isso que o fine-tune precisa ensinar.
- **A/B pareado** (`runs/sample_pilot/summary_teacher_ab.json`, 100 cenários): prompt oficial puro vs. `teacher_prompt_v1.txt` (o prompt oficial + 3 regras de app de chat: quando usar UI, sempre cercar, nunca inventar dados).

  | Métrica | Oficial | `teacher_prompt_v1` |
  |---|---|---|
  | Aprovação | 0,58 | 0,71 |
  | Modo correto | 0,74 | 0,88 |
  | Cerca quando há código | 0,47 | 1,00 |
  | UI válida | 0,66 | 0,82 |

  Decisão: amostrar com `teacher_prompt_v1`. **O baseline do eval continua sendo o prompt oficial puro**; as regras extras são só de geração de dados e devem ser declaradas no writeup.

### Amostragem completa

Primeira rodada (`runs/samples/teacher_v1_low_flex.summary.json`, n = 8.431 amostras):

| Métrica | Valor |
|---|---|
| Aprovação | 0,678 (tool 0,673 · sem tool 0,596 · texto 0,925) |
| Modo correto | 0,876 |
| UI válida | 0,839 |
| Fidelidade numérica | 0,971 |
| Cobertura de fatos | 0,768 |
| Vazamento de raciocínio | 0,027 |
| Tokens de saída (mediana / p90) | 944 / 1.780 |
| US$ por amostra | 0,000623 |

Motivos de reprovação (o primeiro que falha; `runs/samples/teacher_v1_low_flex.fail_reasons.txt`):

| Motivo | Fração das amostras |
|---|---|
| Modo errado | 0,124 |
| Fidelidade numérica | 0,068 |
| Adequação de componente | 0,053 |
| UI inválida | 0,027 |
| Raciocínio vazado | 0,025 |
| Cobertura | 0,020 |
| URL fora da conversa | 0,005 |

No grupo tool, a maior parte do "modo errado" (582 de 626) é o modelo **chamando outra tool** depois dos resultados. São turnos multi-passo, deixados de fora por ora.

Segunda tentativa nos cenários sem aprovação (`runs/samples/teacher_v1_retry1_low_flex.summary.json`): 2.165 de 2.712 reamostrados antes do teto de US$ 1,4, com aprovação de 0,298. Cenários com pelo menos uma amostra aprovada: **6.378 de 8.433** (inclui as 1.309 amostras do prompt oficial em `samples/full_prompt_low_flex.jsonl`).

### Turnos extras

- **Chamada de tool em modo UI** (`runs/turns/toolcall_low_flex.jsonl`): o modelo chamou tool válida em 671 de 700 cenários.
- **Follow-ups** (`runs/turns/followup_low_flex.jsonl`, 1.085), construídos sobre um primeiro turno aprovado:

  | Tipo | Critério | Aceitos |
  |---|---|---|
  | Edição | patch inline válido depois do merge com o programa anterior | 334 |
  | Pergunta | resposta em texto | 330 |
  | Clique | UI válida ou texto | 235 |
  | Envio de formulário | | 14 |

  Turnos que chamam tool de novo ficaram de fora. Mediana do patch de edição: 42% das linhas do programa original.
- **Replay sem gatilho** (`runs/replay/`): 1.600 prompts, todos respondidos pelo próprio modelo base com esforço `high`.
  - Do smoltalk @5feaf2fd: magpie-ultra, everyday-conversations, self-oss-instruct, numina-cot (sem gsm8k/math) e systemchats.
  - Mais 300 turnos de tool nativos.
  - 1.280 aproveitados (descartados os cortados por tamanho e as 4 receitas).

### Conjunto SFT v0 (`runs/sft_v0/`, `stats.json`)

**9.242 linhas**: 8.752 de treino e 490 de validação (5% determinístico por id de cenário; serve para escolher checkpoint, não é o eval).

| Tipo | Linhas |
|---|---|
| UI (primeiro turno) | 5.436 |
| Texto com gatilho | 942 |
| Chamada de tool | 671 |
| Follow-up | 913 |
| Replay sem gatilho | 1.280 (13,9%) |

- Idioma: en 8.009, pt 1.237. Toda família de treino tem entre 140 e 336 linhas de UI.
- Todas as linhas passam pelo chat template do Inkling sem erro (`runs/sft_v0/template_check.txt`). Tamanho em tokens (prompt + alvo):

  | Tipo | Mediana | p95 | Máximo |
  |---|---|---|---|
  | UI | 1.755 | 3.636 | 10.516 |
  | Follow-up | 2.205 | 4.274 | 10.932 |

  Total de 13,76 M tokens; 2 linhas passam de 8.192.
- Cada linha guarda `reasoning` (o raciocínio do professor), `teacher_system` e `reasoning_effort`. O S3 decide se treina com o raciocínio.
- Normalização única dos alvos: programa sem cerca ganha ```` ```openui-lang ````. Os argumentos das tool calls ficam como objeto JSON, como o template do Inkling exige.

### Custos

Detalhe em `genui/COSTS.md`.

| Plataforma | US$ |
|---|---|
| Nebius | 17,05 (teto de 25) |
| OpenRouter | 9,47 (limite da chave: 10) |
| **Total** | **26,52** |

Sem GPU.

## Decisões a confirmar (registradas em `docs/05-implicacoes-e-decisoes.md` da central)

- Política de modo: UI sempre que estrutura ajuda; texto para saudação, fato de uma linha, reescrita curta e pergunta sobre a UI já mostrada. Isso difere do inline oficial, que manda texto para toda pergunta.
- Professor com `teacher_prompt_v1` (declarado); baseline do eval = prompt oficial puro.
- Fidelidade numérica também nas famílias com dados colados (`grounded: true` em `user_data_viz` e `text_summary`).

## Como acompanhar e retomar

Tudo é retomável: rodar o mesmo comando de novo pula o que já está feito. Os comandos exatos estão em `data/run_full_generation.sh` e nos `config.json` de cada run.

```bash
cd genui/data && set -a && . ../../.env && set +a
# cenários (um por gerador); depois limpar
../.venv/bin/python gen_scenarios.py --model <id> --n <N> --seed <s> --out runs/full/<nome> --cap-usd <teto>
../.venv/bin/python clean_scenarios.py --inputs runs/full/*/scenarios.jsonl --out runs/clean/scenarios.jsonl
# amostras do professor (OpenRouter, ou vLLM com --base-url/--api-key-env)
../.venv/bin/python sample_responses.py --scenarios runs/clean/scenarios.jsonl --system ../prompt/teacher_prompt_v1.txt \
  --system-label teacher_v1 --out runs/samples/teacher_v1_low_flex.jsonl --n-samples 1 --reasoning-effort low \
  --provider primeintellect/flex --cap-usd 6.0 --seed 3
../.venv/bin/python analyze_samples.py --scenarios runs/clean/scenarios.jsonl --samples runs/samples/teacher_v1_low_flex.jsonl \
  --out runs/samples/teacher_v1_low_flex.scored.jsonl
../.venv/bin/python select_unpassed.py --scenarios runs/clean/scenarios.jsonl \
  --scored runs/samples/teacher_v1_low_flex.scored.jsonl --out runs/samples/retry_round1.jsonl
# turnos extras, replay, montagem, upload
../.venv/bin/python build_turns.py toolcall|followup ...
../.venv/bin/python build_replay.py
../.venv/bin/python assemble_sft.py --scenarios runs/clean/scenarios.jsonl --out runs/sft_v0
../.venv/bin/python contamination_check.py --train runs/sft_v0/train.jsonl --eval <itens do eval> --out <relatório>
../.venv/bin/python upload_hf.py --repo Lucasllfs/inkling-ui-data
```

## Pendente para as próximas sessões

- **S1** (spike no Modal):
  - servir o Inkling 2 Mini no vLLM (`halo:vllm-0.1.dev25249`);
  - confirmar que `sample_responses.py --base-url` funciona contra ele;
  - completar a segunda tentativa (547 cenários) e somar mais amostras por cenário (rejection sampling com N > 1) sem custo de API.
- **S2** (eval): gerar os itens das famílias só-do-eval e rodar `contamination_check.py` contra `runs/sft_v0/train.jsonl`. Ainda não há itens do eval; a checagem só foi testada (100% de match consigo mesma; máximo de Jaccard 0,252 contra a validação).
- **S3** (treino):
  - decidir sobre o raciocínio nos alvos e o peso do replay (13,9% hoje; o plano previa ~20%);
  - decidir o que fazer com os 2 exemplos acima de 8.192 tokens;
  - adicionar turnos multi-passo (tool → tool → UI), hoje descartados.
- **Limitações conhecidas:**
  - cobertura de fatos e adequação de componente são heurísticas;
  - fidelidade numérica não reconhece contas de vários passos: numa medição sobre as primeiras amostras do professor, 48% das UIs de `user_data_viz` ficaram abaixo de 0,95, parte delas com a conta certa;
  - famílias sem tool e sem dados colados (explicações, roteiros) não têm checagem factual além do formato.
