# S3: SFT v1 (07 dez 2026)

Caminhos relativos a `genui/`. Os dados (`data/runs/`) estão fora do git e no dataset privado.

## Para a S4 treinar

- Dados: `data/runs/sft_v1/{train,validation}.jsonl` (no HF: `Lucasllfs/inkling-ui-data`, pasta `sft_v1/`, revisão `7705ce2841ba2156fd7da9fd14b2e1c04951f997`, repositório privado).
- Config do Halo, além do modelo e do LoRA (exemplo completo em `train/smoke_v1/sft_v1_smoke.yaml`):

```yaml
conversation_field: messages
tools_field: tools
reasoning_effort_field: reasoning_effort
assistant_message_template: "<|message_model|>"
train_on_last_assistant_only: true
packing: true
max_length: 8192
```

- **Rodar o Halo deste checkout, não o `/workspace` da imagem.** Na imagem `hopper-1.3.0`, só o último trecho do turno do Inkling entra na loss: o raciocínio fica mascarado nas 12.199 linhas (`data/results/sft_v1/labels_report_release_image.json`). Com o código do branch, todas treinam raciocínio e resposta (`data/results/sft_v1/labels_report_repo.json`). `tools/hfjobs.py train` já copia `halo/` e `scripts/` para o job.
- `train_on_last_assistant_only: true` é necessário: os turnos de histórico não têm raciocínio, e com o padrão o modelo aprenderia a não raciocinar.
- `tools` e `function.arguments` são **texto JSON**. Guardados como número em coluna aninhada, o `datasets` altera floats (0.35 virou 0.35000000000000003 no v0).

## O que foi feito

`data/assemble_sft.py` (estendido) lê todas as candidatas, repontua com a régua de `eval/` e os filtros de `data/analyze_samples.py` e monta o v1. Candidatas e aprovadas (`data/results/sft_v1/stats.json`, `counters`):

| Rodada | Candidatas | Aprovadas |
|---|---|---|
| S0 | 11.905 | 7.195 |
| S1 | 10.073 | 8.106 |
| S2.5 | 17.108 | 13.192 |

### Critério de escolha (para o writeup)
Uma resposta por cenário, a mais rica entre as aprovadas. Aprovada = passa nos filtros, termina com `stop`, sem tool call, sem autocorreção no texto e com raciocínio. Desempate, nesta ordem: usa imagem quando o dado tem imagem; mais itens do resultado mostrados; cobertura; mais componentes distintos; `ui_score`; raciocínio que não cita o prompt; resposta mais curta. Os dois últimos são desempates meus, além dos pedidos.

- Cenário enriquecido na S2.5: a linha de UI vem só da versão nova. 159 cenários enriquecidos não têm nenhuma aprovada e ficaram sem linha de UI.

### Limpeza
| Descarte | Linhas | Fonte |
|---|---|---|
| acima de 8.192 tokens (4 ui, 2 followup; 0,049%) | 6 | `stats.json` |
| receita culinária | 6 | `stats.json` |
| rastreio de pacote | 1 | `stats.json` |
| URL de item real do eval | 1 | `stats.json` |
| sinalizadas pelo dedup | 2 | `stats.json`, `excluded_scenarios.json` |

- O filtro de temas reservados (`data/reserved.py`) também cobre estatísticas esportivas, a quarta família reservada, e não trata "receita" no sentido de faturamento como culinária.
- Split por cenário base: 0 cenários nos dois lados (inclusive `stock_market-10e4f1e911a6` e `currency_crypto-737a4a537426`, agora só na validação).
- Dedup e contaminação contra os seeds 0–2 e `eval/real/items.jsonl`: o `dedup.py` sinalizou 6 pares contra 2 cenários `user_data_viz` (CSV, embedding dominado por dígitos), que saíram. Depois disso, 0 sinalizados nos quatro relatórios (`data/results/sft_v1/{dedup,contamination}_{gen_seeds,real}.json`).
- Replay sem gatilho: 2.403 linhas (19,7%), 396 com tool call nativa. É tudo o que passou; a meta de 20% pedia 2.449. Saíram 100 com raciocínio cortado ou ausente e 25 vazias ou com chamada inválida.

### Raciocínio nos alvos
Todas as linhas levam `reasoning_content`. Notas que apontavam para o prompt do professor foram reescritas (`data/rewrite_reasoning.py`): **2.491 linhas** (`data/results/sft_v1/rewrite_rows.json`).

| Como | Linhas |
|---|---|
| `openai/gpt-oss-120b` | 1.922 |
| só regex | 199 |
| `Qwen3-30B-A3B` | 191 |
| frases que citavam removidas | 144 |
| removidas + uma frase com a decisão | 34 |
| frase fixa | 1 |

- É mais que a estimativa do briefing (~1.050 no v0 e ~94 na S2.5): o detector (`data/cite.py`) pega mais variações e também trechos de 7 palavras copiados do prompt (112 linhas só por isso, `data/results/sft_v1/rewrite_triggers.json`).
- A reescrita do modelo só é aceita se nada cita o prompt e se um segundo modelo lê nela a mesma decisão (interface, texto ou tool) da resposta da linha.
- Na auditoria final, 0 linhas citam regras (`stats.json`, `reasoning_still_citing`).

### Formato e conferências
- Linhas com gatilho: `trigger.txt` como system, esforço `low` (`Thinking effort level: 0.2`). Replay: sem system, esforço `high` (0,9). Tools declaradas como o eval manda, também nas respostas da S2.5 geradas sem elas.
- O prompt que o vLLM monta é igual, token a token, ao render local nos 9 casos testados (`data/results/sft_v1/render_check.json`).
- Rótulos conferidos nas 12.199 linhas com o `chat_render` e o collator do Halo: render igual, tools declaradas, linha de esforço certa, alvo = turno final inteiro com raciocínio. 0 problemas (`data/results/sft_v1/labels_report_repo.json`; 12.706.744 dos 24.565.070 tokens entram na loss).

## Números

12.199 linhas: **11.561 train, 638 validation** (`data/results/sft_v1/stats.json`).

| Tipo | S0 | S1 | S2.5 | Total | v0 |
|---|---|---|---|---|---|
| ui | 2.483 | 899 | 3.856 | 7.238 | 5.436 |
| text | 646 | 330 | — | 976 | 942 |
| toolcall | 671 | — | — | 671 | 671 |
| followup | 911 | — | — | 911 | 913 |
| replay | 1.522 | 881 | — | 2.403 | 1.280 |
| **total** | 6.233 | 2.110 | 3.856 | 12.199 | 9.242 |

- `followup` tem 2 a menos que o v0: as duas passam de 8.192 tokens.
- UI da S2.5: 1.270 de dados reais e 2.586 enriquecidas.
- Idiomas: 10.679 en, 1.520 pt.
- Imagem: 961 das 3.329 UIs cujos dados têm imagem a usam (28,9%).
- Tokens: 24.565.070 no total, mediana 1.898, máximo 8.006 por linha.

UI por família (`stats.json`, `ui_by_family`): web_search 624, news_feed 600, product_search 464, hotel_search 454, local_places 370, planning_calculator 338, project_tasks 331, stock_market 318, how_to_guide 302, travel_itinerary 285, currency_crypto 274, calendar_agenda 267, weather_forecast 263, inbox_messages 261, comparison 260, flight_search 257, text_summary 255, expense_tracker 252, fitness_health 249, database_query 234, concept_explainer 222, user_data_viz 218, info_collection_form 140.

**Uma época:** 23.248.031 tokens de treino ÷ 2.666 tokens/s (S1, 1× H200) = **2,42 h, US$ 12,11** a US$ 5/h, sem contar a subida do job. Com os dados do v1, os passos 3–20 do teste de fumaça deram ~2.620 tokens/s (`data/results/sft_v1/smoke_20/trainer_state.json`).

## Teste de fumaça
LoRA r16/alpha 32 na atenção (config da S1), dados v1, merge verificado nas duas rodadas (`merge_verify.log`: 1.178 tensores idênticos, 120 fundidos, 0 problemas) e vLLM na RTX PRO 6000. Os mesmos 25 pedidos, tirados da validação. Fontes: `data/results/sft_v1/{smoke_20,smoke_200}/report.json`; as respostas cruas estão no dataset privado, em `sft_v1/{smoke_20,smoke_200}/responses.jsonl`.

Como aos 20 passos nenhuma UI nova passou no validador, rodei também 200 passos (1.627.939 tokens, ~7% de uma época) para separar bug de formato de falta de treino. Essa segunda rodada foi decisão minha, dentro do teto de GPU.

| Pedidos | 20 passos | 200 passos |
|---|---|---|
| Chat sem gatilho com raciocínio (11) | 11 | 11 |
| Chat com tool, sem gatilho: chamou a tool (2) | 2 | 2 |
| UI com gatilho: respondeu com bloco openui-lang (8) | 8 | 8 |
| **UI com gatilho: bloco válido (8)** | **0** | **2** |
| Pedido de texto com gatilho: respondeu em texto (2) | 0 | 1 |
| Tool call com gatilho: chamou a tool (2) | 2 | 2 |
| Follow-up de edição: UI válida (1) | 1 | 1 |
| Raciocínio que menciona o gatilho ou regras (25) | 1 | 1 |

1. **O chat comum continua raciocinando:** sim, nas duas rodadas.
2. **Com o gatilho sai UI válida:** em parte. A sintaxe openui-lang já sai aos 20 passos, mas os erros são de biblioteca: componente inexistente, argumento de tipo errado ou a mais. Não achei bug de formato (render, rótulos e merge conferidos, e a validade subiu com mais passos), mas 2 de 8 não prova que o treino completo chega lá. Os erros de componente inexistente caíram de 19 para 8; os de tipo e de argumentos a mais subiram (14 → 19 e 6 → 11).
3. **O raciocínio não cita regras:** nenhuma menção ao prompt do professor. A única ocorrência, nas duas rodadas, é o modelo citando a própria linha do gatilho, que ele vê ("openui-lang mode says…"). Nenhuma linha do treino contém "openui mode" no raciocínio.

## Entrega
- Visualizador: 30 linhas de UI do v1 já sorteadas. Abrir, a partir da raiz do repo: `sh genui/tools/viewer/run.sh -n 30` (porta 8000).
- Pares para DPO: **2.107** em `data/runs/pairs_v1.jsonl` (2.061 ui, 46 text; 2.005 train, 102 validation), já renderizados como texto. Escolhida = a do SFT; rejeitada = a reprovada de menor `ui_score` da mesma rodada.
- Eval: baselines `teacher_v2` e dados reais, e a correção da régua, em `S2_EVAL.md`.

## Custos
Ver `COSTS.md`, seção S3.

## Pendências
- **S4: conferir a validade cedo.** Antes de gastar a época inteira (ou várias), medir a validade numa parte da validação. Se estacionar, rever rank ou módulos do LoRA.
- **Reprodução fora do nosso job:** a imagem 1.3.0 não treina o raciocínio do Inkling; o código do branch `competition` treina. O README da submissão precisa mandar rodar o checkout, e vale confirmar com a organização com qual código eles retreinam.
- A régua zera o item de UI inválida também em fidelidade e adequação, não só em cobertura (`S2_EVAL.md`). Se for revertido, tem que ser antes de existir resultado treinado; repontuar não usa GPU.
- Replay ficou em 19,7%, não 20%: acabou o que havia aprovado.
- O tempo de eval do nosso modelo ainda não foi medido.
