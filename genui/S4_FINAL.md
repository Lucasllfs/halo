# S4 final: receita, modelo, eval final, reprodução (08 dez 2026)

Caminhos relativos a `genui/`. Todo número aponta o arquivo ou log de onde vem.

## Decisão

Do Lucas, em 08/dez: o modelo final é o SFT, checkpoint 642 (`sft1/checkpoint-642`). O DPO (`dpo2`) não passou na regra de aceite e fica como resultado negativo (`S4_TRAIN.md`). Nada mais é treinado.

## Fixado antes de rodar o eval final

Escrito antes de qualquer resposta de modelo nos itens novos.

- **Seed nova do gerador: 20261213** (`eval-items-v3`), nunca usada antes. Itens em `eval/results/final/seed20261213/items.jsonl`: 396 (300 de famílias vistas, 96 das reservadas).
- **Dedup e contaminação** contra `sft_v1` train e validation (revisão `7705ce28`) e `dpo_v1/train` (revisão `d7cd8cbe`), 13.375 linhas: 0 sinalizados, 0 exatos, Jaccard máximo de 5-gramas 0,1667, cosseno máximo 0,9329 (`eval/results/final/seed20261213/{dedup,contamination}.json`). Os 396 itens são todos pontuados.
- **Demo:** 64 pedidos sorteados dos itens da seed nova por `demo/select_requests.py` (`demo/requests.jsonl`): 2 por família de UI (27 famílias; escolha do Lucas, que tinha pedido ~24), 3 de texto com gatilho, 2 turnos que pedem tool, 2 follow-ups e 3 sem gatilho. Todos são gravados e publicados no arquivo, acertem ou não.
