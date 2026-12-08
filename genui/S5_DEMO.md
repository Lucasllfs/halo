# S5: site e writeup (08 dez 2026)

Caminhos relativos a `genui/`. Sem GPU e sem API paga. Nada foi tornado público.

## Space privado

**https://huggingface.co/spaces/Lucasllfs/inkling-ui** (estático, privado; abre com o login do Lucas).

Conferido em 08/dez no commit `db1dbf9e` do Space: sem token, a página e a API respondem 401.

## O que foi feito

- `demo/site/`: Vite + React sem backend, `@openuidev/react-lang` 1.2.1 e `react-ui` 0.20.3 (as versões do treino e do eval). Preto, branco e cinza; as UIs dos modelos são mostradas em escala de cinza. Build: 5 arquivos, 4,2 MB.
- Demo lado a lado com os 64 exemplos de `demo/examples.json`, código, raciocínio, tokens, TTFT e latência. Follow-ups são renderizados como patch do primeiro programa.
- Writeup em inglês, `demo/site/writeup.md`, nas 8 seções pedidas. Gráficos em `demo/site/src/results.js`.
- `demo/x_post.txt`: rascunho do post.
- `COSTS.md`: nova seção com os totais por plataforma, que são os números da tabela "Platforms used".

## Conferência no Space

Chromium headless no endereço do Space, percorrendo os 64 exemplos:

- 64 de 64 exibidos, nenhum painel vazio, nenhum crash do renderizador. Sem rolagem horizontal em 390 px.
- Erros do nosso modelo marcados: **9**. Do base + oficial: **6**. A marca olha só formato e decisão, contra o modo esperado do item.
- O renderizador acusa erro em 3 UIs, todas nossas (`package_tracking-013`, `info_collection_form-001`, `quiz_flashcards-017`). A mensagem aparece na página.
- Os dados são fictícios: imagens de `img.example.com` não carregam. A página faz pedidos externos (imagens e favicons do Google para os links), sem chave e sem login.

## Escolhas minhas, para o Lucas conferir

- O texto está em primeira pessoa ("I"), porque a participação é solo.
- O writeup diz que a regra de parada disparou no 428 e que mesmo assim o treino foi retomado.
- Inclui o baseline `teacher_v2` (0,895 nos itens do gerador, acima do nosso). Está no `S2_EVAL.md` e não estava no manifesto nem no card.
- O post cita 0,7481 × 0,7549 e as duas direções (melhor em dados reais, pior em famílias novas).

## Falta o Lucas

1. Reescrever os dois trechos `[LUCAS: reescrever]` em `demo/site/writeup.md` (abertura e "why it matters"), tirar as marcas, e rodar `npm run build && python publish.py` em `demo/site/`.
2. Ler o writeup inteiro no Space. Os números foram tirados dos relatórios.
3. Aprovar o post (`demo/x_post.txt`); o link entra depois que o Space for público.

## Antes de publicar (S6)

- Os links do writeup para o modelo, o dataset e o fork só abrem depois de tornados públicos; o branch `ft-inkling-genui` ainda não está no fork público.
- Dataset: decidir sobre a redistribuição dos trechos e imagens do Firecrawl (`S2_5_RICH.md`, Ressalvas).
- Repo do modelo: ainda guarda `sft1/`, `dpo1/`, `dpo2/` e `dpo_smoke2/` (`S4_FINAL.md`).
- Chaves coladas em chats de sessões anteriores (`S0_FUNDACAO.md`, `S1_SPIKE.md`): confirmar que foram trocadas antes de anexar as trajetórias.
- Manifesto: `writeup`, `finetune.post`, `trajectories`, `partner_tracks`. O Space entra em `writeup`.
- Regras: a ponta do `competition` mudou o prazo no próprio repo para **13/dez 23:59 PT** (14/dez 07:59 UTC), igual ao que já usávamos. O comentário do nosso `submission.yaml` ainda diz 10/dez.
