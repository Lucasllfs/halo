# S5: site e writeup (08 dez 2026)

Caminhos relativos a `genui/`. Sem GPU e sem API paga. Nada foi tornado público.

## Space privado

**https://huggingface.co/spaces/Lucasllfs/inkling-ui** (estático, privado; abre com o login do Lucas).

## Versão 2 (08/dez, depois da revisão do Lucas)

Mudança de enquadramento, a pedido do Lucas: **Generative UI para modelos locais**.

- **Demo principal:** texto puro (base sem system prompt) × interface (nosso modelo, 18 tokens). A comparação com o prompt de 16.660 tokens abre num botão.
- **Texto puro:** não tínhamos essas respostas. Gravadas nos mesmos 64 pedidos via OpenRouter (`primeintellect/flex`), uma amostra cada, US$ 0,0051 (`demo/text_only.json`, `demo/record_text.py`). Sem TTFT nem latência, porque o servidor é outro.
- **Layout:** largura total, cartões arredondados, cabeçalho de cada lado separado, sem barra de rolagem interna (botão "Show full answer").
- **Seção 1** ampliada, com fontes lidas em 08/dez: [OpenAI, Intelligent UI](https://openai.com/index/gpt-6-for-everyone/), [Google Research, Generative UI](https://research.google/blog/generative-ui-a-rich-custom-visual-interactive-user-experience-for-any-prompt/), [Du et al. 2025](https://arxiv.org/abs/2510.05381), [Liu et al. 2023](https://arxiv.org/abs/2307.03172).
- **Limite do argumento:** não medimos que o prompt longo piora o Inkling 2 Mini, e no nosso eval ele vai bem (o de 37 mil tokens vai melhor ainda). O writeup diz isso e não afirma redução de alucinação.
- **Tom:** "on par" nos itens do gerador (0,7481 × 0,7549, dentro do desvio). As famílias reservadas continuam nas limitações.

## Preparado para a publicação (tudo ainda privado)

- Dataset: o Lucas liberou os trechos e imagens do Firecrawl. Varredura sem chaves e sem e-mails vindos da web; card atualizado (`fbf03228`).
- Modelo: card atualizado; `sft1/`, `dpo1/`, `dpo2/` e `dpo_smoke2/` saíram da ponta (`07a9d95b`). **Continuam no histórico**, na revisão `aa14226c6baaf72489809702d8eec88060fb822e`.
- Manifesto: `partner_tracks` = nebius, baseten, openrouter, firecrawl; seção 6 e `writeup` preenchidos; `final_review: false`. Modal ficou fora (só CPU).

## Conferência

Chromium headless nos 64 exemplos, nos três lados: nenhum painel vazio, nenhum crash; 9 erros marcados no nosso modelo, 6 no base com o prompt longo; o renderizador acusa erro em 3 UIs nossas. Os dados são fictícios, e a página faz pedidos externos de imagens e favicons.

## Falta o Lucas

1. Reescrever os trechos `[LUCAS: reescrever]` em `demo/site/writeup.md` (são três) e rodar `npm run build && python publish.py` em `demo/site/`.
2. Ler o writeup no Space.
3. Dar o ok explícito para publicar: Space, modelo, dataset e branch no fork público.
4. Publicar o post (`demo/x_post.txt`) e mandar o link, que entra em `finetune.post`.
5. Confirmar que as chaves coladas em sessões antigas foram trocadas.

## Depois do ok

Tornar públicos Space, modelo e dataset; `git push public ft-inkling-genui`; trajetórias (limpar segredos e e-mail, comprimir, subir); `final_review: true` depois de ler a seção 7 do manifesto com o Lucas.

Regras: a ponta do `competition` agora traz o prazo **13/dez 23:59 PT** (14/dez 07:59 UTC), o mesmo que já usávamos.
