"""Rows that build one of the eval-only things (package tracking, sports stats, a culinary recipe, a quiz or
flashcards), kept out of training. "receita" in Portuguese is also revenue, so it needs a culinary neighbour; a
passing mention ("recipe for success", a "quiz me" suggestion chip) is not building one."""

import re

_FOOD = (r"(?:ingredientes?|preparo|cozinh\w+|assar|forno|refog\w+|bolo|torta|massa|molho|sopa|salada|jantar|almo[cç]o|"
         r"sobremesa|prato|frango|arroz|feij[aã]o|p[aã]o|doce|vegetarian\w*|vegan\w*|xícaras?|colheres?)")
REQUEST = {
    "recipe": re.compile(
        r"\brecipes?\b(?!\s+for\s+(?:success|disaster|failure|trouble))|\breceta[s]? de\b|"
        rf"\breceitas?\b(?=.{{0,60}}?\b{_FOOD}\b)|\b{_FOOD}\b(?=.{{0,60}}?\breceitas?\b)", re.I | re.S),
    "quiz": re.compile(
        r"\bquiz (?:me|us)\b|\btest me on\b|\bme (?:testa|teste) (?:sobre|em|com)\b|"
        r"\b(?:make|create|build|write|generate|give me|prepare|monta|monte|faz|faça|cria|crie|gera|gere)\b"
        r"[^.?!\n]{0,60}\b(?:quiz(?:zes)?|flash ?cards?|multiple[- ]choice (?:questions|test)|perguntas de m[uú]ltipla escolha)\b",
        re.I),
    "tracking": re.compile(
        r"\btracking (?:number|code)\b|\btrack (?:my|the|this|our) (?:\w+ )?(?:order|package|parcel|shipment|delivery)\b|"
        r"\bwhere(?:'s| is) (?:my|the) (?:order|package|parcel|shipment|delivery)\b|"
        r"\b(?:rastrear|rastreio|rastreamento)\b[^.?!\n]{0,30}\b(?:pedido|pacote|encomenda|entrega)\b|"
        r"\bc[oó]digo de rastreio\b|\bcad[eê] (?:o |a )?(?:meu|minha) (?:pedido|pacote|encomenda)\b", re.I),
    "sports": re.compile(
        r"\b(?:league|conference|division) (?:table|standings)\b|\b(?:current|latest) standings\b|\bplayer stats\b|"
        r"\bbox score\b|\bclassifica[cç][aã]o do (?:campeonato|brasileir[aã]o)\b|\btabela do (?:campeonato|brasileir[aã]o)\b",
        re.I),
}
TOOL_NAME = re.compile(r"track_(?:package|parcel|shipment)|package_tracking|sports?_(?:stats|scores)|standings|"
                       r"recipe|flashcard|quiz", re.I)
ANSWER = {
    "recipe": re.compile(r"\b(?:Ingredients|Ingredientes)\b.{0,2500}?\b(?:Instructions|Directions|Method|Preparation|"
                         r"Modo de preparo|Preparo)\b", re.S),
    "quiz": re.compile(r"(?:CardHeader|InlineHeader|SectionHeader)\(\"[^\"]*\b(?:Quiz|Flash ?cards?)\b[^\"]*\"|"
                       r"^#{1,4} [^\n]*\b(?:Quiz|Flash ?cards?)\b|\b(?:Answer key|Gabarito)\b", re.M),
    "tracking": re.compile(r"\bTracking (?:number|#)\b.{0,2500}?\b(?:Out for delivery|In transit|Delivered)\b", re.S | re.I),
    "sports": re.compile(r"(?:CardHeader|InlineHeader)\(\"[^\"]*\bStandings\b[^\"]*\"", re.I),
}


def reserved_topic(messages, tools):
    """The eval-only topic a row builds, or None. Reads the user turns, the declared tools and the final answer."""
    for tool in tools or []:
        if TOOL_NAME.search(tool["function"]["name"]):
            return "tool:" + tool["function"]["name"]
    users = [m["content"] for m in messages if m["role"] == "user" and isinstance(m.get("content"), str)]
    for topic, rx in REQUEST.items():
        if any(rx.search(u) for u in users):
            return "request:" + topic
    last = messages[-1]
    if last["role"] == "assistant" and isinstance(last.get("content"), str):
        for topic, rx in ANSWER.items():
            if rx.search(last["content"]):
                return "answer:" + topic
    return None
