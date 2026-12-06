"""Programmatic eval item generator: no LLM, no API key, fully determined by --seed.

For every family in genui/data/families.yaml (the train families and the four reserved for the eval) it fills
hand-written EN/PT request templates, builds the tool calls with mocked results drawn at random, and writes the
structural answer key of each item:
  - required_facts: short strings whose atoms (numbers, capitalized names) a good answer must show
  - expected_slots: component-class slots (families.yaml `component_classes`) a good UI fills
  - expected_mode: "ui" or "text"

Training requests are written by LLMs (genui/data/gen_scenarios.py) in a long, persona-rich style; these
templates are a separate, short and direct distribution, and the reserved families (split: eval) never reach
training. Items keep the scenario fields the samplers and metrics already read (user_request, tools,
tool_calls, tool_results, group, family, today).

  python gen_items.py --seed 0 --out runs/items/seed0.jsonl [--per-family 12 --reserved-mult 2 --text-mult 2]
"""

import argparse
import json
import math
import random
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import load_taxonomy  # noqa: E402

GEN_VERSION = "eval-items-v3"
PT_SHARE = 0.2
EDGE_SHARE = 0.08  # tool items whose (last) tool call returns an error or nothing
WEEKDAY = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
WEEKDAY_PT = ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# ------------------------------------------------------------------------------------------------ word banks

CITIES = {  # city: (country, IATA)
    "Lisbon": ("PT", "LIS"), "Porto": ("PT", "OPO"), "Madrid": ("ES", "MAD"), "Barcelona": ("ES", "BCN"),
    "Berlin": ("DE", "BER"), "Munich": ("DE", "MUC"), "Amsterdam": ("NL", "AMS"), "Copenhagen": ("DK", "CPH"),
    "Vienna": ("AT", "VIE"), "Prague": ("CZ", "PRG"), "Dublin": ("IE", "DUB"), "Edinburgh": ("GB", "EDI"),
    "Montreal": ("CA", "YUL"), "Vancouver": ("CA", "YVR"), "Denver": ("US", "DEN"), "Austin": ("US", "AUS"),
    "Seattle": ("US", "SEA"), "Chicago": ("US", "ORD"), "Boston": ("US", "BOS"), "Mexico City": ("MX", "MEX"),
    "Bogotá": ("CO", "BOG"), "Santiago": ("CL", "SCL"), "Buenos Aires": ("AR", "EZE"), "São Paulo": ("BR", "GRU"),
    "Recife": ("BR", "REC"), "Salvador": ("BR", "SSA"), "Cape Town": ("ZA", "CPT"), "Nairobi": ("KE", "NBO"),
    "Istanbul": ("TR", "IST"), "Seoul": ("KR", "ICN"), "Osaka": ("JP", "KIX"), "Taipei": ("TW", "TPE"),
    "Singapore": ("SG", "SIN"), "Melbourne": ("AU", "MEL"), "Auckland": ("NZ", "AKL"), "Reykjavik": ("IS", "KEF"),
}
# Cities whose name a Portuguese answer keeps as-is (facts must not depend on a translation).
SAME_IN_PT = ["Madrid", "Barcelona", "Porto", "Montreal", "Vancouver", "Denver", "Austin", "Seattle", "Chicago", "Boston",
              "Bogotá", "Santiago", "Buenos Aires", "São Paulo", "Recife", "Salvador", "Nairobi", "Osaka", "Taipei",
              "Melbourne", "Auckland", "Dublin"]
AIRLINES = {
    "TAP Air Portugal": "TP", "Iberia": "IB", "Lufthansa": "LH", "KLM": "KL", "Air France": "AF", "SAS": "SK",
    "Aer Lingus": "EI", "United": "UA", "Delta": "DL", "Air Canada": "AC", "LATAM": "LA", "Avianca": "AV",
    "Aeromexico": "AM", "Turkish Airlines": "TK", "Emirates": "EK", "Qatar Airways": "QR", "Korean Air": "KE",
    "EVA Air": "BR", "Singapore Airlines": "SQ", "Qantas": "QF", "Icelandair": "FI", "Azul": "AD", "GOL": "G3",
    "easyJet": "U2", "Vueling": "VY", "JetBlue": "B6",
}
FIRST = ["Ana", "Bruno", "Chloe", "Daniel", "Elif", "Farah", "Gabriel", "Hana", "Igor", "Julia", "Kofi", "Lena",
         "Mateo", "Nadia", "Omar", "Priya", "Quentin", "Rosa", "Sven", "Tomás", "Uma", "Victor", "Wen", "Ximena",
         "Yusuf", "Zoe", "Marta", "Rafael", "Ingrid", "Kenji", "Amara", "Lucía", "Theo", "Beatriz", "Noah", "Sanjay"]
LAST = ["Almeida", "Becker", "Costa", "Dubois", "Eriksen", "Ferreira", "Garcia", "Hoffmann", "Ivanova", "Jensen",
        "Kowalski", "Lindqvist", "Moreau", "Nakamura", "Okafor", "Pereira", "Quinn", "Rossi", "Santos", "Tanaka",
        "Uddin", "Vargas", "Weber", "Yilmaz", "Zhang", "Mendes", "Novak", "Brennan", "Haddad", "Ortega"]
TICKERS = [("AAPL", "Apple Inc.", 150, 320), ("MSFT", "Microsoft Corp.", 330, 560), ("NVDA", "NVIDIA Corp.", 90, 260),
           ("AMZN", "Amazon.com Inc.", 150, 290), ("GOOGL", "Alphabet Inc.", 140, 320), ("META", "Meta Platforms", 450, 820),
           ("TSLA", "Tesla Inc.", 180, 480), ("JPM", "JPMorgan Chase", 180, 330), ("KO", "Coca-Cola Co.", 58, 80),
           ("COST", "Costco Wholesale", 780, 1100), ("VOO", "Vanguard S&P 500 ETF", 480, 660),
           ("QQQ", "Invesco QQQ Trust", 420, 640), ("ASML", "ASML Holding", 620, 1150), ("SAP", "SAP SE", 190, 320),
           ("NVO", "Novo Nordisk", 45, 110), ("PETR4", "Petrobras PN", 29, 42), ("VALE3", "Vale ON", 48, 72),
           ("ITUB4", "Itaú Unibanco PN", 30, 44)]
PRODUCTS = {
    "noise-cancelling headphones": ([("Sony", "WH-1000XM6"), ("Bose", "QuietComfort Ultra"), ("Sennheiser", "Momentum 5"),
                                     ("Apple", "AirPods Max 2"), ("Jabra", "Elite 10 Gen 2"), ("Anker", "Soundcore Space Q50"),
                                     ("Beyerdynamic", "Aventho 300")], 79, 549),
    "laptop for programming": ([("Dell", "XPS 14"), ("Lenovo", "ThinkPad X1 Carbon Gen 14"), ("Apple", "MacBook Air 15 M5"),
                                ("ASUS", "Zenbook S 16"), ("HP", "OmniBook Ultra 14"), ("Framework", "Laptop 13 Pro"),
                                ("Acer", "Swift Go 14")], 699, 2299),
    "running shoes": ([("Nike", "Pegasus 42"), ("ASICS", "Novablast 6"), ("Hoka", "Clifton 11"), ("Brooks", "Ghost 18"),
                       ("Saucony", "Ride 19"), ("New Balance", "Fresh Foam 1080v15"), ("On", "Cloudsurfer 3")], 99, 189),
    "espresso machine": ([("Breville", "Bambino Plus"), ("De'Longhi", "Dedica Arte"), ("Gaggia", "Classic Evo Pro"),
                          ("Rancilio", "Silvia Pro X"), ("Philips", "LatteGo 3300"), ("Lelit", "Anna PL41TEM")], 149, 1899),
    "ergonomic office chair": ([("Herman Miller", "Aeron"), ("Steelcase", "Leap V2"), ("Branch", "Ergonomic Chair Pro"),
                                ("HON", "Ignition 2.0"), ("Autonomous", "ErgoChair Pro"), ("Haworth", "Fern")], 249, 1795),
    "4K monitor": ([("LG", "UltraFine 27US550"), ("Dell", "UltraSharp U2725Q"), ("Samsung", "ViewFinity S80D"),
                    ("ASUS", "ProArt PA279CRV"), ("BenQ", "PD2706U"), ("Gigabyte", "M27U")], 249, 999),
    "robot vacuum": ([("Roborock", "Q8 Max+"), ("iRobot", "Roomba Combo j9+"), ("Eufy", "X10 Pro Omni"),
                      ("Dreame", "L20 Ultra"), ("Ecovacs", "Deebot T30 Omni"), ("Shark", "AI Ultra 2-in-1")], 199, 1299),
}
HOTEL_NAMES = ["The Linden", "Hotel Aurora", "Harbor House", "Casa Marés", "The Wren", "Pine & Pillow", "Hotel Meridiana",
               "The Foundry", "Atrium Suites", "Nómada Hostel", "Villa Clara", "The Cartographer", "Hotel Solstício",
               "Northlight Inn", "The Brass Key", "Quinta Azul"]
EVENT_TITLES = ["Design Review", "Sprint Planning", "Dentist", "Budget Sync", "Yoga Class", "School Pickup",
                "Board Prep", "Backend Interview", "Quarterly Business Review", "Team Retro", "Architecture Deep Dive",
                "Parent-Teacher Meeting", "Car Service", "Product Demo", "Vendor Call", "Hiring Committee",
                "Customer Onboarding", "Physio Appointment", "Investor Update", "Roadmap Workshop"]
EVENT_TITLES_PT = ["Revisão de Design", "Planejamento da Sprint", "Dentista", "Alinhamento de Orçamento", "Aula de Yoga",
                   "Buscar as Crianças", "Preparação do Conselho", "Entrevista Backend", "Reunião Trimestral",
                   "Retrospectiva", "Oficina de Roadmap", "Reunião de Pais", "Revisão do Carro", "Demo do Produto",
                   "Call com Fornecedor", "Comitê de Contratação", "Onboarding de Cliente", "Fisioterapia"]
EXPENSE_CATS_PT = ["Mercado", "Restaurantes", "Transporte", "Aluguel", "Contas da Casa", "Assinaturas", "Compras", "Saúde",
                   "Viagens", "Lazer", "Filhos", "Pet", "Presentes", "Café"]
CATEGORY_PT = {"noise-cancelling headphones": "fone com cancelamento de ruído", "laptop for programming": "notebook para programar",
               "running shoes": "tênis de corrida", "espresso machine": "máquina de espresso",
               "ergonomic office chair": "cadeira ergonômica", "4K monitor": "monitor 4K", "robot vacuum": "robô aspirador",
               "ramen": "lámen", "vegan restaurant": "restaurante vegano", "coffee shop": "cafeteria", "pharmacy": "farmácia",
               "climbing gym": "academia de escalada", "coworking space": "coworking", "pizza": "pizzaria"}
EXPENSE_CATS = ["Groceries", "Dining Out", "Transport", "Rent", "Utilities", "Subscriptions", "Shopping", "Health",
                "Travel", "Entertainment", "Kids", "Pets", "Gifts", "Coffee"]
REGIONS = ["NORAM", "LATAM", "EMEA", "APAC", "DACH", "ANZ", "MENA", "CEE"]
PLANS = ["Free", "Starter", "Team", "Business", "Enterprise"]
CHANNELS = ["SEO", "Google Ads", "Meta Ads", "Newsletter", "Product Hunt", "TikTok"]
PLACES = {
    "ramen": ["Menya Kaze", "Ichiban Bowl", "Tonkotsu Lab", "Ramen Hoshi", "Noodle Tide", "Shoyu Street"],
    "vegan restaurant": ["The Green Fork", "Leaf & Ladle", "Raízes Veg", "Sprout Kitchen", "Plantasia", "Verde Vivo"],
    "coffee shop": ["Third Wave Roasters", "Café Alma", "Bean Theory", "Kaffe Nord", "Grão Bruto", "Slow Pour"],
    "pharmacy": ["CityCare Pharmacy", "Farmácia Central", "MedPlus 24", "Apotek Ljus", "Rx Corner", "Botica Nova"],
    "climbing gym": ["Boulder Barn", "Crux Climbing", "Vertical Lab", "Bloc Shop", "Summit Wall", "Chalk Up"],
    "coworking space": ["Hive Desk", "WorkLoft", "Nest Cowork", "Casa Coletiva", "Desk & Co", "The Commons"],
    "pizza": ["Forno Rosso", "Slice Theory", "Napoli Corner", "Dough Bros", "Pizzeria Lupa", "Crust & Co"],
}
OUTLETS = ["Reuters", "Associated Press", "BBC News", "The Guardian", "Financial Times", "Bloomberg", "The Verge",
           "Ars Technica", "Nature News", "Le Monde", "El País", "NPR", "Al Jazeera", "TechCrunch", "Wired",
           "Folha de S.Paulo"]
NEWS_TOPICS = {
    "battery recycling": ["{org} opens {n}-tonne battery recycling plant", "Recycled lithium hits {pct}% of supply at {org}",
                          "EU audit finds {pct}% of batteries collected", "{org} signs deal to recover cobalt"],
    "chip export rules": ["{org} wins license for {n} accelerators", "New export rules cover {n} chip categories",
                          "{org} shares move {pct}% after export update", "Chipmakers lobby over {n}-day review window"],
    "heat pumps": ["Heat pump sales rise {pct}% in {country}", "{org} recalls {n} heat pump units",
                   "Grants for heat pumps extended in {country}", "{org} unveils cold-climate model"],
    "open-source AI models": ["{org} releases {n}B-parameter open model", "Open models close gap on benchmark by {pct}%",
                              "{org} changes license terms for weights", "Study tracks {n} open-weight releases"],
    "urban cycling": ["{country} capital adds {n} km of bike lanes", "Bike-share trips up {pct}% at {org}",
                      "{org} pilots protected intersections", "Cyclist injuries fall {pct}% in pilot zone"],
}
NEWS_ORGS = ["Northvolt", "Redwood Materials", "Umicore", "ASML", "Nvidia", "AMD", "Daikin", "Vaillant", "Mistral AI",
             "Hugging Face", "Lime", "Velib", "Bosch", "Samsung", "Siemens"]
COUNTRIES = ["Germany", "Brazil", "France", "Spain", "Canada", "Japan", "Portugal", "Mexico", "Norway", "Kenya"]
SEARCH_TOPICS = [
    ("the current guidance on screen time for toddlers", "a orientação atual sobre tempo de tela para crianças pequenas",
     ["WHO", "American Academy of Pediatrics", "NHS", "Mayo Clinic", "UNICEF"], ["who.int", "aap.org", "nhs.uk", "mayoclinic.org", "unicef.org"]),
    ("whether the James Webb telescope found new exoplanet atmospheres this year", "se o telescópio James Webb achou novas atmosferas de exoplanetas este ano",
     ["NASA", "ESA", "Space.com", "Nature", "Scientific American"], ["nasa.gov", "esa.int", "space.com", "nature.com", "scientificamerican.com"]),
    ("what changed in the latest Python release", "o que mudou na última versão do Python",
     ["Python.org", "Real Python", "LWN.net", "InfoWorld", "The Register"], ["python.org", "realpython.com", "lwn.net", "infoworld.com", "theregister.com"]),
    ("the rules for carrying power banks on flights", "as regras para levar power bank em voos",
     ["FAA", "IATA", "EASA", "TSA", "ANAC"], ["faa.gov", "iata.org", "easa.europa.eu", "tsa.gov", "gov.br/anac"]),
    ("how much protein adults actually need per day", "quanta proteína um adulto precisa por dia",
     ["Harvard Health", "Mayo Clinic", "NHS", "Cleveland Clinic", "WebMD"], ["health.harvard.edu", "mayoclinic.org", "nhs.uk", "clevelandclinic.org", "webmd.com"]),
    ("the latest recall on infant car seats", "o último recall de cadeirinhas de bebê",
     ["NHTSA", "Consumer Reports", "CPSC", "Health Canada", "Which?"], ["nhtsa.gov", "consumerreports.org", "cpsc.gov", "canada.ca", "which.co.uk"]),
    ("what the offside rule says after the latest IFAB changes", "o que diz a regra do impedimento depois das mudanças da IFAB",
     ["IFAB", "FIFA", "The Athletic", "ESPN", "BBC Sport"], ["theifab.com", "fifa.com", "nytimes.com/athletic", "espn.com", "bbc.co.uk/sport"]),
]
ISSUE_TITLES = ["Login button unresponsive on Safari", "Migrate billing webhooks to v2", "Add dark mode to settings",
                "Flaky checkout e2e test", "Upgrade Postgres to 17", "Rate limit public API", "Fix CSV export encoding",
                "Onboarding email copy review", "Crash on Android 15 when offline", "Add SSO for enterprise plan",
                "Reduce cold start time", "Audit log retention policy", "Broken image uploads over 10MB",
                "Localize pricing page to pt-BR", "Search results ignore filters", "Refactor notification service"]
SENDER_ROLES = [("manager", "your manager"), ("client", "client"), ("landlord", "landlord"), ("school", "school office"),
                ("bank", "bank"), ("recruiter", "recruiter"), ("teammate", "teammate"), ("newsletter", "newsletter")]
EMAIL_SUBJECTS = {
    "manager": ["Need the Q4 deck by {day}", "Quick sync about the {proj} timeline", "Re: headcount for {proj}"],
    "client": ["Invoice #{inv} question", "Feedback on {proj} mockups", "Can we move our call to {day}?"],
    "landlord": ["Rent adjustment from {month}", "Plumber visit on {day}", "Building inspection notice"],
    "school": ["Field trip form due {day}", "Parent meeting on {day}", "Lunch account balance low"],
    "bank": ["Unusual sign-in detected", "Your statement for {month} is ready", "Card ending {card} expires soon"],
    "recruiter": ["Senior role at {org}", "Following up on our chat", "Interview slot for {day}"],
    "teammate": ["PR #{inv} needs your review", "Notes from today's standup", "Can you cover on-call {day}?"],
    "newsletter": ["This week in {proj}", "{n} tools we loved in {month}", "Your weekly digest"],
}
CARRIERS = {"UPS": "1Z{a}{d8}", "FedEx": "{d12}", "DHL Express": "{d10}", "USPS": "9400{d18}", "Correios": "{A2}{d9}BR",
            "CTT": "{A2}{d9}PT", "PostNL": "3S{A4}{d7}", "Royal Mail": "{A2}{d9}GB", "Canada Post": "{d16}"}
LEAGUES = {
    "Premier League": ["Arsenal", "Liverpool", "Manchester City", "Chelsea", "Aston Villa", "Newcastle United",
                       "Tottenham Hotspur", "Brighton", "Manchester United", "West Ham United", "Brentford", "Fulham"],
    "La Liga": ["Real Madrid", "Barcelona", "Atlético Madrid", "Athletic Club", "Real Sociedad", "Villarreal",
                "Real Betis", "Girona", "Sevilla", "Valencia", "Celta Vigo", "Osasuna"],
    "Brasileirão": ["Flamengo", "Palmeiras", "Botafogo", "Fortaleza", "Internacional", "São Paulo", "Corinthians",
                    "Fluminense", "Grêmio", "Bahia", "Cruzeiro", "Vasco da Gama"],
    "Serie A": ["Inter", "Napoli", "Juventus", "Milan", "Atalanta", "Roma", "Lazio", "Fiorentina", "Bologna", "Torino",
                "Como", "Genoa"],
}
PLAYERS = ["Alex Moreno", "Kai Andersen", "Diego Ferraz", "Luca Bianchi", "Sam Whitaker", "Yuto Mori", "Ismael Diallo",
           "Rui Teixeira", "Jonas Berg", "Mateus Lacerda", "Leo Hartmann", "Nico Duarte"]
COMPARISONS = [
    ("programming language for a CLI tool", "linguagem para uma ferramenta de linha de comando",
     ["Python", "Go", "Rust", "Kotlin", "TypeScript"], "speed, ease of learning, distribution, ecosystem"),
    ("database for a small SaaS", "banco de dados para um SaaS pequeno",
     ["PostgreSQL", "MySQL", "MongoDB", "SQLite", "DynamoDB"], "cost, scaling, tooling, hosting options"),
    ("note-taking app", "app de anotações", ["Notion", "Obsidian", "Evernote", "Bear", "Logseq"],
     "price, offline use, sync, plugins"),
    ("e-reader", "leitor de e-books", ["Kindle Paperwhite", "Kobo Clara", "PocketBook Verse", "Boox Go"],
     "screen, battery, store, price"),
    ("cloud provider for a startup", "provedor de nuvem para uma startup", ["AWS", "Google Cloud", "Azure", "Hetzner", "Fly.io"],
     "free credits, pricing, managed services, learning curve"),
    ("frontend framework", "framework de frontend", ["React", "Vue", "Svelte", "Angular", "Solid"],
     "performance, learning curve, jobs, ecosystem"),
    ("way to learn a language", "forma de aprender um idioma", ["Duolingo", "Anki", "Babbel", "iTalki", "Pimsleur"],
     "cost, speaking practice, time per day, structure"),
    ("electric hatchback", "carro elétrico compacto", ["Renault 5", "MG4", "BYD Dolphin", "Volkswagen ID.3", "Kia EV3"],
     "range, charging speed, price, space"),
]
CONCEPTS = [("compound interest", "juros compostos"), ("supply and demand", "oferta e demanda"),
            ("the carbon cycle", "o ciclo do carbono"), ("Big-O notation", "a notação Big-O"),
            ("how vaccines train the immune system", "como as vacinas treinam o sistema imunológico"),
            ("inflation vs. interest rates", "inflação e taxa de juros"), ("the greenhouse effect", "o efeito estufa"),
            ("how a hash map works", "como funciona um hash map"), ("standard deviation", "desvio padrão"),
            ("the phases of the Moon", "as fases da Lua"), ("opportunity cost", "custo de oportunidade"),
            ("how TCP handshakes work", "como funciona o handshake do TCP")]
HOWTOS = [("set up SSH keys for GitHub", "configurar chaves SSH no GitHub", True),
          ("deploy a static site to GitHub Pages", "publicar um site estático no GitHub Pages", True),
          ("create a Python virtual environment and install requirements", "criar um ambiente virtual Python e instalar dependências", True),
          ("schedule a cron job that backs up a folder every night", "agendar um cron que faz backup de uma pasta toda noite", True),
          ("squash the last three git commits", "juntar os três últimos commits do git", True),
          ("change a flat bike tire", "trocar o pneu furado da bicicleta", False),
          ("repot a houseplant", "trocar uma planta de vaso", False),
          ("descale an espresso machine", "descalcificar uma máquina de espresso", False),
          ("prepare for a salary negotiation", "me preparar para negociar salário", False),
          ("bleed a radiator", "sangrar um radiador", False)]
TRIP_WHO = [("my partner and me", "eu e minha namorada"), ("a family with two kids", "uma família com dois filhos"),
            ("a solo traveler on a budget", "um viajante sozinho com pouco dinheiro"),
            ("three friends who love food", "três amigos que amam comer")]
TRIP_INTERESTS = [("museums and coffee", "museus e café"), ("hiking and views", "trilhas e mirantes"),
                  ("street food and markets", "comida de rua e mercados"), ("history and architecture", "história e arquitetura"),
                  ("nightlife and music", "vida noturna e música")]
FORM_ASKS = [("Help me pick a new laptop.", "Me ajuda a escolher um notebook novo."),
             ("I want to plan a birthday party, can you help?", "Quero planejar uma festa de aniversário, me ajuda?"),
             ("Can you build me a workout plan?", "Monta um plano de treino pra mim?"),
             ("I need gift ideas.", "Preciso de ideias de presente."),
             ("Help me find an apartment to rent.", "Me ajuda a achar um apartamento pra alugar."),
             ("Make me a weekly meal plan.", "Faz um cardápio da semana pra mim."),
             ("Recommend an online course for me.", "Me recomenda um curso online."),
             ("I want a quote for redoing my kitchen.", "Quero um orçamento pra reformar minha cozinha.")]
DISHES = ["Shakshuka", "Pad Thai", "Mushroom Risotto", "Chicken Tikka Masala", "Moqueca", "Pão de Queijo", "Ratatouille",
          "Bibimbap", "Chili Sin Carne", "Banana Bread", "Lemon Drizzle Cake", "Gazpacho", "Feijoada",
          "Pasta e Fagioli", "Falafel", "Tom Kha Gai", "Bolo de Cenoura", "Caldo Verde"]
QUIZ_TOPICS = [("the French Revolution", "a Revolução Francesa", "French Revolution"),
               ("Photosynthesis", "a Fotossíntese", "Photosynthesis"), ("the Solar System", "o Sistema Solar", "Solar System"),
               ("World War I", "a Primeira Guerra Mundial", "World War"), ("the Krebs Cycle", "o Ciclo de Krebs", "Krebs"),
               ("the Periodic Table", "a Tabela Periódica", "Periodic Table"), ("Ancient Rome", "a Roma Antiga", "Rome"),
               ("Plate Tectonics", "a Tectônica de Placas", "Tectonics"), ("the Renaissance", "o Renascimento", "Renaissance"),
               ("the Human Heart", "o Coração Humano", "Heart"), ("Python Dictionaries", "Dicionários em Python", "Python")]


# ------------------------------------------------------------------------------------------------ helpers

class Ctx:
    def __init__(self, rng, lang, today):
        self.rng, self.lang, self.today = rng, lang, today

    def t(self, en, pt):
        """Pick one template from the item's language; returns (index, text)."""
        pool = pt if self.lang == "pt" else en
        i = self.rng.randrange(len(pool))
        return i, pool[i]

    def r2(self, lo, hi, dec=2):
        return round(self.rng.uniform(lo, hi), dec)

    def city(self, k=1):
        pool = SAME_IN_PT if self.lang == "pt" else list(CITIES)
        picked = self.rng.sample(pool, k)
        return picked[0] if k == 1 else picked

    def person(self):
        return f"{self.rng.choice(FIRST)} {self.rng.choice(LAST)}"


def wd(d):
    return WEEKDAY[d.weekday()]


def nice_date(d, lang="en"):
    return f"{WEEKDAY_PT[d.weekday()]} {d.day:02d}/{d.month:02d}" if lang == "pt" else f"{wd(d)} {MONTHS[d.month - 1]} {d.day}"


def walk(rng, start, n, vol, dec=2):
    out, x = [], start
    for _ in range(n):
        x = max(0.01, x * (1 + rng.gauss(0, vol)))
        out.append(round(x, dec))
    return out


def trading_days(end, n):
    days, d = [], end
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d -= timedelta(days=1)
    return days[::-1]


def fmt_num(x):
    return f"{x:,.2f}" if isinstance(x, float) and not float(x).is_integer() else f"{int(x):,}"


# ------------------------------------------------------------------------------------------------ tool families

def gen_web_search(c):
    topic_en, topic_pt, sources, domains = c.rng.choice(SEARCH_TOPICS)
    i, tpl = c.t(["Can you look up {q} and give me the gist with sources?", "What's the latest on {q}?",
                  "Search the web for {q}. Short answer, cite where it came from."],
                 ["Pesquisa {q} e me dá um resumo com as fontes.", "Qual a novidade sobre {q}?"])
    q = topic_pt if c.lang == "pt" else topic_en
    k = c.rng.randint(4, 5)
    idx = c.rng.sample(range(len(sources)), k)
    results = []
    for rank, j in enumerate(idx, 1):
        year = c.today.year
        slug = "-".join(topic_en.split()[-3:]).replace(",", "")
        results.append({"rank": rank, "title": f"{sources[j]}: {topic_en.capitalize()} ({year} update)",
                        "url": f"https://www.{domains[j]}/articles/{slug}-{c.rng.randint(1000, 9999)}",
                        "source": sources[j], "published": (c.today - timedelta(days=c.rng.randint(2, 120))).isoformat(),
                        "snippet": f"{sources[j]} summarizes what is known about {topic_en}, with {c.rng.randint(3, 12)} key points."})
    args = {"query": topic_en, "num_results": k}
    facts = [results[0]["source"], results[1]["source"], results[2]["source"]]
    return tpl.format(q=q), [("web_search", args, {"query": topic_en, "results": results})], facts, None


def gen_weather_forecast(c):
    city = c.city()
    n = c.rng.choice([5, 6, 7])
    act_en, act_pt = c.rng.choice([("a long bike ride", "pedalar"), ("a picnic", "um piquenique"), ("a hike", "uma trilha"),
                                   ("drying laundry outside", "secar roupa no varal"), ("a run", "correr"),
                                   ("an outdoor dinner", "um jantar ao ar livre")])
    i, tpl = c.t(["Is it going to rain in {city} over the next {n} days? I want to plan {act}.",
                  "Forecast for {city}, next {n} days please. Which day is best for {act}?",
                  "How do temperatures in {city} look this week? Thinking about {act}.",
                  "{city} weather for the next {n} days — what should I pack?"],
                 ["Vai chover em {city} nos próximos {n} dias? Quero planejar {act}.",
                  "Previsão do tempo pra {city} nos próximos {n} dias. Qual o melhor dia pra {act}?",
                  "Como fica a temperatura em {city} essa semana?"])
    base = c.r2(-2, 26, 1)
    conds = ["Sunny", "Partly cloudy", "Cloudy", "Light rain", "Showers", "Thunderstorms", "Windy", "Fog"]
    days = []
    for k in range(n):
        d = c.today + timedelta(days=k)
        hi = round(base + c.rng.uniform(-4, 4), 1)
        days.append({"date": d.isoformat(), "day": wd(d), "high_c": hi, "low_c": round(hi - c.rng.uniform(4, 10), 1),
                     "precip_chance": c.rng.randrange(0, 100, 5), "precip_mm": round(c.rng.uniform(0, 14), 1),
                     "wind_kmh": c.rng.randint(5, 45), "uv_index": c.rng.randint(0, 9), "condition": c.rng.choice(conds)})
    hot = max(days, key=lambda x: x["high_c"])
    wet = max(days, key=lambda x: x["precip_chance"])
    facts = [f"{hot['high_c']}", f"{wet['precip_chance']}%"]
    result = {"location": f"{city}, {CITIES[city][0]}", "units": "metric", "days": days}
    return (tpl.format(city=city, n=n, act=act_pt if c.lang == "pt" else act_en),
            [("get_weather_forecast", {"location": city, "days": n, "units": "metric"}, result)], facts, None)


def gen_stock_market(c):
    picks = c.rng.sample(TICKERS, 3)
    rng_key, rng_en, rng_pt, npts = c.rng.choice([("1mo", "month", "mês", 21), ("3mo", "three months", "três meses", 13),
                                                   ("6mo", "six months", "seis meses", 26), ("1y", "year", "ano", 12)])
    interval = {"1mo": "1d", "3mo": "1wk", "6mo": "1wk", "1y": "1mo"}[rng_key]

    def quote(sym, name, lo, hi):
        price = c.r2(lo, hi)
        chg = round(price * c.rng.uniform(-0.045, 0.045), 2)
        return {"symbol": sym, "name": name, "price": price, "change": chg,
                "change_pct": round(100 * chg / (price - chg), 2), "currency": "BRL" if sym[-1].isdigit() else "USD",
                "volume": c.rng.randint(800_000, 90_000_000)}

    kind = c.rng.choice(["history", "history", "compare"])
    if kind == "history":
        sym, name, lo, hi = picks[0]
        i, tpl = c.t(["How has {sym} done over the last {r}?", "Show me {sym}'s price over the past {r} and where it is today.",
                      "Chart {sym} for the last {r}, please."],
                     ["Como foi {sym} no último {r}?", "Me mostra o preço de {sym} nos últimos {r}."])
        q = quote(sym, name, lo, hi)
        if interval == "1d":
            dates = trading_days(c.today - timedelta(days=1), npts)
        elif interval == "1wk":
            dates = [c.today - timedelta(weeks=npts - k) for k in range(npts)]
        else:
            dates = [date(c.today.year - (1 if c.today.month - (npts - k) <= 0 else 0),
                          (c.today.month - (npts - k) - 1) % 12 + 1, 1) for k in range(npts)]
        closes = walk(c.rng, q["price"] * c.rng.uniform(0.75, 1.25), npts, 0.03)
        closes[-1] = round(q["price"] - q["change"], 2)
        hist = {"symbol": sym, "range": rng_key, "interval": interval,
                "points": [{"date": d.isoformat(), "close": v} for d, v in zip(dates, closes)]}
        hi_pt = max(hist["points"], key=lambda p: p["close"])
        facts = [f"{sym} {q['price']}", f"{q['change_pct']}%", f"high {hi_pt['close']}"]
        calls = [("get_quote", {"symbols": [sym]}, {"quotes": [q]}),
                 ("get_price_history", {"symbol": sym, "range": rng_key, "interval": interval}, hist)]
        slots = [["timeseries"], ["kpi", "key_values", "table"]]
        return tpl.format(sym=sym, r=rng_pt if c.lang == "pt" else rng_en), calls, facts, slots
    k = c.rng.choice([2, 3])
    syms = picks[:k]
    i, tpl = c.t(["Compare {syms} right now: price and today's move.", "Quick check on {syms} — who's up today?"],
                 ["Compara {syms} agora: preço e variação do dia."])
    quotes = [quote(*p) for p in syms]
    facts = [f"{q['symbol']} {q['price']}" for q in quotes]
    joiner = " e " if c.lang == "pt" else " and "
    names = ", ".join(p[0] for p in syms[:-1]) + joiner + syms[-1][0]
    return (tpl.format(syms=names), [("get_quote", {"symbols": [p[0] for p in syms]}, {"quotes": quotes})], facts,
            [["kpi", "key_values", "table", "category_chart"]])


def gen_flight_search(c):
    a, b = c.city(2)
    dep = c.today + timedelta(days=c.rng.randint(10, 70))
    ret = dep + timedelta(days=c.rng.randint(3, 12)) if c.rng.random() < 0.5 else None
    pax = c.rng.choice([1, 1, 2, 3, 4])
    i, tpl = c.t(["Find me flights from {a} to {b} on {d}{r}, {p} passenger(s). Cheapest and fastest?",
                  "{a} → {b}, leaving {d}{r}. What are my options?",
                  "Any nonstop flights {a} to {b} on {d}? {p} of us."],
                 ["Procura voos de {a} pra {b} no dia {d}{r}, {p} passageiro(s).", "Quais as opções de voo {a} → {b} em {d}?"])
    rtxt = ("" if not ret else (f", volta {ret.isoformat()}" if c.lang == "pt" else f", back {ret.isoformat()}"))
    airlines = c.rng.sample(list(AIRLINES), c.rng.randint(4, 6))
    flights = []
    for al in airlines:
        stops = c.rng.choice([0, 0, 1, 1, 2])
        dur = c.rng.randint(80, 900) + stops * c.rng.randint(60, 200)
        h, m = c.rng.randint(5, 22), c.rng.choice([0, 5, 15, 20, 30, 40, 45, 55])
        depart = f"{dep.isoformat()}T{h:02d}:{m:02d}"
        arr_min = h * 60 + m + dur
        arr_day = dep + timedelta(days=arr_min // 1440)
        code = f"{AIRLINES[al]}{c.rng.randint(100, 9999)}"
        flights.append({"airline": al, "flight": code, "depart": depart,
                        "arrive": f"{arr_day.isoformat()}T{arr_min % 1440 // 60:02d}:{arr_min % 60:02d}",
                        "duration": f"{dur // 60}h {dur % 60:02d}m", "stops": stops,
                        "price": c.r2(60, 1400), "currency": "USD",
                        "booking_url": f"https://flights.example.com/book/{code}-{dep.strftime('%Y%m%d')}"})
    cheap = min(flights, key=lambda f: f["price"])
    facts = [f"{cheap['airline']} {cheap['price']}"]
    nonstop = [f for f in flights if f["stops"] == 0 and f is not cheap]
    if nonstop:
        facts.append(f"{nonstop[0]['airline']} {nonstop[0]['price']}")
    args = {"origin": CITIES[a][1], "destination": CITIES[b][1], "depart_date": dep.isoformat(), "passengers": pax}
    if ret:
        args["return_date"] = ret.isoformat()
    return (tpl.format(a=a, b=b, d=dep.isoformat(), r=rtxt, p=pax),
            [("search_flights", args, {"currency": "USD", "flights": flights})], facts, None)


def gen_product_search(c):
    cat = c.rng.choice(list(PRODUCTS))
    models, lo, hi = PRODUCTS[cat]
    budget = int(c.rng.uniform(lo + (hi - lo) * 0.4, hi) // 10 * 10)
    i, tpl = c.t(["Best {cat} under ${b}?", "I'm shopping for a {cat}, budget around ${b}. What should I look at?",
                  "Show me a few {cat} options with good reviews, max ${b}."],
                 ["Qual o melhor {cat} até ${b}?", "Tô procurando {cat}, orçamento de uns ${b}. Me mostra opções."])
    items = []
    for brand, model in c.rng.sample(models, c.rng.randint(4, 6)):
        pid = f"{brand[:3].upper()}{c.rng.randint(10000, 99999)}"
        items.append({"id": pid, "name": f"{brand} {model}", "price": c.r2(lo, budget), "rating": c.r2(3.6, 4.9, 1),
                      "reviews": c.rng.randint(40, 9000), "in_stock": c.rng.random() > 0.15,
                      "url": f"https://shop.example.com/p/{pid}", "image": f"https://img.example.com/{pid}.jpg"})
    best = max(items, key=lambda x: (x["rating"], x["reviews"]))
    cheap = min(items, key=lambda x: x["price"])
    facts = [f"{best['name']} {best['rating']}", f"{cheap['name']} {cheap['price']}"]
    return (tpl.format(cat=CATEGORY_PT[cat] if c.lang == "pt" else cat, b=budget),
            [("search_products", {"query": cat, "max_price": budget, "sort": "rating"}, {"results": items})], facts, None)


def gen_hotel_search(c):
    city = c.city()
    cin = c.today + timedelta(days=c.rng.randint(7, 60))
    nights = c.rng.randint(2, 6)
    cout = cin + timedelta(days=nights)
    guests = c.rng.choice([1, 2, 2, 3, 4])
    landmark = c.rng.choice(["the old town", "the convention center", "the main station", "the beach", "the stadium"])
    i, tpl = c.t(["Hotels in {city} from {a} to {b} for {g}, close to {lm}?", "Where should I stay in {city} {a}–{b}? {g} guests.",
                  "Find me a place in {city} for {n} nights starting {a}, near {lm}."],
                 ["Hotéis em {city} de {a} a {b} pra {g} pessoas?", "Onde ficar em {city} entre {a} e {b}?"])
    hotels = []
    for name in c.rng.sample(HOTEL_NAMES, c.rng.randint(4, 6)):
        nightly = c.r2(45, 420)
        hid = f"H{c.rng.randint(100000, 999999)}"
        hotels.append({"name": name, "nightly_price": nightly, "total_price": round(nightly * nights, 2), "currency": "USD",
                       "rating": c.r2(6.8, 9.7, 1), "reviews": c.rng.randint(30, 5000),
                       "distance_km": c.r2(0.2, 6.5, 1), "amenities": c.rng.sample(["wifi", "breakfast", "pool", "gym",
                                                                                     "parking", "pet friendly", "kitchen"], 3),
                       "url": f"https://stays.example.com/h/{hid}", "photo": f"https://img.example.com/{hid}.jpg"})
    cheap = min(hotels, key=lambda h: h["nightly_price"])
    best = max(hotels, key=lambda h: h["rating"])
    facts = [f"{cheap['name']} {cheap['nightly_price']}", f"{best['name']} {best['rating']}"]
    return (tpl.format(city=city, a=cin.isoformat(), b=cout.isoformat(), g=guests, n=nights, lm=landmark),
            [("search_hotels", {"city": city, "check_in": cin.isoformat(), "check_out": cout.isoformat(), "guests": guests},
              {"city": city, "landmark": landmark, "results": hotels})], facts, None)


def gen_calendar_agenda(c):
    span = c.rng.choice(["day", "day", "week"])
    start = c.today + timedelta(days=c.rng.randint(0, 3))
    i, tpl = (c.t(["What does my {d} look like?", "Walk me through my calendar for {d}.", "Do I have any conflicts on {d}?"],
                  ["Como está minha agenda de {d}?", "Tenho algum conflito na agenda de {d}?"]) if span == "day" else
              c.t(["Give me an overview of my week starting {d}.", "How busy am I the week of {d}?"],
                  ["Me dá uma visão da minha semana a partir de {d}."]))
    titles = c.rng.sample(EVENT_TITLES_PT if c.lang == "pt" else EVENT_TITLES, c.rng.randint(5, 8) if span == "day" else c.rng.randint(8, 12))
    events, cursor = [], None
    for k, title in enumerate(titles):
        day = start if span == "day" else start + timedelta(days=k * 5 // len(titles))
        h = c.rng.randint(8, 18) if span == "week" else 8 + k * 10 // len(titles) + c.rng.randint(0, 1)
        m = c.rng.choice([0, 15, 30, 45])
        dur = c.rng.choice([30, 45, 60, 90])
        s = f"{day.isoformat()}T{h:02d}:{m:02d}"
        e_min = h * 60 + m + dur
        events.append({"title": title, "start": s, "end": f"{day.isoformat()}T{e_min // 60:02d}:{e_min % 60:02d}",
                       "location": c.rng.choice(["Zoom", "Room 4B", "Main office", "Google Meet", "Downtown clinic", "Home"]),
                       "attendees": [c.person() for _ in range(c.rng.randint(0, 3))]})
    events.sort(key=lambda e: e["start"])
    facts = [e["title"] for e in events[:3]]
    end = start + timedelta(days=1 if span == "day" else 7)
    return (tpl.format(d=nice_date(start, c.lang)),
            [("list_events", {"start": f"{start.isoformat()}T00:00", "end": f"{end.isoformat()}T00:00"}, {"events": events})],
            facts, None)


def gen_expense_tracker(c):
    m = c.today.month - 1 or 12
    y = c.today.year if c.today.month > 1 else c.today.year - 1
    first = date(y, m, 1)
    last = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
    i, tpl = c.t(["Where did my money go in {mon}?", "Break down my {mon} spending by category. Was I over budget anywhere?",
                  "Show my spending for {mon} vs. my budgets."],
                 ["Pra onde foi meu dinheiro em {mon}?", "Mostra meus gastos de {mon} por categoria. Estourei algum orçamento?"])
    cats = c.rng.sample(EXPENSE_CATS_PT if c.lang == "pt" else EXPENSE_CATS, c.rng.randint(5, 8))
    rows = []
    for cat in cats:
        budget = float(c.rng.randrange(80, 1600, 10))
        rows.append({"category": cat, "total": round(budget * c.rng.uniform(0.55, 1.35), 2), "budget": budget,
                     "transactions": c.rng.randint(2, 40)})
    rows.sort(key=lambda r: -r["total"])
    total = round(sum(r["total"] for r in rows), 2)
    over = [r for r in rows if r["total"] > r["budget"]]
    facts = [f"{rows[0]['category']} {rows[0]['total']}", f"total {total}"] + ([over[0]["category"]] if over else [])
    result = {"period": {"start": first.isoformat(), "end": last.isoformat()}, "currency": "USD", "group_by": "category",
              "categories": rows, "total": total}
    return (tpl.format(mon=f"{m:02d}/{y}" if c.lang == "pt" else MONTHS[m - 1] + f" {y}"),
            [("get_transactions", {"start_date": first.isoformat(), "end_date": last.isoformat(), "group_by": "category"},
              result)], facts, None)


def gen_database_query(c):
    kind = c.rng.choice(["region", "plan", "channel"])
    if kind == "region":
        i, tpl = c.t(["Which sales region led in Q{q}? I need totals and order counts side by side.",
                      "Break down Q{q} revenue across our sales regions, biggest first."],
                     ["Qual região de vendas liderou o Q{q}? Quero o total e o número de pedidos."])
        keys, sql = c.rng.sample(REGIONS, c.rng.randint(4, 6)), "SELECT region, SUM(revenue) AS revenue, COUNT(*) AS orders FROM orders WHERE quarter = 'Q{q}' GROUP BY region ORDER BY revenue DESC"
        cols = ["region", "revenue", "orders"]
        rows = [[k, c.r2(40_000, 2_500_000), c.rng.randint(120, 9000)] for k in keys]
    elif kind == "plan":
        i, tpl = c.t(["Compare customer losses across pricing tiers over a {n}-month window.",
                      "Which pricing tier is bleeding the most customers? Use the {n}-month summary."],
                     ["Qual faixa de preço está perdendo mais clientes na janela de {n} meses?"])
        keys, sql = PLANS, "SELECT plan, active_customers, churned, ROUND(100.0*churned/active_customers, 2) AS churn_pct FROM churn_summary WHERE months = {n}"
        cols = ["plan", "active_customers", "churned", "churn_pct"]
        rows = []
        for k in keys:
            act = c.rng.randint(200, 20000)
            ch = int(act * c.rng.uniform(0.01, 0.12))
            rows.append([k, act, ch, round(100 * ch / act, 2)])
    else:
        i, tpl = c.t(["Which acquisition source is bringing in the most new accounts this month, and how well do they activate?",
                      "Split this month's new accounts by acquisition source."],
                     ["Qual fonte de aquisição trouxe mais contas novas este mês, e quantas ativaram?"])
        keys, sql = c.rng.sample(CHANNELS, c.rng.randint(4, 6)), "SELECT channel, COUNT(*) AS signups, AVG(activated)::numeric(5,3) AS activation_rate FROM signups WHERE month = date_trunc('month', now()) GROUP BY channel"
        cols = ["channel", "signups", "activation_rate"]
        rows = [[k, c.rng.randint(50, 6000), round(c.rng.uniform(0.12, 0.71), 3)] for k in keys]
    q, n = c.rng.randint(1, 4), c.rng.choice([3, 6, 12])
    rows.sort(key=lambda r: -r[1])
    top = rows[0] if kind != "plan" else max(rows, key=lambda r: r[3])
    facts = [f"{top[0]} {top[1] if kind != 'plan' else top[3]}"]
    if kind == "region":
        facts.append(f"{rows[1][0]} {rows[1][1]}")
    return (tpl.format(q=q, n=n),
            [("run_sql", {"query": sql.format(q=q, n=n)}, {"columns": cols, "rows": rows, "row_count": len(rows)})],
            facts, None)


def gen_local_places(c):
    city = c.city()
    cat = c.rng.choice(list(PLACES))
    hood = c.rng.choice(["downtown", "the old town", "near the main station", "by the university", "near the waterfront"])
    i, tpl = c.t(["Any good {cat} spots {hood} in {city} open now?", "Find me a {cat} {hood} in {city}.",
                  "Where can I find a {cat} in {city}, {hood}?"],
                 ["Tem algum lugar bom de {cat} em {city}, {hood}?", "Preciso de {cat} {hood} em {city}."])
    places = []
    for name in c.rng.sample(PLACES[cat], c.rng.randint(4, 6)):
        pid = f"pl_{c.rng.randint(100000, 999999)}"
        places.append({"name": name, "rating": c.r2(3.5, 4.9, 1), "reviews": c.rng.randint(12, 3200),
                       "price_level": c.rng.choice(["$", "$$", "$$$"]), "distance_km": c.r2(0.1, 4.8, 1),
                       "open_now": c.rng.random() > 0.25, "closes": f"{c.rng.randint(18, 23)}:{c.rng.choice(['00', '30'])}",
                       "address": f"{c.rng.randint(1, 300)} {c.rng.choice(['Main St', 'Rua Augusta', 'Harbor Rd', 'Calle Mayor', 'Park Ave'])}",
                       "website": f"https://places.example.com/{pid}"})
    places.sort(key=lambda p: -p["rating"])
    facts = [p["name"] for p in places[:3]]
    hood = {"downtown": "no centro", "the old town": "no centro histórico", "near the main station": "perto da estação",
            "by the university": "perto da universidade", "near the waterfront": "perto da orla"}[hood] if c.lang == "pt" else hood
    return (tpl.format(cat=CATEGORY_PT[cat] if c.lang == "pt" else cat, hood=hood, city=city),
            [("search_places", {"query": cat, "near": f"{hood}, {city}", "open_now": True}, {"results": places})],
            facts, None)


def gen_news_feed(c):
    topic = c.rng.choice(list(NEWS_TOPICS))
    i, tpl = c.t(["Brief me on today's news about {t}.", "What's new with {t} this week?", "Catch me up on {t} headlines."],
                 ["Me atualiza sobre as notícias de {t}.", "O que saiu de novo sobre {t} esta semana?"])
    arts = []
    for k, outlet in enumerate(c.rng.sample(OUTLETS, c.rng.randint(4, 6))):
        head = c.rng.choice(NEWS_TOPICS[topic]).format(org=c.rng.choice(NEWS_ORGS), n=c.rng.randint(12, 900),
                                                        pct=c.rng.randint(11, 64), country=c.rng.choice(COUNTRIES))
        aid = c.rng.randint(100000, 999999)
        ts = c.today - timedelta(hours=k * c.rng.randint(2, 9) + 1)
        arts.append({"title": head, "outlet": outlet, "published_at": f"{ts.isoformat()}T{c.rng.randint(6, 22):02d}:00Z",
                     "url": f"https://news.example.com/{outlet.lower().replace(' ', '-').replace('.', '')}/{aid}",
                     "summary": f"{outlet} reports: {head.lower()}."})
    facts = [a["outlet"] for a in arts[:3]]
    return (tpl.format(t=topic), [("get_news", {"topic": topic, "page_size": len(arts)}, {"articles": arts})], facts, None)


def gen_fitness_health(c):
    n = c.rng.choice([7, 10, 14])
    metric = c.rng.choice(["steps", "sleep_hours", "resting_hr"])
    i, tpl = c.t(["How did my {m} look over the last {n} days?", "Show my {m} trend for the past {n} days.",
                  "Am I improving? Last {n} days of {m}, please."],
                 ["Como foi meu {m} nos últimos {n} dias?", "Mostra a tendência do meu {m} nos últimos {n} dias."])
    label = {"steps": ("step count", "número de passos"), "sleep_hours": ("sleep", "sono"),
             "resting_hr": ("resting heart rate", "batimento em repouso")}[metric]
    start = c.today - timedelta(days=n)
    days = []
    for k in range(n):
        d = start + timedelta(days=k)
        days.append({"date": d.isoformat(), "steps": c.rng.randint(2500, 16500), "sleep_hours": c.r2(4.6, 8.9, 1),
                     "resting_hr": c.rng.randint(49, 74)})
    goal = {"steps": 8000, "sleep_hours": 7.5, "resting_hr": None}[metric]
    best = (max if metric != "resting_hr" else min)(days, key=lambda d: d[metric])
    worst = (min if metric != "resting_hr" else max)(days, key=lambda d: d[metric])
    facts = [f"{best[metric]}", f"{worst[metric]}"]
    result = {"metrics": [metric], "goals": {metric: goal} if goal else {}, "days": [{"date": d["date"], metric: d[metric]} for d in days]}
    return (tpl.format(m=label[1] if c.lang == "pt" else label[0], n=n),
            [("get_health_metrics", {"metrics": [metric], "start_date": start.isoformat(),
                                     "end_date": (c.today - timedelta(days=1)).isoformat()}, result)],
            facts, [["timeseries", "category_chart"], ["kpi", "key_values"]])


def gen_currency_crypto(c):
    pairs = [("EUR", "USD", 1.02, 1.18), ("GBP", "USD", 1.2, 1.38), ("USD", "BRL", 4.9, 6.2), ("USD", "JPY", 140, 162),
             ("BTC", "USD", 60000, 120000), ("ETH", "USD", 2000, 5000), ("EUR", "BRL", 5.4, 6.6), ("USD", "MXN", 16.5, 20.5),
             ("USD", "CAD", 1.32, 1.42), ("SOL", "USD", 90, 280)]
    base, sym, lo, hi = c.rng.choice(pairs)
    hist_days = c.rng.choice([0, 7, 14, 30])
    dec = 4 if hi < 10 else 2
    i, tpl = (c.t(["How has {b}/{s} moved over the last {n} days?", "Show me the {b} to {s} rate for the past {n} days."],
                  ["Como o {b}/{s} se mexeu nos últimos {n} dias?"]) if hist_days else
              c.t(["What's the {b} to {s} rate right now?", "Current {b}/{s}?"], ["Quanto está o {b}/{s} agora?"]))
    rate = c.r2(lo, hi, dec)
    result = {"base": base, "timestamp": f"{c.today.isoformat()}T12:00:00Z", "rates": {sym: rate}}
    facts = [f"{rate}"]
    slots = [["kpi", "key_values", "table", "timeseries"]]
    if hist_days:
        vals = walk(c.rng, rate * c.rng.uniform(0.9, 1.1), hist_days, 0.012 if hi < 1000 else 0.03, dec)
        vals[-1] = rate
        result["history"] = [{"date": (c.today - timedelta(days=hist_days - 1 - k)).isoformat(), sym: v}
                             for k, v in enumerate(vals)]
        facts.append(f"{max(vals)}")
        slots = [["timeseries"], ["kpi", "key_values", "table"]]
    args = {"base": base, "symbols": [sym]} | ({"history_days": hist_days} if hist_days else {})
    return tpl.format(b=base, s=sym, n=hist_days), [("get_exchange_rates", args, result)], facts, slots


def gen_project_tasks(c):
    proj = c.rng.choice(["WEB", "API", "MOB", "DATA", "INFRA", "PAY", "OPS"])
    i, tpl = c.t(["Sprint status for {p}? What's overdue?", "What's blocking the {p} release?",
                  "Give me a standup view of the {p} board."],
                 ["Como está a sprint do {p}? O que está atrasado?", "Me dá uma visão do board do {p} pra daily."])
    issues = []
    for title in c.rng.sample(ISSUE_TITLES, c.rng.randint(6, 10)):
        due = c.today + timedelta(days=c.rng.randint(-9, 14))
        status = c.rng.choice(["open", "in_progress", "in_progress", "done", "blocked"])
        issues.append({"key": f"{proj}-{c.rng.randint(100, 999)}", "title": title, "status": status,
                       "assignee": c.person(), "priority": c.rng.choice(["P0", "P1", "P2", "P3"]),
                       "due": due.isoformat(), "labels": c.rng.sample(["bug", "frontend", "backend", "infra", "ux", "release"], 2)})
    overdue = [x for x in issues if x["status"] != "done" and x["due"] < c.today.isoformat()]
    blocked = [x for x in issues if x["status"] == "blocked"]
    facts = [x["key"] for x in (overdue + blocked)[:3]] or [issues[0]["key"]]
    return (tpl.format(p=proj), [("list_issues", {"project": proj, "status": "all"},
                                  {"project": proj, "today": c.today.isoformat(), "issues": issues})], facts, None)


def gen_inbox_messages(c):
    i, tpl = c.t(["Triage my inbox — what needs a reply today?", "Anything urgent in my unread email?",
                  "Summarize my unread messages and flag what matters."],
                 ["Faz uma triagem do meu email — o que preciso responder hoje?", "Tem algo urgente nos não lidos?"])
    msgs = []
    for role, _ in c.rng.sample(SENDER_ROLES, c.rng.randint(5, 8)):
        subj = c.rng.choice(EMAIL_SUBJECTS[role]).format(day=c.rng.choice(WEEKDAY), proj=c.rng.choice(["Atlas", "Orion", "Nimbus", "Polaris"]),
                                                         inv=c.rng.randint(1000, 9999), month=c.rng.choice(MONTHS),
                                                         card=c.rng.randint(1000, 9999), org=c.rng.choice(NEWS_ORGS),
                                                         n=c.rng.randint(5, 12))
        name = c.person() if role not in ("newsletter", "bank", "school") else {"newsletter": "Morning Brew Digest",
                                                                               "bank": "Banco Horizonte", "school": "Greenfield School"}[role]
        msgs.append({"from": name, "from_email": f"{name.split()[0].lower()}@{role}.example.com", "subject": subj,
                     "received_at": f"{c.today.isoformat()}T{c.rng.randint(6, 11):02d}:{c.rng.randint(0, 59):02d}",
                     "snippet": f"{subj}. Please get back to me when you can.", "unread": True,
                     "flagged": role in ("manager", "client", "bank") and c.rng.random() < 0.7, "category": role})
    flagged = [m for m in msgs if m["flagged"]] or msgs[:1]
    facts = [m["from"] for m in flagged[:2]]
    return tpl, [("search_email", {"query": "is:unread", "unread_only": True, "max_results": 20}, {"messages": msgs})], facts, None


def gen_package_tracking(c):
    carrier = c.rng.choice(list(CARRIERS))
    num = CARRIERS[carrier]
    for key, width, alpha in (("d18", 18, False), ("d16", 16, False), ("d12", 12, False), ("d10", 10, False),
                              ("d9", 9, False), ("d8", 8, False), ("d7", 7, False), ("A4", 4, True), ("A2", 2, True), ("a", 1, True)):
        pool = "ABCDEFGHJKLMNPQRSTUVWXYZ" if alpha else "0123456789"
        num = num.replace("{" + key + "}", "".join(c.rng.choice(pool) for _ in range(width)))
    i, tpl = c.t(["Where's my package? {carrier} tracking {num}.", "Track {num} ({carrier}) — when will it arrive?",
                  "Can you check on shipment {num}?"],
                 ["Cadê minha encomenda? Rastreio {num} ({carrier}).", "Rastreia {num} pra mim, quando chega?"])
    route = c.city(4)
    steps = ["Label created", "Picked up", "Departed facility", "Arrived at facility", "In transit", "Out for delivery"]
    n_ev = c.rng.randint(4, 6)
    events, t = [], c.today - timedelta(days=n_ev - 1)
    for k in range(n_ev):
        events.append({"time": f"{t.isoformat()}T{6 + 2 * k:02d}:{c.rng.randint(0, 59):02d}",
                       "location": route[min(k * len(route) // n_ev, len(route) - 1)], "status": steps[k]})
        t += timedelta(days=1)
    status = events[-1]["status"]
    eta = c.today + timedelta(days=0 if status == "Out for delivery" else c.rng.randint(1, 4))
    result = {"tracking_number": num, "carrier": carrier, "status": status, "eta": eta.isoformat(),
              "eta_window": f"{wd(eta)} {eta.isoformat()}, {c.rng.randint(8, 12):02d}:00-{c.rng.randint(14, 20):02d}:00",
              "weight_kg": c.r2(0.2, 14, 1), "events": events[::-1]}
    facts = [events[-1]["location"]] + ([f"{eta.day}"] if eta.day > 10 else [])
    return tpl.format(carrier=carrier, num=num), [("track_package", {"tracking_number": num, "carrier": carrier}, result)], facts, None


def gen_sports_stats(c):
    league = c.rng.choice(list(LEAGUES))
    season = f"{c.today.year}" if league == "Brasileirão" else f"{c.today.year}/{str(c.today.year + 1)[-2:]}"
    kind = c.rng.choice(["standings", "standings", "player"])
    if kind == "standings":
        i, tpl = c.t(["{lg} table right now?", "Who's leading the {lg} and by how much?", "Show me the {lg} standings."],
                     ["Como está a tabela do {lg}?", "Quem lidera o {lg} e com quantos pontos?"])
        rows = []
        for team in c.rng.sample(LEAGUES[league], 10):
            pl = c.rng.randint(12, 20)
            w = c.rng.randint(2, pl - 1)
            d = c.rng.randint(0, pl - w)
            gf, ga = c.rng.randint(10, 45), c.rng.randint(8, 35)
            rows.append({"team": team, "played": pl, "won": w, "drawn": d, "lost": pl - w - d, "goals_for": gf,
                         "goals_against": ga, "goal_diff": gf - ga, "points": 3 * w + d})
        rows.sort(key=lambda r: (-r["points"], -r["goal_diff"]))
        for pos, r in enumerate(rows, 1):
            r["position"] = pos
        facts = [f"{rows[0]['team']} {rows[0]['points']}", f"{rows[1]['team']} {rows[1]['points']}"]
        return (tpl.format(lg=league), [("get_sports_stats", {"league": league, "season": season, "kind": "standings"},
                                         {"league": league, "season": season, "standings": rows})], facts, None)
    player = c.rng.choice(PLAYERS)
    team = c.rng.choice(LEAGUES[league])
    i, tpl = c.t(["How is {p} doing this season?", "{p}'s stats this {lg} season?"],
                 ["Como está o {p} nesta temporada?", "Estatísticas do {p} no {lg}?"])
    matches = c.rng.randint(10, 20)
    stats = {"player": player, "team": team, "league": league, "season": season, "matches": matches,
             "minutes": matches * c.rng.randint(55, 90), "goals": c.rng.randint(2, 18), "assists": c.rng.randint(0, 11),
             "shots": c.rng.randint(15, 70), "pass_accuracy_pct": c.r2(68, 92, 1), "xg": c.r2(2, 15, 1),
             "last_5": [{"opponent": o, "goals": c.rng.randint(0, 2), "rating": c.r2(5.8, 9.1, 1)}
                        for o in c.rng.sample([t for t in LEAGUES[league] if t != team], 5)]}
    facts = [f"{player} {stats['goals']}", f"{stats['pass_accuracy_pct']}%"]
    return (tpl.format(p=player, lg=league), [("get_sports_stats", {"league": league, "season": season, "kind": "player",
                                                                     "team_or_player": player}, stats)], facts, None)


# ------------------------------------------------------------------------------------------------ no-tool families

def gen_comparison(c):
    use_en, use_pt, opts, crit = c.rng.choice(COMPARISONS)
    picked = c.rng.sample(opts, c.rng.randint(2, 4))
    joiner = " e " if c.lang == "pt" else " and "
    names = ", ".join(picked[:-1]) + joiner + picked[-1]
    i, tpl = c.t(["{o}: which is the better {u}? Compare on {cr}.", "Help me choose a {u}: {o}.",
                  "Side by side, {o} as a {u}?"],
                 ["{o}: qual é melhor como {u}?", "Me ajuda a escolher {u}: {o}."])
    return tpl.format(o=names, u=use_pt if c.lang == "pt" else use_en, cr=crit), [], picked, None


def gen_concept_explainer(c):
    en, pt = c.rng.choice(CONCEPTS)
    i, tpl = c.t(["Explain {x} — a visual would help.", "Can you show me how {x} works with a chart or diagram?",
                  "ELI5 {x}, with something visual."],
                 ["Me explica {x} com algum visual.", "Como funciona {x}? Um gráfico ajudaria."])
    return tpl.format(x=pt if c.lang == "pt" else en), [], [], None


def gen_how_to_guide(c):
    en, pt, tech = c.rng.choice(HOWTOS)
    i, tpl = c.t(["Walk me through how to {x}.", "Step by step: how do I {x}?", "How do I {x}? Keep it practical."],
                 ["Passo a passo pra {x}?", "Como faço pra {x}?"])
    slots = [["steps", "list"], ["code"]] if tech else [["steps", "list"]]
    return tpl.format(x=pt if c.lang == "pt" else en), [], [], slots


def gen_travel_itinerary(c):
    city = c.city()
    n = c.rng.randint(2, 5)
    who_en, who_pt = c.rng.choice(TRIP_WHO)
    int_en, int_pt = c.rng.choice(TRIP_INTERESTS)
    i, tpl = c.t(["Plan {n} days in {city} for {w}. We like {it}.", "{n}-day {city} itinerary for {w}, into {it}?"],
                 ["Monta um roteiro de {n} dias em {city} pra {w}. Curtimos {it}."])
    pt_ = c.lang == "pt"
    return tpl.format(n=n, city=city, w=who_pt if pt_ else who_en, it=int_pt if pt_ else int_en), [], [city], None


def gen_info_collection_form(c):
    en, pt = c.rng.choice(FORM_ASKS)
    return (pt if c.lang == "pt" else en), [], [], None


def gen_text_summary(c):
    kind = c.rng.choice(["meeting", "reviews", "lease"])
    p1, p2, p3 = c.person(), c.person(), c.person()
    if kind == "meeting":
        spend, budget = c.r2(18_000, 95_000), float(c.rng.randrange(20_000, 100_000, 1000))
        launch = c.today + timedelta(days=c.rng.randint(10, 60))
        vendors = c.rng.sample(["Acme Logistics", "Brightline Media", "Kestrel Labs", "Northwind Supply", "Orbit Print"], 2)
        nps1, nps2 = c.rng.randint(18, 40), c.rng.randint(25, 60)
        text = (f"Notes from the {c.rng.choice(['marketing', 'ops', 'product'])} sync:\n"
                f"- {p1} reported Q3 spend at ${spend:,.2f} against a budget of ${budget:,.0f}.\n"
                f"- Launch of Project {c.rng.choice(['Atlas', 'Orion', 'Nimbus', 'Polaris'])} moved to {launch.isoformat()}; {p2} owns the checklist.\n"
                f"- {p3} will send the vendor shortlist ({vendors[0]}, {vendors[1]}) by Friday.\n"
                f"- NPS went from {nps1} to {nps2} after the onboarding change.")
        facts = [f"{p1.split()[0]} {spend}", p2.split()[0], vendors[0], f"{nps2}"]
        i, tpl = c.t(["Turn these notes into a clear summary with action items:\n\n{x}", "Summarize this for my team:\n\n{x}"],
                     ["Transforma essas notas num resumo com próximos passos:\n\n{x}"])
    elif kind == "reviews":
        prod = c.rng.choice(["the Kettle Pro 2", "the TrailLite tent", "the Nova smartwatch", "the FlexDesk"])
        revs = []
        for k in range(c.rng.randint(4, 6)):
            stars = c.rng.randint(1, 5)
            point = c.rng.choice(["battery lasts {h} hours", "arrived in {d} days", "costs ${p}", "weighs {w} kg"]).format(
                h=c.rng.randint(11, 60), d=c.rng.randint(2, 9), p=c.rng.randint(39, 299), w=c.r2(0.4, 3.2, 1))
            revs.append(f"Review {k + 1} ({stars}/5) by {c.person().split()[0]}: {point}; "
                        f"{c.rng.choice(['would buy again', 'returned it', 'mixed feelings', 'great value'])}.")
        text = "\n".join(revs)
        facts = [prod.split()[-1] if prod.split()[-1][0].isupper() else prod.split()[-2]]
        i, tpl = c.t(["Here are reviews for {p}. What do people like and dislike?\n\n{x}"],
                     ["Avaliações de {p}. O que o pessoal gosta e não gosta?\n\n{x}"])
        tpl = tpl.replace("{p}", prod)
    else:
        rent = float(c.rng.randrange(900, 4200, 25))
        dep = rent * c.rng.choice([1, 2])
        start = c.today + timedelta(days=c.rng.randint(15, 60))
        notice = c.rng.choice([30, 60, 90])
        text = (f"LEASE SUMMARY. Tenant: {p1}. Landlord: {p2}. Term: 12 months starting {start.isoformat()}. "
                f"Monthly rent: ${rent:,.2f}, due on the 5th; late fee ${c.rng.randint(25, 95)} after a {c.rng.randint(3, 7)}-day grace period. "
                f"Security deposit: ${dep:,.2f}. Either party may end the lease with {notice} days' written notice. "
                f"Pets allowed with a ${c.rng.randint(150, 600)} pet deposit.")
        facts = [f"{rent}", f"{dep}", f"{notice}"]
        i, tpl = c.t(["What are the key terms in this lease?\n\n{x}", "Pull out the important numbers from this:\n\n{x}"],
                     ["Quais os pontos principais deste contrato?\n\n{x}"])
    return tpl.format(x=text), [], facts, None


def gen_user_data_viz(c):
    kind = c.rng.choice(["monthly", "grades", "daily", "xy"])
    if kind == "monthly":
        start = c.rng.randint(0, 6)
        rows = [(MONTHS[(start + k) % 12], c.rng.randint(1200, 48000)) for k in range(c.rng.randint(6, 12))]
        header, slots = "month,sales", [["timeseries", "category_chart"], ["table", "kpi"]]
        i, tpl = c.t(["Chart my sales and tell me the best and worst month:\n\n{x}", "Visualize this:\n\n{x}"],
                     ["Faz um gráfico das minhas vendas e me diz o melhor e o pior mês:\n\n{x}"])
    elif kind == "grades":
        rows = [(c.rng.choice(FIRST) + f" {chr(65 + k)}.", c.rng.randint(41, 100)) for k in range(c.rng.randint(8, 14))]
        header, slots = "student,score", [["category_chart"], ["table", "kpi"]]
        i, tpl = c.t(["Here are my class's test scores. Plot them and point out who needs help:\n\n{x}"],
                     ["Notas da turma. Faz um gráfico e mostra quem precisa de ajuda:\n\n{x}"])
    elif kind == "daily":
        d0 = c.today - timedelta(days=14)
        rows = [((d0 + timedelta(days=k)).isoformat(), c.rng.randint(150, 9000)) for k in range(14)]
        header, slots = "date,visitors", [["timeseries", "category_chart"], ["table", "kpi"]]
        i, tpl = c.t(["Website visitors for the last two weeks. Show me the trend:\n\n{x}"],
                     ["Visitantes do site nas últimas duas semanas. Mostra a tendência:\n\n{x}"])
    else:
        slope = c.rng.uniform(0.8, 3.5)
        rows = [(round(x, 1), round(slope * x + c.rng.uniform(-6, 6), 1)) for x in sorted(c.rng.uniform(11, 60) for _ in range(10))]
        header, slots = "temperature_c,yield_g", [["scatter", "timeseries"], ["table", "kpi"]]
        i, tpl = c.t(["My experiment data. Is there a relationship?\n\n{x}"],
                     ["Dados do meu experimento. Tem relação entre as variáveis?\n\n{x}"])
    text = header + "\n" + "\n".join(f"{a},{b}" for a, b in rows)
    hi, lo = max(rows, key=lambda r: r[1]), min(rows, key=lambda r: r[1])
    facts = [f"{hi[1]}", f"{lo[1]}"] if kind == "xy" else [f"{hi[0]} {hi[1]}", f"{lo[0]} {lo[1]}"]
    return tpl.format(x=text), [], facts, slots


def gen_planning_calculator(c):
    kind = c.rng.choice(["loan", "savings", "fuel", "growth", "race"])
    if kind == "loan":
        p, r, y = float(c.rng.randrange(80_000, 600_000, 5000)), c.r2(3.5, 8.5, 2), c.rng.choice([15, 20, 25, 30])
        i_m, n = r / 1200, y * 12
        pay = p * i_m / (1 - (1 + i_m) ** -n)
        i, tpl = c.t(["Monthly payment on a ${p:,.0f} mortgage at {r}% for {y} years? Show how the balance goes down.",
                      "If I borrow ${p:,.0f} at {r}% APR over {y} years, what do I pay each month and in total interest?"],
                     ["Qual a parcela de um financiamento de ${p:,.0f} a {r}% ao ano em {y} anos?"])
        facts = [f"{round(pay, 2)}"]
        req = tpl.format(p=p, r=r, y=y)
    elif kind == "savings":
        goal, have, m = float(c.rng.randrange(3000, 60000, 500)), float(c.rng.randrange(0, 2500, 100)), c.rng.choice([12, 18, 24, 36])
        monthly = (goal - have) / m
        i, tpl = c.t(["I want ${g:,.0f} in {m} months and have ${h:,.0f} saved. How much per month? Show the plan.",
                      "Savings plan: goal ${g:,.0f}, {m} months, starting with ${h:,.0f}. No interest."],
                     ["Quero juntar ${g:,.0f} em {m} meses e já tenho ${h:,.0f}. Quanto por mês?"])
        facts = [f"{round(monthly, 2)}"]
        req = tpl.format(g=goal, m=m, h=have)
    elif kind == "fuel":
        km, cons, price = c.rng.randint(180, 1600), c.r2(4.8, 9.5, 1), c.r2(1.45, 2.15, 2)
        liters = km * cons / 100
        i, tpl = c.t(["Road trip of {km} km, my car does {c} L/100km, fuel is {p} per liter. Total fuel and cost?"],
                     ["Viagem de {km} km, meu carro faz {c} L/100km e o litro custa {p}. Quanto vou gastar?"])
        facts = [f"{round(liters, 1)}", f"{round(liters * price, 2)}"]
        req = tpl.format(km=km, c=cons, p=price)
    elif kind == "growth":
        p, r, y = float(c.rng.randrange(1000, 50000, 500)), c.r2(3, 11, 1), c.rng.randint(5, 25)
        fv = p * (1 + r / 100) ** y
        i, tpl = c.t(["If I invest ${p:,.0f} at {r}% a year compounded annually, what will it be in {y} years? Year by year please."],
                     ["Se eu investir ${p:,.0f} a {r}% ao ano (juros compostos anuais), quanto terei em {y} anos?"])
        facts = [f"{round(fv, 2)}"]
        req = tpl.format(p=p, r=r, y=y)
    else:
        i, tpl = c.t(["Convert these race distances to miles: 5K, 10K, half marathon, marathon."],
                     ["Converte essas distâncias de corrida pra milhas: 5K, 10K, meia maratona e maratona."])
        facts = ["3.11", "6.21", "13.11", "26.22"]
        req = tpl
    return req, [], facts, None


def gen_recipe(c):
    dish = c.rng.choice(DISHES)
    n = c.rng.randint(2, 8)
    i, tpl = c.t(["Recipe for {d}, serves {n}?", "I want to make {d} tonight for {n} people. Ingredients and steps?",
                  "How do I cook {d}? Quantities for {n}, please."],
                 ["Receita de {d} pra {n} pessoas?", "Quero fazer {d} hoje pra {n} pessoas. Ingredientes e modo de preparo?"])
    return tpl.format(d=dish, n=n), [], [dish], None


def gen_quiz_flashcards(c):
    en, pt, key = c.rng.choice(QUIZ_TOPICS)
    n = c.rng.choice([5, 6, 8, 10])
    i, tpl = c.t(["Quiz me on {t}: {n} multiple-choice questions.", "Make {n} flashcards to study {t}.",
                  "Test me on {t} — {n} questions, then tell me what I got right."],
                 ["Faz um quiz de {n} perguntas sobre {t}.", "Cria {n} flashcards pra eu estudar {t}."])
    return tpl.format(t=pt if c.lang == "pt" else en, n=n), [], [key], None


def gen_text_only(c):
    city = c.city()
    i, tpl = c.t(["cheers, the {city} plan is perfect, nothing else for now", "good morning! quick one: is {n} a prime number?",
                  "what's the capital of {country}?", "translate 'see you at the station at {h}' into Spanish",
                  "make this sound more polite: 'send me the file today'", "tell me a one-line joke about {topic}",
                  "how do you spell 'necessary' — one c or two?", "what does the acronym {acr} stand for?",
                  "say hi to my sister {name}, she's reading over my shoulder"],
                 ["valeu, era isso mesmo que eu precisava pra {city}!", "bom dia! {n} é número primo?",
                  "qual a capital da {country_pt}?", "traduz 'te vejo na estação às {h}' pro inglês",
                  "deixa essa frase mais educada: 'me manda o arquivo hoje'", "me conta uma piada curta sobre {topic_pt}"])
    country, country_pt = c.rng.choice([("Canada", "Austrália"), ("Australia", "Nova Zelândia"), ("Norway", "Noruega"),
                                        ("Kenya", "Colômbia"), ("Chile", "Finlândia"), ("Vietnam", "Polônia")])
    req = tpl.format(city=city, n=c.rng.choice([91, 97, 119, 127, 133, 211, 221, 257]), country=country,
                     country_pt=country_pt, h=f"{c.rng.randint(6, 11)}:{c.rng.choice(['00', '15', '30', '45'])}",
                     topic=c.rng.choice(["databases", "cats", "meetings", "coffee"]),
                     topic_pt=c.rng.choice(["programadores", "segunda-feira", "café"]),
                     acr=c.rng.choice(["NASA", "HTTP", "GDP", "SCUBA"]), name=c.rng.choice(FIRST))
    return req, [], [], None


GENERATORS = {name[4:]: fn for name, fn in globals().items() if name.startswith("gen_") and callable(fn)}


# ------------------------------------------------------------------------------------------------ assembly

def edge_payload(rng):
    return rng.choice([{"error": {"code": 503, "message": "Upstream service unavailable, try again later."}},
                       {"results": [], "total": 0, "message": "No results found."}])


def make_item(seed, fam, k, families):
    rng = random.Random(f"{GEN_VERSION}:{seed}:{fam['id']}:{k}")
    lang = "pt" if rng.random() < PT_SHARE else "en"
    today = date(2026, 12, 7) + timedelta(days=rng.randint(-45, 20))
    c = Ctx(rng, lang, today)
    req, calls, facts, slots = GENERATORS[fam["id"]](c)
    tools = fam.get("tools") or []
    tool_calls, tool_results = [], []
    edge = None
    if calls and rng.random() < EDGE_SHARE:
        edge = edge_payload(rng)
        name, args, _ = calls[-1]
        calls = calls[:-1] + [(name, args, edge)]
        edge = "error" if "error" in edge else "empty"
        facts, slots = [], [["callout", "text"]]
    for n, (name, args, result) in enumerate(calls):
        cid = f"call_{n}"
        tool_calls.append({"id": cid, "type": "function", "function": {"name": name, "arguments": args}})
        tool_results.append({"tool_call_id": cid, "name": name, "content": json.dumps(result, ensure_ascii=False)})
    expected_mode = "text" if fam["group"] == "text" else "ui"
    return {
        "id": f"eval-s{seed}-{fam['id']}-{k:03d}", "seed": seed, "generator": GEN_VERSION, "family": fam["id"],
        "group": fam["group"], "split": fam["split"], "reserved": fam["split"] == "eval", "language": lang,
        "today": today.isoformat(), "user_request": req, "history": [], "tools": tools, "tool_calls": tool_calls,
        "tool_results": tool_results, "required_facts": [str(f) for f in facts], "facts_checkable": True,
        "expected_slots": slots or fam.get("expected_components") or [], "expected_mode": expected_mode,
        "edge_case": edge,
    }


def generate(seed, per_family=12, reserved_mult=2, text_mult=2):
    families, _ = load_taxonomy()
    missing = set(families) - set(GENERATORS)
    if missing:
        raise SystemExit(f"no generator for families: {sorted(missing)}")
    items = []
    for fid, fam in families.items():
        n = per_family * (reserved_mult if fam["split"] == "eval" else text_mult if fam["group"] == "text" else 1)
        items += [make_item(seed, fam, k, families) for k in range(n)]
    return items


def check_item(it, families):
    """Structural checks: tool calls name a declared tool and carry its required arguments; facts have atoms."""
    names = {t["function"]["name"]: t["function"]["parameters"] for t in it["tools"]}
    for call in it["tool_calls"]:
        fn = call["function"]
        assert fn["name"] in names, (it["id"], fn["name"])
        missing = set(names[fn["name"]].get("required", [])) - set(fn["arguments"])
        assert not missing, (it["id"], missing)
        extra = set(fn["arguments"]) - set(names[fn["name"]]["properties"])
        assert not extra, (it["id"], extra)
    assert len(it["tool_calls"]) == len(it["tool_results"])
    assert it["user_request"].strip()
    assert it["family"] in families


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-family", type=int, default=12)
    ap.add_argument("--reserved-mult", type=int, default=2, help="item multiplier for the families reserved for the eval")
    ap.add_argument("--text-mult", type=int, default=2, help="item multiplier for the text-only control family")
    args = ap.parse_args()
    items = generate(args.seed, args.per_family, args.reserved_mult, args.text_mult)
    families, _ = load_taxonomy()
    for it in items:
        check_item(it, families)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    by = {}
    for it in items:
        key = "reserved" if it["reserved"] else "seen"
        by[key] = by.get(key, 0) + 1
    print(json.dumps({"seed": args.seed, "items": len(items), **by,
                      "pt": sum(it["language"] == "pt" for it in items),
                      "edge_cases": sum(bool(it["edge_case"]) for it in items)}))


if __name__ == "__main__":
    main()
