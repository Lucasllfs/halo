"""Theme banks for the real-data queries. EVAL_* themes are written first and never reach a training query;
reserved families (recipes, quizzes, package tracking, sports stats) appear in neither."""

import re

# Subjects held out for the real-data eval subset.
EVAL_NEWS = [
    "deep-sea mining negotiations", "space debris removal missions", "lithium battery recycling plants",
    "museum theft investigations", "vertical farming companies", "European night train routes",
    "coral reef restoration", "enhanced geothermal drilling", "rural satellite internet rollout",
    "historic lighthouse preservation", "seed vault deposits", "amphibious aircraft development",
    "urban beekeeping rules", "glacier monitoring expeditions", "public library funding votes",
    "hydrogen ferry trials", "sandstorm forecasting", "ancient shipwreck discoveries",
    "cork industry in the Mediterranean", "tiny house zoning changes", "kelp farming investment",
    "dark sky reserve designations",
    "pesca artesanal no litoral brasileiro", "restauração de azulejos em Portugal", "ferrovias de passageiros no interior do Brasil",
    "produção de queijo artesanal e regulamentação", "arqueologia na Amazônia", "energia das ondas em Portugal",
]
EVAL_WEB = [
    "how passkeys sync between devices", "airline rules for carrying e-bike batteries",
    "cold climate heat pump installation costs", "legal rules for keeping bees in a city",
    "how the EU entry/exit system works at the border", "how to apostille a birth certificate",
    "testing a home for radon", "noise rules for short-term rentals", "how optical glass sorting works in recycling",
    "workplace accommodations for ADHD", "what a lunar south pole mission needs to survive the night",
    "differences between OLED and microLED screens", "how tree-ring dating works", "rules for foraging mushrooms in public forests",
    "how a seed library works", "what a living will covers", "how tidal locking happens", "restoring a cast iron radiator",
    "adopting a retired working dog", "how sourcing of conflict-free minerals is audited",
    "importing a classic car", "how stormwater fees are calculated",
    "como funciona o apostilamento de diploma", "regras para criar abelhas sem ferrão", "como pedir cidadania italiana por casamento",
    "como funciona a tarifa branca de energia", "o que muda com o sistema de entrada e saída da União Europeia",
    "como registrar uma marca de artesanato",
]
EVAL_SHOPPING = [
    "mechanical watches under $500", "portable power stations", "color e-readers", "beginner telescopes",
    "gooseneck electric kettles", "sewing machines for beginners", "inflatable kayaks", "indoor air quality monitors",
    "35mm film cameras", "standing desk converters", "basement dehumidifiers", "cargo e-bikes", "soldering stations",
    "bird feeder cameras", "label makers", "weighted blankets", "pottery wheels for home", "solar generators for camping",
    "relógio mecânico até R$ 2.000", "máquina de costura para iniciantes", "desumidificador para quarto", "telescópio para iniciantes",
]
EVAL_PLACES = [
    ("board game cafés", "Ghent, Belgium"), ("climbing gyms", "Innsbruck, Austria"),
    ("independent bookshops", "Ljubljana, Slovenia"), ("public saunas", "Tampere, Finland"),
    ("night markets", "Chiang Rai, Thailand"), ("makerspaces", "Leeds, United Kingdom"),
    ("thermal baths", "Pécs, Hungary"), ("vinyl record shops", "Antwerp, Belgium"), ("pottery studios", "Bergen, Norway"),
    ("rooftop cinemas", "Perth, Australia"), ("tea houses", "Uji, Japan"), ("botanical gardens", "Coimbra, Portugal"),
    ("food halls", "Aarhus, Denmark"), ("dog-friendly cafés", "Brno, Czechia"),
    ("sebos e livrarias", "Pelotas, Brasil"), ("cafés com música ao vivo", "Diamantina, Brasil"),
    ("ateliês de cerâmica", "Caldas da Rainha, Portugal"), ("feiras de artesanato", "Olinda, Brasil"),
]
EVAL_HOTEL_CITIES = [
    "Tartu, Estonia", "Gdańsk, Poland", "Ushuaia, Argentina", "Hobart, Australia", "Luang Prabang, Laos",
    "Windhoek, Namibia", "Tromsø, Norway", "Matera, Italy", "Salta, Argentina", "Kanazawa, Japan",
    "Plovdiv, Bulgaria", "Sucre, Bolivia", "Piran, Slovenia", "Kotor, Montenegro", "Akureyri, Iceland",
    "Alter do Chão, Brasil", "Évora, Portugal", "Bonito, Brasil",
]

TRAIN_NEWS = [
    "AI regulation", "electric vehicle sales", "central bank interest rates", "climate summit outcomes",
    "Mars and Moon missions", "city public transit expansion", "major data breaches", "housing market trends",
    "public health alerts", "semiconductor supply", "solar and wind capacity", "video game industry layoffs",
    "streaming service price changes", "new smartphone launches", "crop prices and harvests", "airline industry changes",
    "school and university policy", "labor strikes", "cancer treatment trials", "wildlife conservation",
    "Brazilian economy", "Portuguese housing policy", "Latin American startups", "crypto regulation",
    "electric aviation", "drought and water supply", "archaeology finds", "nuclear power plants",
    "social media laws for teenagers", "retail holiday season", "battery technology", "cybersecurity for hospitals",
    "robotics in warehouses", "film festival announcements", "inflation and cost of living", "James Webb telescope",
    "wildfire season", "open source software", "remote work policies", "electric grid reliability",
    "economia brasileira", "tecnologia em Portugal", "clima no Brasil", "saúde pública no Brasil", "mercado de trabalho",
]
TRAIN_WEB = [
    "digital nomad visa requirements", "intermittent fasting evidence", "how compound interest works with taxes",
    "tenant rights when a landlord raises rent", "choosing a first programming language", "symptoms of vitamin D deficiency",
    "how to dispute a credit card charge", "what changed in the latest Python release", "how mRNA vaccines work",
    "rules for flying with a pet", "home battery storage payback", "how to improve sleep quality",
    "freelancer tax deductions", "how VPNs protect privacy", "buying a used car checklist", "how to start composting",
    "differences between ETFs and mutual funds", "USB-C charging standards", "how to prepare for a half marathon",
    "student loan repayment options", "how solar panels degrade over time", "keyboard shortcuts productivity research",
    "how to set up two-factor authentication", "what causes migraines", "sustainable travel certifications",
    "how container shipping affects prices", "learning a language as an adult research", "managing a shared household budget",
    "como funciona o Pix parcelado", "direitos do consumidor em compras online", "como declarar imposto de renda autônomo",
    "visto de residência em Portugal", "como melhorar a qualidade do sono",
]
TRAIN_SHOPPING = [
    "noise cancelling headphones", "laptops for students", "running shoes", "espresso machines", "robot vacuums",
    "baby strollers", "ergonomic office chairs", "budget smartphones", "gaming monitors", "kitchen knife sets",
    "camping tents", "gifts for dads who cook outdoors", "smartwatches", "wireless earbuds", "4K TVs", "air fryers",
    "mechanical keyboards", "backpacks for commuting", "electric scooters", "mattresses in a box", "air purifiers",
    "action cameras", "tablets for drawing", "home routers mesh wifi", "electric toothbrushes", "winter jackets",
    "notebook para programar", "celular custo-benefício", "cafeteira expresso", "fone com cancelamento de ruído",
    "cadeira ergonômica para home office",
]
TRAIN_PLACES = [
    "vegan restaurants", "coworking spaces", "family friendly cafés", "dog parks", "late night food", "ramen shops",
    "bakeries with good sourdough", "gyms with day passes", "museums to visit on a rainy day", "specialty coffee",
    "rooftop bars", "playgrounds and kid activities", "yoga studios", "live music venues", "farmers markets",
    "seafood restaurants", "quiet places to study", "bike rental shops", "art galleries", "brunch spots",
]
TRAIN_CITIES = [
    "Lisbon", "Paris", "Tokyo", "New York", "London", "Barcelona", "Rome", "Berlin", "Amsterdam", "Bangkok", "Istanbul",
    "Prague", "Vienna", "Kyoto", "Seoul", "Mexico City", "Buenos Aires", "Rio de Janeiro", "São Paulo", "Florianópolis",
    "Porto", "Madrid", "Seville", "Edinburgh", "Dublin", "Copenhagen", "Stockholm", "Chicago", "San Francisco", "Austin",
    "Montreal", "Toronto", "Vancouver", "Sydney", "Melbourne", "Singapore", "Taipei", "Marrakech", "Cape Town",
    "Cartagena", "Medellín", "Lima", "Santiago", "Gramado", "Salvador", "Recife", "Fortaleza", "Curitiba", "Belo Horizonte",
]
TRAIN_STAYS = [
    "couple's weekend", "family with two kids", "solo remote worker who needs fast wifi", "conference trip",
    "budget backpacker", "anniversary splurge", "traveling with a dog", "near the airport for an early flight",
    "walkable old town", "long stay of several weeks",
]

# Subjects of the eval-only families (families.yaml): never asked, and results about them are dropped.
BLOCKED_RE = re.compile(
    r"\b(recipes?|receitas? (de|para)|ingredients? for|how to (cook|bake)|como (fazer|assar|cozinhar)|flash ?cards?|"
    r"quiz(zes)?|tracking number|track (my )?(package|parcel)|rastreio|rastreamento|standings|league table|"
    r"match results?|box score|player stats|tabela do (brasileir|campeonato)|placar|classifica[cç][aã]o do campeonato)\b",
    re.I)


def _keys():
    """Lower-cased phrases that mark a request as belonging to an eval theme."""
    phrases = [t.lower() for t in EVAL_NEWS + EVAL_WEB + EVAL_SHOPPING]
    phrases += [city.split(",")[0].lower() for _, city in EVAL_PLACES] + [c.split(",")[0].lower() for c in EVAL_HOTEL_CITIES]
    phrases += ["passkey", "e-bike batter", "heat pump", "beekeep", "apostil", "radon", "mechanical watch", "power station",
                "e-reader", "telescope", "kettle", "sewing machine", "kayak", "air quality monitor", "film camera",
                "dehumidifier", "cargo e-bike", "soldering", "bird feeder", "label maker", "weighted blanket",
                "pottery", "board game caf", "climbing gym", "bookshop", "sauna", "night market", "makerspace",
                "thermal bath", "vinyl record", "relógio mecânico", "desumidificador", "telescópio", "lighthouse",
                "deep-sea mining", "space debris", "night train", "coral reef", "geothermal", "shipwreck", "abelha"]
    return sorted(set(phrases), key=len, reverse=True)


EVAL_KEYS_RE = re.compile("|".join(re.escape(k) for k in _keys()), re.I)
