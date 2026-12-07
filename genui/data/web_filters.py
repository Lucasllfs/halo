"""What real web content stays out of a public dataset: social networks, paywalled outlets, people-search and
user-profile pages, personal contact data, reserved eval topics. Also trims snippets and page excerpts."""

import json
import re
from urllib.parse import urlsplit

SOCIAL = (
    "facebook.com", "fbsbx.com", "fbcdn.net", "instagram.com", "cdninstagram.com", "x.com", "twitter.com", "twimg.com",
    "tiktok.com", "reddit.com", "redd.it", "redditmedia.com", "quora.com", "linkedin.com", "licdn.com", "pinterest.com",
    "pinimg.com", "youtube.com", "youtu.be", "ytimg.com", "threads.net", "threads.com", "vk.com", "snapchat.com",
    "tumblr.com", "t.me", "telegram.org", "discord.com", "whatsapp.com", "medium.com", "substack.com", "bsky.app",
    "mastodon.social", "nextdoor.com", "weibo.com", "xiaohongshu.com", "stackexchange.com", "stackoverflow.com",
)
PAYWALL = (
    "nytimes.com", "wsj.com", "ft.com", "economist.com", "bloomberg.com", "washingtonpost.com", "theatlantic.com",
    "newyorker.com", "businessinsider.com", "barrons.com", "telegraph.co.uk", "thetimes.com", "thetimes.co.uk",
    "latimes.com", "bostonglobe.com", "theinformation.com", "hbr.org", "foreignpolicy.com", "wired.com",
    "folha.uol.com.br", "estadao.com.br", "oglobo.globo.com", "valor.globo.com", "publico.pt", "expresso.pt",
    "nzz.ch", "lemonde.fr", "elpais.com", "scmp.com", "seekingalpha.com", "statnews.com",
)
PERSONAL = (
    "whitepages.com", "spokeo.com", "truepeoplesearch.com", "fastpeoplesearch.com", "beenverified.com", "radaris.com",
    "legacy.com", "findagrave.com", "mylife.com", "zoominfo.com", "rocketreach.co", "jusbrasil.com.br", "escavador.com",
    "yelp.com", "tripadvisor.com", "tripadvisor.com.br", "tripadvisor.co.uk", "tripadvisor.pt", "reclameaqui.com.br",
    "trustpilot.com", "glassdoor.com", "glassdoor.com.br",
)
BLOCKED_DOMAINS = SOCIAL + PAYWALL + PERSONAL
PERSONAL_PATH = re.compile(r"/(profile|profiles|user|users|member|members|author|authors|people|perfil|usuario|autor|"
                           r"obituar|ShowTopic|ShowUserReviews)[/_-]", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?<![\w/.-])(\+\d{1,3}[ .-]?)?(\(\d{2,4}\)[ .-]?|\d{2,4}[ .-])\d{3,5}[ .-]\d{4}(?![\w/-])")
PAYWALL_TEXT = re.compile(
    r"subscribe to (continue|read|keep reading)|subscribers? only|already a subscriber|to continue reading|"
    r"assine para (continuar|ler)|conte[uú]do exclusivo para assinantes|are you a robot|verify you are (a )?human|"
    r"enable javascript and cookies|access denied", re.I)
URL_IN_TEXT = re.compile(r"https?://[^\s\"'<>\[\]]+")
MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")


def one_line(record):
    """A record as one JSONL line that every line splitter reads as one."""
    text = json.dumps(record, ensure_ascii=False)
    return text.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029").replace("\x85", "\\u0085")


def domain(url):
    host = (urlsplit(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def blocked_url(url):
    """Why a result URL stays out, or None."""
    if not url or not url.startswith("https://") and not url.startswith("http://"):
        return "not http"
    host = domain(url)
    for name, group in (("social", SOCIAL), ("paywall", PAYWALL), ("personal", PERSONAL)):
        if any(host == d or host.endswith("." + d) for d in group):
            return name
    if PERSONAL_PATH.search(urlsplit(url).path):
        return "profile page"
    if urlsplit(url).path.lower().endswith(".pdf"):
        return "pdf"
    return None


def clean_text(text, limit):
    """One line, markdown markers and phone numbers removed, cut at a word boundary."""
    text = MD_LINK.sub(r"\1", MD_IMAGE.sub(" ", text or ""))
    text = re.sub(r"(^|\s)#{1,6}\s+|\*\*|__|`|\\", r"\1", text)
    text = re.sub(r"\s+", " ", PHONE.sub("", text)).strip()
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(",;:.") + "…"


def page_excerpt(markdown, limit=2000):
    """The head of a scraped page: images and link targets dropped, lines kept, phone numbers removed."""
    text = MD_LINK.sub(r"\1", MD_IMAGE.sub("", markdown or ""))
    lines = [line.rstrip() for line in PHONE.sub("", text).splitlines()]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "\n…"


def has_personal_data(text):
    return bool(EMAIL.search(text or ""))
