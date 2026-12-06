"""Image URLs in a conversation context and image use in an OpenUI answer."""

import json
import re

IMAGE_COMPONENTS = {"Image", "ImageBlock", "ImageGallery", "ImageText", "ImageTextLarge"}
IMAGE_EXT = re.compile(r"\.(jpe?g|png|webp|gif|avif|svg)(\?|#|$)", re.I)
IMAGE_KEY = re.compile(r"(image|img|thumb|photo|picture|avatar|poster|cover|banner|logo)", re.I)
IMAGE_HOST = re.compile(r"^https?://(picsum\.photos|images\.unsplash\.com|i\.ytimg\.com)/", re.I)
URL_RE = re.compile(r"https?://[^\s\"'<>()\[\]]+")


def _walk(obj, key=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, k)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v, key)
    elif isinstance(obj, str):
        yield key, obj


def is_image_url(url, key=""):
    return url.startswith(("http://", "https://")) and bool(
        IMAGE_KEY.search(key) or IMAGE_EXT.search(url) or IMAGE_HOST.match(url))


def image_urls(payload):
    """Image URLs in a tool result, message or any JSON value (a JSON string is parsed first)."""
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            pass
    found = []
    for key, text in _walk(payload):
        if text.startswith(("http://", "https://")) and " " not in text.strip():
            if is_image_url(text, key):
                found.append(text)
        else:
            found += [u for u in URL_RE.findall(text) if is_image_url(u.rstrip(".,;"))]
    return list(dict.fromkeys(found))


def uses_image(verdict, context_urls=()):
    """The UI holds an image component, an image URL, or one of the context's image URLs."""
    if IMAGE_COMPONENTS & set(verdict.get("components", [])):
        return True
    literals = [x for x in verdict.get("literals", []) if isinstance(x, str)]
    return any(is_image_url(x) or x in context_urls for x in literals)
