"""Phrases in a teacher's reasoning that point at a prompt the student never sees (the teacher's system prompt,
its rules and examples). The student's rows carry only the one-line trigger, so these are rewritten."""

import re

_NOUN = r"(?:rules?|instructions?|guidelines?|guidance|system prompt|prompt|examples?|spec|specification)"
CITATION_RE = re.compile(
    r"(?:"
    r"\binline[- ]mode\b"
    r"|\bsystem[- ](?:prompt|message|instructions?|rules?)\b"
    r"|\b(?:chat[- ]app|app|chat|style|design|format(?:ting)?|response|output|mode|openui(?:-lang)?|ui|library|developer|"
    r"top[- ]level|general|final|above|given|stated|provided)[- ](?:rules?|instructions?|guidelines?|guide|prompt)\b"
    r"|\b(?:per|by|under|following|follow|obey|respect|according to|as per|based on)\s+(?:the\s+|these\s+|those\s+|our\s+|my\s+)?"
    r"(?:\w+\s+){0,2}?(?:rules?|instructions?|guidelines?|guidance|prompt|examples|spec)\b(?!\s+of\b)"
    r"|\b(?:the|these|those|our|my)\s+(?:\w+\s+)?(?:rules|instructions|guidelines)\b(?!\s+(?:of|for|on|about)\b)"
    r"|\bthe\s+(?:rule|instruction|guideline|guidance|prompt|spec)\b(?!\s+(?:of|for|on|about)\b)"
    r"|\bthe\s+(?:\w+\s+)?examples\b(?!\s+(?:of|for|on|about|above in the (?:data|results))\b)"
    r"|\b(?:rules?|instructions?|guidelines?|prompt)\s+(?:say|says|state|states|require|requires|ask|asks|forbid|forbids|allow|allows|want|wants|mandate|mandates|suggest|suggests|tell|tells)\b"
    r"|\brules?\s*:\s"
    r"|\b(?:we(?:'re| are| were)|i(?:'m| am| was))\s+(?:told|instructed)\b"
    r"|\bas instructed\b"
    r"|\b(?:system|prompt|section|top|first line|spec|mode|format|developer)\s+(?:says|states|requires|asks|wants|mandates|forbids)\b"
    r"|\b(?:the|that|this)\s+(?:very\s+)?(?:first|top)\s+line\s+says\b"
    r"|\b(?:it|we)\s+(?:also\s+)?says?\s+(?:to\s+)?[\"“]"
    r"|\brequired\s+(?:interface\s+|output\s+|response\s+)?format\b|\b(?:interface|format|output)\s+requirement\b"
    r"|\bexample\s+\d+\b|\bfollows?\s+the\s+[\w /-]{0,30}pattern\b"
    r")", re.I)
# the user's own instructions are part of the conversation the student sees
USER_OWNED_RE = re.compile(r"\b(?:user'?s?|their|his|her|recipe|setup|install(?:ation)?|assembly|care|washing|dosage)\s+"
                           r"(?:\w+\s+)?(?:rules?|instructions?|guidelines?|prompt|examples?)\b", re.I)


def citations(text):
    """Spans of ``text`` that cite the hidden prompt."""
    owned = [m.span() for m in USER_OWNED_RE.finditer(text or "")]
    return [m for m in CITATION_RE.finditer(text or "") if not any(a <= m.start() < b for a, b in owned)]


_WORDS = re.compile(r"[a-zà-ú']+")


def _grams(text, n):
    words = _WORDS.findall(text.lower())
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def quotes_prompt(text, prompt_grams, n=7):
    """True when the reasoning repeats a stretch of ``n`` words of the teacher's prompt."""
    return bool(_grams(text or "", n) & prompt_grams)


def prompt_grams(texts, n=7):
    return set().union(*(_grams(t, n) for t in texts))


# "Per the rules, ..." and its close variants: the clause after it is already the model's own judgment.
_LEAD = re.compile(
    r"(?:\b(?:so|thus|therefore|hence|and|also)[,]?\s+)?\b(?:per|following|according to|as per|under|by)\s+(?:the\s+|these\s+)?"
    r"(?:(?:chat[- ]app|chat|app|inline[- ]mode|style|system|general|format|mode)\s+)?"
    r"(?:rules?|instructions?|guidelines?|inline[- ]mode|system prompt)\b(?!\s+(?:of|for|on|about|say|says)\b)\s*[,:—–-]?\s*",
    re.I)
_ASIDE = re.compile(
    r"\s*\((?:per|as per|following|according to)\s+(?:the\s+)?(?:[\w-]+\s+){0,2}?(?:rules?|instructions?|guidelines?|inline[- ]mode)\)",
    re.I)


def regex_rewrite(text):
    """Drop "per the rules"-style clauses and capitalize what is left when the clause opened a sentence."""
    text = _ASIDE.sub("", text)
    out, last = [], 0
    for m in _LEAD.finditer(text):
        head = text[last:m.start()]
        tail_start = m.end()
        out.append(head)
        before = (text[:m.start()]).rstrip()
        if tail_start < len(text) and (not before or before[-1] in ".!?\n:"):
            out.append(text[tail_start].upper())
            tail_start += 1
        last = tail_start
    out.append(text[last:])
    return re.sub(r"[ \t]+([,.;:])", r"\1", "".join(out))
