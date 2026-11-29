"""Deterministic text checks. These are the factory's lie detectors: they never call an LLM."""
from __future__ import annotations

import re

from .index import STOPWORDS, WORD, stem

_NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
}
_NUM_RE = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")  # no sign: '10-14' and '2026-11-25' are ranges/dates


def normalize(text: str) -> str:
    # keep letters of every script, including Indic vowel signs, so Hindi/Tamil quotes survive normalisation
    return re.sub(rf"(?:(?!{WORD})[^.%])+", " ", (text or "").lower()).replace("_", " ").strip()


def numbers(text: str) -> set[str]:
    """All numbers in text, canonicalised ('1,500.00' -> '1500', 'fourteen' -> '14')."""
    out: set[str] = set()
    for m in _NUM_RE.findall(text or ""):
        s = m.replace(",", "")
        try:
            f = float(s)
            out.add(str(int(f)) if f.is_integer() else str(round(f, 4)))
        except ValueError:
            continue
    for w in re.findall(r"[a-z]+", (text or "").lower()):
        if w in _NUM_WORDS:
            out.add(str(_NUM_WORDS[w]))
    return out


def content_tokens(text: str) -> list[str]:
    toks = re.findall(rf"{WORD}+", (text or "").lower())
    return [stem(t) for t in toks if t not in STOPWORDS and not t.isdigit() and len(t) > 1]


def token_recall(needle: str, haystack: str) -> float:
    n = set(content_tokens(needle))
    if not n:
        return 1.0
    h = set(content_tokens(haystack))
    return len(n & h) / len(n)


def quote_in_text(quote: str, text: str, threshold: float = 0.85) -> bool:
    """Is `quote` (approximately) a verbatim span of `text`? Used to verify LLM-claimed evidence."""
    q, t = normalize(quote), normalize(text)
    if not q:
        return False
    if q in t:
        return True
    q_toks = q.split()
    t_toks = t.split()
    if len(q_toks) < 3:
        return False
    w = len(q_toks)
    q_set = set(q_toks)
    best = 0.0
    for i in range(0, max(1, len(t_toks) - w + 1)):
        window = set(t_toks[i : i + w + 2])
        best = max(best, len(q_set & window) / len(q_set))
        if best >= threshold:
            return True
    return False


def fact_supported(fact: str, source: str, min_recall: float = 0.7) -> bool:
    """A generated key fact is valid only if its numbers and most content words occur in the source chunk."""
    fn = numbers(fact)
    if fn and not fn <= numbers(source):
        return False
    return token_recall(fact, source) >= min_recall


def fact_in_answer(fact: str, answer: str, min_recall: float = 0.6) -> bool:
    """Deterministic check that the answer states a key fact (numbers must match exactly)."""
    fn = numbers(fact)
    if fn and not fn <= numbers(answer):
        return False
    if fn and token_recall(fact, answer) >= 0.34:  # numbers match + some lexical anchor
        return True
    return token_recall(fact, answer) >= min_recall


def unsupported_numbers(answer: str, *sources: str) -> set[str]:
    """Numbers stated in the answer that appear in none of the sources (a cheap hallucination signal).
    Small integers (<= 10) and years are ignored because they occur naturally in prose ('2 options')."""
    src = set()
    for s in sources:
        src |= numbers(s)
    bad = set()
    for n in numbers(answer) - src:
        try:
            v = float(n)
        except ValueError:
            continue
        if abs(v) <= 10 or (1900 <= v <= 2100 and v.is_integer()):
            continue
        bad.add(n)
    return bad


def similar_questions(a: str, b: str) -> float:
    sa, sb = set(content_tokens(a)), set(content_tokens(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
