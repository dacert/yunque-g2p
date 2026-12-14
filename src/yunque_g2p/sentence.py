# Copyright 2026 dacert
# SPDX-License-Identifier: Apache-2.0

"""Sentence assembly: joins the pronunciation of each word into a sentence.

The model works word by word; this module applies, with fixed rules, the effects that depend on
the neighbouring words. In Kokoro notation:

- Spanish: allophones and nasal assimilation **across word boundaries** (the same rules the
  training data applies inside each word);
- English: unstressed function words, the two forms of "the", and heteronyms chosen by context.
  The weak-form table is our own, with the standard forms of English phonetics.

In canonical IPA (broad transcription, citation form) only the exceptions and the heteronyms are
applied: allophones and unstressed forms belong to the realisation, not to canonical IPA.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).with_name("data")

# Words (letters, accented ones included, and inner apostrophes) and the punctuation Kokoro knows.
TOKEN = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*|[.,;:!?…—\"()“”]")
PUNCT = frozenset(".,;:!?…—\"()“”")
STRESS = "ˈˌ"

# --- Spanish ----------------------------------------------------------------------------------
ES_CROSS_APPROX = True  # initial b d ɡ → β ð ɣ after a word not ending in a nasal or pause
ES_CROSS_NASAL = True  # final n → m before p b m, → ŋ before ɡ
ES_APPROX = {"b": "β", "d": "ð", "ɡ": "ɣ"}
ES_NASALS = frozenset("mnɲŋ")
# Function words (data/es_atonic.txt): one-syllable ones are unstressed; longer ones get a
# secondary stress on their stressed syllable. Kokoro places pauses by looking at stress marks: a
# primary stress on "mientras", or none on "hacia", moves them.
ES_FUNC_STRESS = True
ES_FUNC_POLY_SECONDARY = True
ES_FUNC_SKIP = frozenset({"un", "una", "unos", "unas"})  # indefinite articles: left as they are
ES_NUCLEI = frozenset("aeiouɛIAWOYQ")

# --- English -----------------------------------------------------------------------------------
EN_DESTRESS = True  # function words lose their stress
EN_WEAK_FORMS = False  # and take their weak form (off: Kokoro was trained with full vowels in
                       # unstressed function words, so weak forms sound worse)
EN_PRONOUN_SECONDARY = True  # personal pronouns keep a secondary stress
EN_THE_RULE = True  # "the": ðə before a consonant, ði before a vowel
EN_VOWELS = frozenset("AIWYOæɑɔəɛɜɪʊʌiuᵻᵊa")

# Standard weak forms (Kokoro notation). "the" is handled separately (ðə / ði).
EN_WEAK = {
    "a": "ə", "an": "ən", "and": "ənd", "of": "əv", "to": "tə", "for": "fəɹ", "or": "əɹ",
    "but": "bət", "at": "ət", "from": "fɹəm", "as": "əz", "than": "ðən", "that": "ðət",
    "can": "kən", "have": "həv", "has": "həz", "had": "həd", "was": "wəz", "were": "wəɹ",
    "are": "əɹ", "do": "də", "does": "dəz", "must": "məst", "shall": "ʃəl", "them": "ðəm",
    "her": "həɹ", "his": "ɪz", "him": "ɪm", "us": "əs", "some": "səm", "your": "jəɹ",
}
# Unstressed words without a weak form of their own: they only lose their stress.
EN_UNSTRESSED = frozenset(
    """
    the a an and of to for or but at from as than that can have has had was were are do does
    must shall them her his him us some your
    in on by with into onto upon is am be been being will would could should may might
    it its my our their me you he she we they i nor if so
    """.split()
)
EN_PRONOUNS = frozenset("i you he she we they me".split())

# Our own exceptions (data/overrides.tsv): they replace the model output. Each entry has both
# canonical IPA and Kokoro notation.
OVERRIDES = True
OVERRIDES_TSV = DATA / "overrides.tsv"
DEFAULT_DIALECT = {"es": "es-ES", "en": "en-US"}


@lru_cache(maxsize=1)
def overrides() -> dict[tuple[str, str, str], tuple[str, str]]:
    """{(lang, dialect or '*', word): (ipa, kokoro)}."""
    out = {}
    for line in OVERRIDES_TSV.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(("#", "lang\t")):
            continue
        lang, dialect, word, ipa, kok = line.split("\t")[:5]
        out[(lang, dialect, word)] = (ipa, kok)
    return out


def override(lang: str, dialect: str, word: str) -> tuple[str, str] | None:
    table = overrides()
    w = word.lower()
    return table.get((lang, dialect, w)) or table.get((lang, "*", w))


# Heteronyms (data/en_heteronyms.tsv, derived from CMUdict, BSD-2-Clause): the form is chosen
# from the previous word. When the context does not decide, the model output is kept.
EN_HETERONYMS = True
HETERONYMS_TSV = DATA / "en_heteronyms.tsv"
# These words are usually followed by a verb.
EN_VERB_BEFORE = frozenset(
    """
    to will would can could shall should may might must do does did don't doesn't didn't won't
    can't couldn't wouldn't shouldn't i you we they he she please let's also always never often
    """.split()
)
# These, by a noun (or an adjective, for "live").
EN_NOUN_BEFORE = frozenset(
    """
    the a an this that these those my your his her its our their every each no any some new old
    first last one world
    """.split()
)
EN_PERFECT = frozenset("have has had having".split())
# These, by an adjective (verb/adjective pairs: "live", "close").
EN_ADJ_BEFORE = frozenset("is are was were be been being am very so too quite more most".split())
EN_PAST_MARKERS = frozenset("yesterday ago last earlier already once was were".split())


@lru_cache(maxsize=1)
def heteronyms(fmt: str = "kokoro") -> dict[str, tuple[str, str, str]]:
    """{word: (kind, form a, form b)} in the requested format."""
    out = {}
    for line in HETERONYMS_TSV.read_text(encoding="utf-8").splitlines()[1:]:
        if not line:
            continue
        word, kind, a, b, ia, ib = line.split("\t")
        out[word] = (kind, a, b) if fmt == "kokoro" else (kind, ia, ib)
    return out


_HETERONYMS: dict[str, dict[str, tuple[str, str, str]]] = {}


def _en_heteronym(i: int, words: list[str], pron: str, fmt: str = "kokoro") -> str:
    w = words[i].lower()
    if fmt not in _HETERONYMS:
        _HETERONYMS[fmt] = heteronyms(fmt)
    entry = _HETERONYMS[fmt].get(w)
    if not EN_HETERONYMS or entry is None:
        return pron
    kind, a, b = entry
    prev = words[i - 1].lower() if i else ""
    if kind == "present/past":  # read: a = present, b = past or participle
        if prev in EN_PERFECT:
            return b
        if prev in EN_VERB_BEFORE - EN_PRONOUNS:  # to, will, can, do…: present
            return a
        if any(x.lower() in EN_PAST_MARKERS for x in words):
            return b
        return pron
    if kind == "verb/adj" and prev in EN_ADJ_BEFORE:
        return b
    if prev in EN_VERB_BEFORE:
        # a = noun in stress pairs; in sound pairs, a = verb.
        return b if kind == "noun/verb" else a
    if prev in EN_NOUN_BEFORE or (kind == "verb/metal" and prev == "of"):
        return a if kind == "noun/verb" else b
    return pron


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text)


def words_of(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in PUNCT]


def _first_phone(p: str) -> tuple[int, str]:
    for k, ch in enumerate(p):
        if ch not in STRESS:
            return k, ch
    return -1, ""


@lru_cache(maxsize=1)
def es_atonic() -> frozenset[str]:
    """Unstressed Spanish function words (data/es_atonic.txt)."""
    lines = (DATA / "es_atonic.txt").read_text(encoding="utf-8").splitlines()
    return frozenset(w.strip() for w in lines if w.strip() and not w.lstrip().startswith("#"))


def _es_function_word(word: str, pron: str) -> str:
    """Stress of a Spanish function word (see ES_FUNC_STRESS)."""
    atonic = es_atonic()
    w = word.lower()
    if not ES_FUNC_STRESS or w not in atonic or w in ES_FUNC_SKIP:
        return pron
    bare = pron.replace("ˈ", "").replace("ˌ", "").replace("ɛ", "e")  # ɛ only appears in stressed syllables
    nuclei = [k for k, ch in enumerate(bare) if ch in ES_NUCLEI]
    if len(nuclei) < 2 or not ES_FUNC_POLY_SECONDARY:
        return bare
    # Stressed syllable from the spelling: written accent; else penultimate if the word ends in a
    # vowel, n or s; else last.
    accented = any(ch in "áéíóú" for ch in w)
    llana = not accented and w[-1] in "aeiouns"
    k = nuclei[-2] if llana else nuclei[-1]
    return bare[:k] + "ˌ" + bare[k:]


def _es_pair(prev: str, cur: str) -> tuple[str, str]:
    """Rules between two consecutive words with no pause between them."""
    k, first = _first_phone(cur)
    last = prev[-1] if prev else ""
    if ES_CROSS_NASAL and last == "n":
        if first in {"p", "b", "m"}:
            prev = prev[:-1] + "m"
        elif first == "ɡ":
            prev = prev[:-1] + "ŋ"
    # Also ð after l, as inside words.
    if ES_CROSS_APPROX and first in ES_APPROX and last and last not in ES_NASALS:
        cur = cur[:k] + ES_APPROX[first] + cur[k + 1:]
    return prev, cur


def _en_word(word: str, pron: str, next_pron: str | None) -> str:
    w = word.lower()
    if w == "the" and EN_THE_RULE:
        _, nxt = _first_phone(next_pron or "")
        return "ði" if nxt in EN_VOWELS else "ðə"
    if EN_WEAK_FORMS and w in EN_WEAK:
        return EN_WEAK[w]
    if EN_DESTRESS and w in EN_UNSTRESSED:
        bare = pron.replace("ˈ", "").replace("ˌ", "")
        if EN_PRONOUN_SECONDARY and w in EN_PRONOUNS:
            k, _ = _first_vowel(bare)
            return bare[:k] + "ˌ" + bare[k:] if k >= 0 else bare
        return bare
    return pron


def _first_vowel(p: str) -> tuple[int, str]:
    for k, ch in enumerate(p):
        if ch in EN_VOWELS:
            return k, ch
    return -1, ""


def assemble(
    tokens: list[str],
    prons: list[str],
    lang: str,
    dialect: str | None = None,
    fmt: str = "kokoro",
) -> str:
    """Joins the sentence. `prons`: pronunciation of each word in `tokens`, in order, in `fmt`."""
    dialect = dialect or DEFAULT_DIALECT[lang]
    prons = list(prons)
    words = words_of(tokens)
    if len(words) != len(prons):
        raise ValueError("one pronunciation per word is required")
    col = 1 if fmt == "kokoro" else 0
    if OVERRIDES:
        prons = [(override(lang, dialect, w) or (p, p))[col] for w, p in zip(words, prons)]
    if fmt != "kokoro":
        if lang == "en":
            prons = [_en_heteronym(i, words, p, fmt) for i, p in enumerate(prons)]
        return _join(tokens, prons)
    # Word index → is there a pause (punctuation or start) before it?
    pause_before = []
    seen_punct = True
    for t in tokens:
        if t in PUNCT:
            seen_punct = True
        else:
            pause_before.append(seen_punct)
            seen_punct = False
    if lang == "es":
        prons = [_es_function_word(w, p) for w, p in zip(words, prons)]
        for i in range(1, len(prons)):
            if not pause_before[i]:
                prons[i - 1], prons[i] = _es_pair(prons[i - 1], prons[i])
    elif lang == "en":
        prons = [_en_heteronym(i, words, p) for i, p in enumerate(prons)]
        prons = [_en_word(w, p, prons[i + 1] if i + 1 < len(prons) else None)
                 for i, (w, p) in enumerate(zip(words, prons))]
    return _join(tokens, prons)


def _join(tokens: list[str], prons: list[str]) -> str:
    out: list[str] = []
    it = iter(prons)
    for t in tokens:
        if t in PUNCT:
            if out:
                out[-1] += t
            else:
                out.append(t)
        else:
            out.append(next(it))
    return " ".join(out)
