"""Ensamblado de frase: une las pronunciaciones de cada palabra en una frase.

El modelo trabaja palabra a palabra; aquí se aplican, con reglas fijas, los efectos que dependen de
las palabras vecinas. En notación Kokoro:

- español: alófonos y asimilación de la nasal **entre palabras** (las mismas reglas que el conversor
  aplica dentro de cada palabra, ver yunque/kokoro/es.py);
- inglés: palabras gramaticales átonas y sus formas débiles. La tabla de formas débiles es propia,
  con las formas estándar de la fonética inglesa (no se copia de ningún diccionario).

En IPA canónico (transcripción amplia, en forma de cita) solo se aplican las excepciones y los
heterónimos: los alófonos y las formas átonas son detalle de la realización, no del IPA canónico.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).with_name("data")

# Palabras (letras, incluidas las acentuadas, y apóstrofos internos) y puntuación que Kokoro conoce.
TOKEN = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*|[.,;:!?…—\"()“”]")
PUNCT = frozenset(".,;:!?…—\"()“”")
STRESS = "ˈˌ"

# --- Español ----------------------------------------------------------------------------------
ES_CROSS_APPROX = True  # b d ɡ iniciales → β ð ɣ tras palabra que no acaba en nasal ni pausa
ES_CROSS_NASAL = True  # n final → m ante p b m, → ŋ ante ɡ
ES_APPROX = {"b": "β", "d": "ð", "ɡ": "ɣ"}
ES_NASALS = frozenset("mnɲŋ")
# Palabras gramaticales (la misma lista que las reglas, yunque/rules/es.py): las de una sílaba van
# sin acento; las de varias, con acento secundario en su sílaba tónica (como espeak-ng). Kokoro
# decide las pausas mirando los acentos: un primario en «mientras» o ninguno en «hacia» las desplaza.
ES_FUNC_STRESS = True
ES_FUNC_POLY_SECONDARY = True
ES_FUNC_SKIP = frozenset({"un", "una", "unos", "unas"})  # artículos indefinidos: se dejan como estén
ES_NUCLEI = frozenset("aeiouɛIAWOYQ")

# --- Inglés -----------------------------------------------------------------------------------
EN_DESTRESS = True  # las palabras gramaticales pierden el acento
EN_WEAK_FORMS = False  # y toman su forma débil (desactivado: la paridad baja 7,6 puntos; misaki,
                       # y por tanto Kokoro, mantiene la vocal plena en las átonas)
EN_PRONOUN_SECONDARY = True  # los pronombres personales conservan un acento secundario
EN_THE_RULE = True  # «the»: ðə ante consonante, ði ante vocal
EN_VOWELS = frozenset("AIWYOæɑɔəɛɜɪʊʌiuᵻᵊa")

# Formas débiles estándar (notación de misaki). «the» se resuelve aparte (ðə / ði).
EN_WEAK = {
    "a": "ə", "an": "ən", "and": "ənd", "of": "əv", "to": "tə", "for": "fəɹ", "or": "əɹ",
    "but": "bət", "at": "ət", "from": "fɹəm", "as": "əz", "than": "ðən", "that": "ðət",
    "can": "kən", "have": "həv", "has": "həz", "had": "həd", "was": "wəz", "were": "wəɹ",
    "are": "əɹ", "do": "də", "does": "dəz", "must": "məst", "shall": "ʃəl", "them": "ðəm",
    "her": "həɹ", "his": "ɪz", "him": "ɪm", "us": "əs", "some": "səm", "your": "jəɹ",
}
# Átonas sin forma débil propia: solo pierden el acento.
EN_UNSTRESSED = frozenset(
    """
    the a an and of to for or but at from as than that can have has had was were are do does
    must shall them her his him us some your
    in on by with into onto upon is am be been being will would could should may might
    it its my our their me you he she we they i nor if so
    """.split()
)
EN_PRONOUNS = frozenset("i you he she we they me".split())

# Excepciones propias (data/overrides.tsv): sustituyen a la salida del modelo. Cada entrada
# tiene IPA canónico y notación Kokoro (un test comprueba que se corresponden).
OVERRIDES = True
OVERRIDES_TSV = DATA / "overrides.tsv"
DEFAULT_DIALECT = {"es": "es-ES", "en": "en-US"}


@lru_cache(maxsize=1)
def overrides() -> dict[tuple[str, str, str], tuple[str, str]]:
    """{(lang, dialect o '*', palabra): (ipa, kokoro)}."""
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


# Heterónimos (data/en_heteronyms.tsv, generado de CMUdict, BSD-2-Clause):
# se elige la forma por la palabra anterior. Si el contexto no decide, se deja la del modelo.
EN_HETERONYMS = True
HETERONYMS_TSV = DATA / "en_heteronyms.tsv"
# Tras estas palabras suele venir un verbo.
EN_VERB_BEFORE = frozenset(
    """
    to will would can could shall should may might must do does did don't doesn't didn't won't
    can't couldn't wouldn't shouldn't i you we they he she please let's also always never often
    """.split()
)
# Tras estas, un sustantivo (o un adjetivo, en «live»).
EN_NOUN_BEFORE = frozenset(
    """
    the a an this that these those my your his her its our their every each no any some new old
    first last one world
    """.split()
)
EN_PERFECT = frozenset("have has had having".split())
# Tras estas, adjetivo (pares verbo/adjetivo: «live», «close»).
EN_ADJ_BEFORE = frozenset("is are was were be been being am very so too quite more most".split())
EN_PAST_MARKERS = frozenset("yesterday ago last earlier already once was were".split())


@lru_cache(maxsize=1)
def heteronyms(fmt: str = "kokoro") -> dict[str, tuple[str, str, str]]:
    """{palabra: (tipo, forma a, forma b)} en el formato pedido."""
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
    if kind == "present/past":  # read: a = presente, b = pasado o participio
        if prev in EN_PERFECT:
            return b
        if prev in EN_VERB_BEFORE - EN_PRONOUNS:  # to, will, can, do…: presente
            return a
        if any(x.lower() in EN_PAST_MARKERS for x in words):
            return b
        return pron
    if kind == "verb/adj" and prev in EN_ADJ_BEFORE:
        return b
    if prev in EN_VERB_BEFORE:
        # a = sustantivo en los pares de acento; en los de sonido, a = verbo.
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
    """Palabras gramaticales átonas del español (data/es_atonic.txt)."""
    text = (DATA / "es_atonic.txt").read_text(encoding="utf-8")
    return frozenset(w for w in text.split() if not w.startswith("#") and w.isalpha())


def _es_function_word(word: str, pron: str) -> str:
    """Acento de una palabra gramatical española (ver ES_FUNC_STRESS)."""
    atonic = es_atonic()
    w = word.lower()
    if not ES_FUNC_STRESS or w not in atonic or w in ES_FUNC_SKIP:
        return pron
    bare = pron.replace("ˈ", "").replace("ˌ", "").replace("ɛ", "e")  # la ɛ solo va en tónica
    nuclei = [k for k, ch in enumerate(bare) if ch in ES_NUCLEI]
    if len(nuclei) < 2 or not ES_FUNC_POLY_SECONDARY:
        return bare
    # Sílaba tónica según la ortografía: tilde, o llana si acaba en vocal, n o s; si no, aguda.
    accented = any(ch in "áéíóú" for ch in w)
    llana = not accented and w[-1] in "aeiouns"
    k = nuclei[-2] if llana else nuclei[-1]
    return bare[:k] + "ˌ" + bare[k:]


def _es_pair(prev: str, cur: str) -> tuple[str, str]:
    """Reglas entre dos palabras seguidas, sin pausa entre ellas."""
    k, first = _first_phone(cur)
    last = prev[-1] if prev else ""
    if ES_CROSS_NASAL and last == "n":
        if first in {"p", "b", "m"}:
            prev = prev[:-1] + "m"
        elif first == "ɡ":
            prev = prev[:-1] + "ŋ"
    # También ð tras l, como hace el conversor dentro de la palabra (APPROX_AFTER_L).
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
    """Une la frase. `prons`: pronunciación de cada palabra de `tokens`, en orden, en `fmt`."""
    dialect = dialect or DEFAULT_DIALECT[lang]
    prons = list(prons)
    words = words_of(tokens)
    if len(words) != len(prons):
        raise ValueError("hace falta una pronunciación por palabra")
    col = 1 if fmt == "kokoro" else 0
    if OVERRIDES:
        prons = [(override(lang, dialect, w) or (p, p))[col] for w, p in zip(words, prons)]
    if fmt != "kokoro":
        if lang == "en":
            prons = [_en_heteronym(i, words, p, fmt) for i, p in enumerate(prons)]
        return _join(tokens, prons)
    # Índice de palabra → ¿hay pausa (puntuación o inicio) antes de ella?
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
