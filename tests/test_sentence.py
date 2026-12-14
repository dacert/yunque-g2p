# Copyright 2026 dacert
# SPDX-License-Identifier: Apache-2.0

from yunque_g2p.sentence import assemble, tokenize


def test_tokenize_keeps_punctuation_and_drops_spanish_openers():
    assert tokenize("¿Dónde está?") == ["Dónde", "está", "?"]
    assert tokenize("I don't know, sir.") == ["I", "don't", "know", ",", "sir", "."]


def test_spanish_cross_word_approximants():
    toks = tokenize("de la baja")
    # Sentence start: stop. After a vowel: approximant.
    assert assemble(toks, ["de", "la", "bˈaxa"], "es") == "de la βˈaxa"
    toks = tokenize("el río de la ciudad")
    out = assemble(toks, ["el", "rˈio", "de", "la", "θjuðˈad"], "es")
    assert out == "el rˈio ðe la θjuðˈad"


def test_spanish_no_change_after_pause_or_nasal():
    toks = tokenize("Sí, de acuerdo")
    assert assemble(toks, ["sˈi", "de", "akwˈeɾðo"], "es") == "sˈi, de akwˈeɾðo"
    toks = tokenize("con bastante")
    assert assemble(toks, ["kon", "bastˈante"], "es") == "kom bastˈante"
    toks = tokenize("un gato")
    assert assemble(toks, ["un", "ɡˈato"], "es") == "uŋ ɡˈato"


def test_english_function_words():
    toks = tokenize("I want to buy the apple and the book.")
    prons = ["ˈI", "wˈɑnt", "tˈu", "bˈI", "ði", "ˈæpᵊl", "ˈænd", "ði", "bˈʊk"]
    out = assemble(toks, prons, "en")
    # Function words unstressed (full vowel), pronoun with secondary stress, "the" by next word.
    assert out == "ˌI wˈɑnt tu bˈI ði ˈæpᵊl ænd ðə bˈʊk."


def test_english_weak_forms_option():
    import yunque_g2p.sentence as s

    saved = s.EN_WEAK_FORMS
    s.EN_WEAK_FORMS = True
    try:
        out = assemble(tokenize("bread and butter"), ["bɹˈɛd", "ˈænd", "bˈʌɾəɹ"], "en")
        assert out == "bɹˈɛd ənd bˈʌɾəɹ"
    finally:
        s.EN_WEAK_FORMS = saved


def test_spanish_function_word_stress():
    # Two syllables: secondary on the stressed one; one syllable: unstressed; stressed ɛ becomes e.
    toks = tokenize("tranquilo hacia el mar mientras que")
    out = assemble(toks, ["tɾankˈilo", "aθja", "el", "mˈaɾ", "mjˈɛntɾas", "kˈe"], "es")
    assert out == "tɾankˈilo ˌaθja el mˈaɾ mjˌentɾas ke"
    # Final stress with written accent ("según") and falling diphthong ("aunque").
    assert assemble(tokenize("según"), ["seɣˈun"], "es") == "seɣˌun"
    assert assemble(tokenize("aunque"), ["Wnke"], "es") == "ˌWnke"


def test_english_heteronyms_by_context():
    def run(text, prons):
        return assemble(tokenize(text), prons, "en")

    # "They record … the record": verb after a pronoun, noun after "the".
    out = run("They record the record", ["ðˈA", "ɹəkˈɔɹd", "ðə", "ɹəkˈɔɹd"])
    assert out.split()[1] == "ɹəkˈɔɹd" and out.split()[3] == "ɹˈɛkəɹd"
    # "read": past with "yesterday", present after "will".
    out = run("Yesterday I read what you will read", ["jˈɛstəɹdˌA", "ˈI", "ɹˈid", "wˈʌt", "jˈu", "wˈɪl", "ɹˈid"])
    assert out.split()[2] == "ɹˈɛd" and out.split()[-1] == "ɹˈid"
    # "lead": metal after "of", verb after "will".
    out = run("made of lead she will lead", ["mˈAd", "ˈʌv", "lˈid", "ʃˈi", "wˈɪl", "lˈid"])
    assert out.split()[2] == "lˈɛd" and out.split()[-1] == "lˈid"
    # "close": "please" is not in the verb list; adjective after "is".
    out = run("the store is close", ["ðə", "stˈɔɹ", "ˈɪz", "klˈOz"])
    assert out.split()[-1] == "klˈOs"
    # No deciding context: the model output is kept.
    assert run("Record", ["ɹəkˈɔɹd"]) == "ɹəkˈɔɹd"


def test_ipa_sentence_uses_overrides_and_heteronyms_only():
    # In IPA there are no cross-word allophones or unstressed words: only exceptions and heteronyms.
    out = assemble(tokenize("de la baja"), ["ˈde", "ˈla", "ˈba.xa"], "es", fmt="ipa")
    assert out == "ˈde ˈla ˈba.xa"
    assert assemble(tokenize("el jazz"), ["ˈel", "ˈxaθ"], "es", fmt="ipa") == "ˈel ˈʝas"
    out = assemble(tokenize("I have read it."), ["ˈaɪ", "ˈhæv", "ˈɹid", "ˈɪt"], "en", fmt="ipa")
    assert out.split()[2] == "ˈɹɛd"


def test_atonic_list_ignores_comment_lines():
    from yunque_g2p.sentence import es_atonic

    words = es_atonic()
    assert {"el", "de", "que", "mientras"} <= words
    assert not {"unstressed", "spanish", "words", "function"} & {w.lower() for w in words}
    assert len(words) == 58
