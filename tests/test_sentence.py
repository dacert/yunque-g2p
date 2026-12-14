from yunque_g2p.sentence import assemble, tokenize


def test_tokenize_keeps_punctuation_and_drops_spanish_openers():
    assert tokenize("¿Dónde está?") == ["Dónde", "está", "?"]
    assert tokenize("I don't know, sir.") == ["I", "don't", "know", ",", "sir", "."]


def test_spanish_cross_word_approximants():
    toks = tokenize("de la baja")
    # Inicio de frase: oclusiva. Tras vocal: aproximante.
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
    # Átonas sin acento (vocal plena), pronombre con secundario y «the» según la palabra siguiente.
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
    # Dos sílabas: secundario en la tónica; una sílaba: sin acento; la ɛ de tónica pasa a e.
    toks = tokenize("tranquilo hacia el mar mientras que")
    out = assemble(toks, ["tɾankˈilo", "aθja", "el", "mˈaɾ", "mjˈɛntɾas", "kˈe"], "es")
    assert out == "tɾankˈilo ˌaθja el mˈaɾ mjˌentɾas ke"
    # Aguda con tilde («según») y diptongo decreciente («aunque»).
    assert assemble(tokenize("según"), ["seɣˈun"], "es") == "seɣˌun"
    assert assemble(tokenize("aunque"), ["Wnke"], "es") == "ˌWnke"


def test_english_heteronyms_by_context():
    def run(text, prons):
        return assemble(tokenize(text), prons, "en")

    # «They record … the record»: verbo tras pronombre, sustantivo tras «the».
    out = run("They record the record", ["ðˈA", "ɹəkˈɔɹd", "ðə", "ɹəkˈɔɹd"])
    assert out.split()[1] == "ɹəkˈɔɹd" and out.split()[3] == "ɹˈɛkəɹd"
    # «read»: pasado con «yesterday», presente tras «will».
    out = run("Yesterday I read what you will read", ["jˈɛstəɹdˌA", "ˈI", "ɹˈid", "wˈʌt", "jˈu", "wˈɪl", "ɹˈid"])
    assert out.split()[2] == "ɹˈɛd" and out.split()[-1] == "ɹˈid"
    # «lead»: metal tras «of», verbo tras «will».
    out = run("made of lead she will lead", ["mˈAd", "ˈʌv", "lˈid", "ʃˈi", "wˈɪl", "lˈid"])
    assert out.split()[2] == "lˈɛd" and out.split()[-1] == "lˈid"
    # «close»: verbo tras «please»… no está en la lista; adjetivo tras «is».
    out = run("the store is close", ["ðə", "stˈɔɹ", "ˈɪz", "klˈOz"])
    assert out.split()[-1] == "klˈOs"
    # Sin contexto que decida: se deja la del modelo.
    assert run("Record", ["ɹəkˈɔɹd"]) == "ɹəkˈɔɹd"


def test_ipa_sentence_uses_overrides_and_heteronyms_only():
    # En IPA no hay alófonos entre palabras ni palabras átonas: solo excepciones y heterónimos.
    out = assemble(tokenize("de la baja"), ["ˈde", "ˈla", "ˈba.xa"], "es", fmt="ipa")
    assert out == "ˈde ˈla ˈba.xa"
    assert assemble(tokenize("el jazz"), ["ˈel", "ˈxaθ"], "es", fmt="ipa") == "ˈel ˈʝas"
    out = assemble(tokenize("I have read it."), ["ˈaɪ", "ˈhæv", "ˈɹid", "ˈɪt"], "en", fmt="ipa")
    assert out.split()[2] == "ˈɹɛd"
