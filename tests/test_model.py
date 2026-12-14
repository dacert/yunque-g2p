# Copyright 2026 dacert
# SPDX-License-Identifier: Apache-2.0

"""ONNX inference with a tiny model with random weights (tests/fixtures/tiny).

`expected.json` holds the output of the reference implementation for those words: the package
must reproduce it exactly.
"""

import json
from pathlib import Path

import pytest

from yunque_g2p import G2P, Model

TINY = Path(__file__).parent / "fixtures" / "tiny"


@pytest.fixture(scope="module")
def model() -> Model:
    return Model.load(TINY)


def test_matches_reference_implementation(model):
    data = json.loads((TINY / "expected.json").read_text(encoding="utf-8"))
    for key, expected in data["expected"].items():
        dialect, fmt = key.split("|")
        assert model.words(data["words"][dialect], dialect, fmt) == expected, key


def test_batch_equals_one_by_one(model):
    words = ["casa", "ciudad", "pingüino", "a"]
    batch = model.words(words, "es-ES", "kokoro")
    assert batch == [model.words([w], "es-ES", "kokoro")[0] for w in words]


def test_output_uses_only_allowed_symbols(model):
    vocab = json.loads((TINY / "vocab.json").read_text(encoding="utf-8"))
    allowed = set("".join(vocab["allowed"]["en-US|kokoro"]))
    for out in model.words(["hello", "world", "zebra"], "en-US", "kokoro"):
        assert out
        assert set(out) <= allowed


def test_long_words_and_unknown_characters(model):
    out = model.words(["a" * 200, "日本"], "es-ES", "ipa")
    assert len(out) == 2


def test_rejects_unknown_dialect_and_format(model):
    with pytest.raises(ValueError):
        model.words(["casa"], "pt-BR")
    with pytest.raises(ValueError):
        model.words(["casa"], "es-ES", "arpabet")
    assert model.words([], "es-ES") == []


def test_phonemize_keeps_punctuation():
    g2p = G2P.load(TINY)
    out = g2p.phonemize("Hola, mundo.", dialect="es-ES")
    assert out.count(" ") == 1
    assert out.endswith(".")
    assert "," in out
