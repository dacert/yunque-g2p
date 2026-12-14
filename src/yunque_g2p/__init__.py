# Copyright 2026 dacert
# SPDX-License-Identifier: Apache-2.0

"""yunque-g2p: grapheme-to-phoneme for Spanish and English, with IPA or Kokoro notation output.

    from yunque_g2p import G2P

    g2p = G2P.from_pretrained("dacert/yunque-g2p")
    g2p.phonemize("¿Dónde está la estación?", dialect="es-ES")            # Kokoro notation
    g2p.phonemize("Where is the station?", dialect="en-US", fmt="ipa")    # canonical IPA
"""

from __future__ import annotations

from pathlib import Path

from yunque_g2p import sentence
from yunque_g2p.model import Model

__all__ = ["G2P", "Model", "sentence"]
__version__ = "0.1.0"


class G2P:
    """Model plus sentence assembly."""

    def __init__(self, model: Model) -> None:
        self.model = model

    @classmethod
    def load(cls, folder: str | Path, threads: int | None = None) -> G2P:
        return cls(Model.load(folder, threads))

    @classmethod
    def from_pretrained(
        cls, repo_id: str, revision: str | None = None, threads: int | None = None
    ) -> G2P:
        return cls(Model.from_pretrained(repo_id, revision, threads))

    def words(self, words: list[str], dialect: str, fmt: str = "kokoro") -> list[str]:
        """Pronunciation of isolated words, without sentence assembly."""
        return self.model.words(words, dialect, fmt)

    def phonemize(self, text: str, dialect: str, fmt: str = "kokoro") -> str:
        """Pronunciation of a sentence: words separated by spaces, with their punctuation.

        `dialect`: es-ES, es-419 or en-US. `fmt`: "kokoro" (ready for Kokoro-82M) or "ipa".
        The text must be normalised: numbers, abbreviations and symbols written out in words.
        """
        lang = dialect.split("-")[0]
        tokens = sentence.tokenize(text)
        prons = self.model.words(sentence.words_of(tokens), dialect, fmt)
        return sentence.assemble(tokens, prons, lang, dialect, fmt)
