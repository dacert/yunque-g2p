"""yunque-g2p: grafema a fonema para español e inglés, con salida en IPA o en notación Kokoro.

    from yunque_g2p import G2P

    g2p = G2P.from_pretrained("<repo de Hugging Face>")
    g2p.phonemize("¿Dónde está la estación?", dialect="es-ES")            # notación Kokoro
    g2p.phonemize("Where is the station?", dialect="en-US", fmt="ipa")    # IPA canónico
"""

from __future__ import annotations

from pathlib import Path

from yunque_g2p import sentence
from yunque_g2p.model import Model

__all__ = ["G2P", "Model", "sentence"]
__version__ = "0.1.0"


class G2P:
    """Modelo más ensamblado de frase."""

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
        """Pronunciación de palabras sueltas, sin ensamblado de frase."""
        return self.model.words(words, dialect, fmt)

    def phonemize(self, text: str, dialect: str, fmt: str = "kokoro") -> str:
        """Pronunciación de una frase: palabras separadas por espacios, con su puntuación.

        `dialect`: es-ES, es-419 o en-US. `fmt`: "kokoro" (lista para Kokoro-82M) o "ipa".
        El texto debe venir normalizado: números, abreviaturas y símbolos escritos con letras.
        """
        lang = dialect.split("-")[0]
        tokens = sentence.tokenize(text)
        prons = self.model.words(sentence.words_of(tokens), dialect, fmt)
        return sentence.assemble(tokens, prons, lang, dialect, fmt)
