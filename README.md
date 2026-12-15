# yunque-g2p

Grapheme-to-phoneme (G2P) conversion for **Spanish** (`es-ES`, `es-419`) and **English**
(`en-US`), under the Apache-2.0 license, with two outputs produced by the same model:

- **`ipa`**: canonical IPA, syllabified and with stress marks (`ˈ` primary, `ˌ` secondary), for
  any speech system or linguistic tool;
- **`kokoro`**: the phoneme notation of [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M),
  ready to feed to the synthesiser.

The model (about 17 M parameters) runs on CPU with ONNX Runtime; neither PyTorch nor espeak-ng is
needed. The weights are on Hugging Face:
[dacert/yunque-g2p](https://huggingface.co/dacert/yunque-g2p).

**Try it in your browser:** [yunque G2P demo](https://huggingface.co/spaces/dacert/yunque-g2p-demo)
(the model runs locally in the page, nothing to install).

## Installation

```bash
pip install git+https://github.com/dacert/yunque-g2p
```

That installs the latest code on `main`. To pin release v0.1 instead:

```bash
pip install git+https://github.com/dacert/yunque-g2p@v0.1
```

The model on Hugging Face carries the same tag, so a pinned setup also loads that version of the
weights:

```python
from yunque_g2p import G2P

g2p = G2P.from_pretrained("dacert/yunque-g2p", revision="v0.1")
```

## Usage

```python
from yunque_g2p import G2P

g2p = G2P.from_pretrained("dacert/yunque-g2p")   # or G2P.load("path/to/model")

g2p.phonemize("¿Dónde está la estación?", dialect="es-ES")
g2p.phonemize("I read the book yesterday.", dialect="en-US", fmt="ipa")

# Isolated words, without sentence assembly:
g2p.words(["casa", "carro"], dialect="es-419", fmt="ipa")
```

`phonemize` runs every word through the model (all the words of the sentence in one batch) and
then applies **sentence assembly**, a set of fixed rules for what depends on neighbouring words:

- in Spanish, sounds that change across word boundaries (*de la baja* → `ðe la βˈaxa`, *con
  bastante* → `kom …`) and the stress of function words;
- in English, unstressed function words, *the* before a vowel or a consonant, and some
  heteronyms resolved from context (*to read* / *have read*, *a record* / *to record*);
- in both languages, a short list of exceptions.

For the `ipa` output only the exceptions and the heteronyms are applied: canonical IPA is the
citation form of each word, without the allophones or the unstressed forms of connected speech.

**The text must be normalised**: numbers, dates, abbreviations and symbols written out in words
(*veintiuno*, *doctor*, *per cent*). The package does not do it.

## Example with Kokoro

[Kokoro](https://github.com/hexgrad/kokoro) accepts phonemes directly, bypassing its own G2P:

```python
import soundfile as sf
from kokoro import KPipeline
from yunque_g2p import G2P

g2p = G2P.from_pretrained("dacert/yunque-g2p")
pipeline = KPipeline(lang_code="e")   # "e" Spanish, "a" American English

phonemes = g2p.phonemize("Hoy hace un día estupendo para pasear.", dialect="es-ES")
for result in pipeline.generate_from_tokens(phonemes, voice="ef_dora"):
    sf.write("output.wav", result.audio.numpy(), 24000)
```

The `kokoro` package is not a dependency of yunque-g2p and must be installed separately
(`pip install kokoro soundfile`). Note that `kokoro` depends on `misaki`, which in turn installs
GPL-licensed tools (phonemizer, espeak-ng) even though they are not used for phonemisation here.
yunque-g2p itself does not depend on anything GPL.

## Quality

Measured on test splits with words the model did not see during training:

| | Spanish (es-ES, es-419) | English (en-US) |
| --- | --- | --- |
| Word error rate (WER), Kokoro notation | 0.1 % | 25.4 % |
| WER on sounds and primary stress only | 0.1 % | 23.1 % |
| Phoneme error rate, ignoring stress | < 0.1 % | 5.0 % |

In a blind listening test of 52 sentences synthesised with Kokoro, compared with Kokoro's default
G2P, none sounded worse with yunque-g2p.

**Limitations**: proper nouns and foreign words are the main source of errors in English;
heteronyms are only resolved in simple contexts; the model works word by word.

## License

Apache-2.0 (code and model). The model was trained on data derived from, among others, the CMU
Pronouncing Dictionary (BSD-2-Clause): see [NOTICE](NOTICE) and `licenses/`.
