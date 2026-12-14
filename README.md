# yunque-g2p

Grafema a fonema (G2P) para **español** (`es-ES`, `es-419`) e **inglés** (`en-US`), con licencia
Apache-2.0 y dos salidas producidas por el mismo modelo:

- **`ipa`**: IPA canónico, silabeado y con acentos (`ˈ` primario, `ˌ` secundario), útil para
  cualquier sistema de voz o herramienta lingüística;
- **`kokoro`**: la notación de fonemas de [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M),
  lista para pasarla al sintetizador.

El modelo (unos 17 M de parámetros) se ejecuta en CPU con ONNX Runtime; no hace falta PyTorch ni
espeak-ng.

## Instalación

```bash
pip install git+https://github.com/dacert/yunque-g2p
```

## Uso

```python
from yunque_g2p import G2P

g2p = G2P.from_pretrained("dacert/yunque-g2p")   # o G2P.load("carpeta/del/modelo")

g2p.phonemize("¿Dónde está la estación?", dialect="es-ES")
g2p.phonemize("I read the book yesterday.", dialect="en-US", fmt="ipa")

# Palabras sueltas, sin ensamblado de frase:
g2p.words(["casa", "carro"], dialect="es-419", fmt="ipa")
```

`phonemize` pasa cada palabra por el modelo (todas las de la frase en un solo lote) y después
aplica el **ensamblado de frase**, unas reglas fijas para lo que depende de las palabras vecinas:

- en español, los sonidos que cambian entre palabras (*de la baja* → `ðe la βˈaxa`, *con
  bastante* → `kom …`) y el acento de las palabras gramaticales;
- en inglés, las palabras gramaticales átonas, *the* ante vocal o consonante y algunos
  heterónimos según el contexto (*to read* / *have read*, *a record* / *to record*);
- en los dos idiomas, una pequeña lista de excepciones.

En la salida `ipa` solo se aplican las excepciones y los heterónimos: el IPA canónico es la forma
de cita de cada palabra, sin los alófonos ni las formas átonas de la frase.

**El texto tiene que venir normalizado**: números, fechas, abreviaturas y símbolos escritos con
letras (*veintiuno*, *doctor*, *por ciento*). El paquete no lo hace.

## Ejemplo con Kokoro

[Kokoro](https://github.com/hexgrad/kokoro) acepta fonemas directamente, sin pasar por su G2P:

```python
import soundfile as sf
from kokoro import KPipeline
from yunque_g2p import G2P

g2p = G2P.from_pretrained("dacert/yunque-g2p")
pipeline = KPipeline(lang_code="e")   # "e" español, "a" inglés americano

phonemes = g2p.phonemize("Hoy hace un día estupendo para pasear.", dialect="es-ES")
for result in pipeline.generate_from_tokens(phonemes, voice="ef_dora"):
    sf.write("salida.wav", result.audio.numpy(), 24000)
```

El paquete `kokoro` no forma parte de las dependencias de yunque-g2p y se instala aparte
(`pip install kokoro soundfile`). Ten en cuenta que `kokoro` depende de `misaki`, que a su vez
instala herramientas con licencia GPL (phonemizer, espeak-ng) aunque aquí no se usen para
fonemizar. yunque-g2p no depende de nada GPL.

## Calidad

Medido en particiones de prueba con palabras que el modelo no vio al entrenar:

| | Español (es-ES, es-419) | Inglés (en-US) |
| --- | --- | --- |
| Palabras con error (WER), notación Kokoro | 0,1 % | 25,4 % |
| WER mirando solo los sonidos y el acento primario | 0,1 % | 23,1 % |
| Fonemas con error, sin contar el acento | < 0,1 % | 5,0 % |

En una escucha a ciegas de 52 frases con Kokoro, comparadas con el G2P que usa Kokoro por
defecto, ninguna sonó peor con yunque-g2p.

**Limitaciones**: los nombres propios y las palabras extranjeras en inglés son la principal fuente
de error; los heterónimos solo se resuelven en contextos sencillos; el modelo trabaja palabra a
palabra.

## Licencia

Apache-2.0 (código y modelo). El modelo se entrenó con datos derivados del CMU Pronouncing
Dictionary (BSD-2-Clause), entre otros: consulta [NOTICE](NOTICE) y `licenses/`.
