# Copyright 2026 dacert
# SPDX-License-Identifier: Apache-2.0

"""yunque model inference with ONNX Runtime: word → canonical IPA or Kokoro notation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

FILES = ("encoder.onnx", "decoder.onnx", "vocab.json", "config.json")
SPECIAL = ("<pad>", "<bos>", "<eos>", "<unk>")


class Model:
    """Word-level model. Load it with `Model.load(folder)` or `Model.from_pretrained(repo)`."""

    def __init__(self, folder: str | Path, threads: int | None = None) -> None:
        folder = Path(folder)
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
        self.dialects: list[str] = cfg["dialects"]
        self.formats: list[str] = cfg["formats"]
        self.max_src: int = cfg["max_src"]
        self.max_tgt: int = cfg["max_tgt"]
        cache = cfg["cache"]
        self._cache_shape = (cache["layers"], cache["heads"], cache["head_dim"])

        self._input = vocab["input"]
        self._output = vocab["output"]
        self._in_index = {t: i for i, t in enumerate(self._input)}
        out_index = {t: i for i, t in enumerate(self._output)}
        self._bos = out_index["<bos>"]
        self._eos = out_index["<eos>"]
        self._special = {out_index[t] for t in SPECIAL}
        self._allowed: dict[str, np.ndarray] = {}
        for key, tokens in vocab["allowed"].items():
            mask = np.zeros(len(self._output), dtype=bool)
            mask[[out_index[t] for t in tokens]] = True
            mask[self._eos] = True
            self._allowed[key] = mask

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        providers = ["CPUExecutionProvider"]
        self._enc = ort.InferenceSession(str(folder / "encoder.onnx"), opts, providers=providers)
        self._dec = ort.InferenceSession(str(folder / "decoder.onnx"), opts, providers=providers)

    @classmethod
    def load(cls, folder: str | Path, threads: int | None = None) -> Model:
        return cls(folder, threads)

    @classmethod
    def from_pretrained(
        cls, repo_id: str, revision: str | None = None, threads: int | None = None
    ) -> Model:
        """Downloads the model from Hugging Face (or uses the cache) and loads it."""
        from huggingface_hub import hf_hub_download

        paths = [hf_hub_download(repo_id, f, revision=revision) for f in FILES]
        return cls(Path(paths[0]).parent, threads)

    def _encode(self, word: str, dialect: str, fmt: str) -> list[int]:
        unk = self._in_index["<unk>"]
        ids = [self._in_index[f"<{dialect}>"], self._in_index[f"<{fmt}>"]]
        ids += [self._in_index.get(ch, unk) for ch in word]
        return ids + [self._in_index["<eos>"]]

    def _check(self, dialect: str, fmt: str) -> None:
        if dialect not in self.dialects:
            raise ValueError(f"unsupported dialect: {dialect!r} (available: {self.dialects})")
        if fmt not in self.formats:
            raise ValueError(f"unsupported format: {fmt!r} (available: {self.formats})")

    def words(self, words: list[str], dialect: str, fmt: str = "kokoro") -> list[str]:
        """Pronunciation of each word (lowercased), in one batch."""
        self._check(dialect, fmt)
        if not words:
            return []
        # Words longer than the model allows are truncated (tags and <eos> take 3 positions).
        seqs = [self._encode(w.lower()[: self.max_src - 3], dialect, fmt) for w in words]
        src = np.zeros((len(seqs), max(len(s) for s in seqs)), dtype=np.int64)
        for i, s in enumerate(seqs):
            src[i, : len(s)] = s
        cross_k, cross_v, src_bias = self._enc.run(None, {"src": src})

        b = len(seqs)
        n_layers, n_heads, head_dim = self._cache_shape
        self_k = np.zeros((n_layers, b, n_heads, 0, head_dim), dtype=np.float32)
        self_v = self_k
        allowed = self._allowed[f"{dialect}|{fmt}"]
        token = np.full((b, 1), self._bos, dtype=np.int64)
        done = np.zeros(b, dtype=bool)
        out: list[list[int]] = [[] for _ in range(b)]
        for step in range(self.max_tgt - 1):
            logits, self_k, self_v = self._dec.run(
                None,
                {
                    "token": token,
                    "step": np.array(step, dtype=np.int64),
                    "self_k": self_k,
                    "self_v": self_v,
                    "cross_k": cross_k,
                    "cross_v": cross_v,
                    "src_bias": src_bias,
                },
            )
            logits = np.where(allowed, logits, -np.inf)
            if step == 0:
                logits[:, self._eos] = -np.inf  # at least one symbol
            nxt = logits.argmax(-1)
            for i in np.flatnonzero(~done):
                out[i].append(int(nxt[i]))
            done |= nxt == self._eos
            if done.all():
                break
            token = nxt[:, None].astype(np.int64)
        return [self._decode(ids) for ids in out]

    def _decode(self, ids: list[int]) -> str:
        chars = []
        for i in ids:
            if i == self._eos:
                break
            if i not in self._special:
                chars.append(self._output[i])
        return "".join(chars)
