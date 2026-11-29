"""Hybrid retrieval: dense embeddings + BM25 fused with weighted reciprocal-rank fusion."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from .ingest import Chunk

# Word characters PLUS combining marks: Indic vowel signs (e.g. ि ु in Hindi, ா ி in Tamil) are category Mn/Mc,
# which plain \w does not match, so words like "छुट्टी" would be chopped into fragments.
WORD = r"[\ẁ-ͯऀ-෿฀-๿က-႟]"
_TOKEN_RE = re.compile(rf"{WORD}+(?:[.-]{WORD}+)*")
STOPWORDS = set("""a an the and or of to in on for with by at from is are was were be been being this that these those
it its as if then than so such can could may might must shall should will would do does did not no nor any all each
i you he she we they me my your our their them his her what which who whom whose when where why how about into over
under up down out off per via etc also only just more most other some there here have has had""".split())


def tokenize(text: str) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    return [stem(t) for t in toks if t not in STOPWORDS]


def stem(t: str) -> str:
    if not t.isascii():  # the suffix stripper is English-only; leave other scripts untouched
        return t
    for suf in ("ings", "ing", "ies", "ed", "es", "s"):
        if len(t) > len(suf) + 2 and t.endswith(suf):
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


ENGLISH_EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
MULTILINGUAL_EMBEDDER = "intfloat/multilingual-e5-small"   # ~100 languages incl. Hindi, Tamil, Bengali, Telugu


class Embedder:
    """sentence-transformers if available, else a hashed bag-of-words fallback."""

    def __init__(self, model_name: str = ENGLISH_EMBEDDER):
        self.model_name = model_name
        self._model = None
        self.backend = "hash"
        self.e5 = "e5" in model_name.lower()   # e5 models expect "query: " / "passage: " prefixes
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(model_name, device="cpu")
            self.backend = model_name
        except Exception:  # noqa: BLE001
            self._model = None

    def encode(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        if self._model is not None:
            if self.e5:
                texts = [f"{kind}: {t}" for t in texts]
            v = self._model.encode(texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
            return np.asarray(v, dtype=np.float32)
        dim = 1024
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, hash(tok) % dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


@lru_cache(maxsize=4)
def get_embedder(model_name: str = ENGLISH_EMBEDDER) -> Embedder:
    return Embedder(model_name)


@dataclass
class Hit:
    chunk: Chunk
    score: float        # fused score
    dense: float        # cosine similarity in [-1, 1]
    lexical: float      # normalised BM25 in [0, 1]
    rank: int


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | str | None = None):
        if not chunks:
            raise ValueError("cannot index zero chunks")
        self.chunks = chunks
        self.embedder = get_embedder(embedder) if isinstance(embedder, str) else (embedder or get_embedder())
        self._by_id = {c.id: i for i, c in enumerate(chunks)}
        self.vectors = self.embedder.encode([self._embed_text(c) for c in chunks])
        self.bm25 = BM25Okapi([tokenize(self._embed_text(c)) or ["_"] for c in chunks])

    @staticmethod
    def _embed_text(c: Chunk) -> str:
        return f"{c.doc} {c.section}\n{c.text}"

    def get(self, chunk_id: str) -> Chunk | None:
        i = self._by_id.get(chunk_id)
        return self.chunks[i] if i is not None else None

    def neighbors(self, chunk: Chunk, n: int) -> list[Chunk]:
        out = []
        for d in range(-n, n + 1):
            if d == 0:
                continue
            c = self.get(f"{chunk.doc}#{chunk.index + d}")
            if c:
                out.append(c)
        return out

    def dense_scores(self, query: str) -> np.ndarray:
        q = self.embedder.encode([query], kind="query")[0]
        return self.vectors @ q

    def search(self, query: str, k: int = 5, mode: str = "hybrid", bm25_weight: float = 0.5,
               expand_neighbors: int = 0) -> list[Hit]:
        dense = self.dense_scores(query)
        lex = np.asarray(self.bm25.get_scores(tokenize(query) or ["_"]), dtype=np.float32)
        lex_norm = lex / lex.max() if lex.max() > 0 else lex
        if mode == "dense":
            fused = dense.copy()
        elif mode == "bm25":
            fused = lex_norm.copy()
        else:
            # weighted reciprocal rank fusion (robust to score-scale differences)
            rrf_k = 60
            d_rank = np.empty_like(dense)
            d_rank[np.argsort(-dense)] = np.arange(len(dense))
            l_rank = np.empty_like(lex)
            l_rank[np.argsort(-lex)] = np.arange(len(lex))
            fused = (1 - bm25_weight) / (rrf_k + d_rank) + bm25_weight / (rrf_k + l_rank)
        order = np.argsort(-fused)[:k]
        hits = [Hit(self.chunks[i], float(fused[i]), float(dense[i]), float(lex_norm[i]), r)
                for r, i in enumerate(order)]
        if expand_neighbors > 0:
            seen = {h.chunk.id for h in hits}
            extra = []
            for h in hits:
                for nb in self.neighbors(h.chunk, expand_neighbors):
                    if nb.id not in seen:
                        seen.add(nb.id)
                        i = self._by_id[nb.id]
                        extra.append(Hit(nb, float(fused[i]), float(dense[i]), float(lex_norm[i]), len(hits) + len(extra)))
            hits += extra
        return hits
