"""Dense and sparse encoders (hybrid retrieval).

- Dense: BGE (`DENSE_MODEL`), normalized vectors; queries get `DENSE_QUERY_PREFIX`.
- Sparse: OpenSearch neural sparse doc-v3-distill (`SPARSE_MODEL`). Documents go
  through the neural model (worker); queries are inference-free (tokenizer + IDF
  weights), so query encoding in the API is cheap.

`local` implementations use sentence-transformers on CPU. `fake` implementations
are deterministic and hash-based, for tests: they never download a model.
"""

import hashlib
import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from app.config import CommonSettings

TokenWeights = dict[str, float]

DEFAULT_SPECIAL_TOKENS = frozenset({"[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"})


class DenseEncoder(Protocol):
    dimension: int

    def encode_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def encode_query(self, text: str) -> list[float]: ...


class SparseEncoder(Protocol):
    def encode_documents(self, texts: Sequence[str]) -> list[TokenWeights]: ...

    def encode_query(self, text: str) -> TokenWeights: ...


@dataclass(frozen=True)
class Encoders:
    dense: DenseEncoder
    sparse: SparseEncoder


def to_token_weights(
    pairs: Iterable[tuple[str, float]],
    special_tokens: frozenset[str] = DEFAULT_SPECIAL_TOKENS,
    top_k: int = 0,
) -> TokenWeights:
    """Token -> weight map for `rank_features` / `neural_sparse`.

    Drops special tokens and non-positive weights; with top_k > 0 keeps only the
    top_k heaviest tokens.
    """
    weights: TokenWeights = {}
    for token, weight in pairs:
        value = float(weight)
        if value > 0 and token not in special_tokens:
            weights[token] = weights.get(token, 0.0) + value
    if top_k > 0 and len(weights) > top_k:
        heaviest = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        weights = dict(heaviest)
    return weights


# --- local (sentence-transformers) --------------------------------------------


class LocalDenseEncoder:
    def __init__(self, model_name: str, query_prefix: str, batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        dimension = self.model.get_embedding_dimension()
        if dimension is None:
            raise RuntimeError(f"dense model {model_name} reports no embedding dimension")
        self.dimension = int(dimension)

    def encode_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [row.tolist() for row in vectors]

    def encode_query(self, text: str) -> list[float]:
        vectors = self.model.encode(
            [self.query_prefix + text],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors[0].tolist()


class LocalSparseEncoder:
    def __init__(self, model_name: str, batch_size: int = 32, doc_top_k: int = 0) -> None:
        from sentence_transformers import SparseEncoder as STSparseEncoder

        self.model = STSparseEncoder(model_name, device="cpu")
        self.batch_size = batch_size
        self.doc_top_k = doc_top_k
        tokenizer = getattr(self.model, "tokenizer", None)
        specials = getattr(tokenizer, "all_special_tokens", None)
        self.special_tokens = frozenset(specials) if specials else DEFAULT_SPECIAL_TOKENS

    def _decode(self, embeddings: object, top_k: int) -> list[TokenWeights]:
        decoded = self.model.decode(embeddings)  # type: ignore[arg-type]
        rows = decoded if decoded and isinstance(decoded[0], list) else [decoded]
        return [to_token_weights(row, self.special_tokens, top_k) for row in rows]  # type: ignore[arg-type]

    def encode_documents(self, texts: Sequence[str]) -> list[TokenWeights]:
        if not texts:
            return []
        embeddings = self.model.encode_document(
            list(texts), batch_size=self.batch_size, show_progress_bar=False
        )
        return self._decode(embeddings, self.doc_top_k)

    def encode_query(self, text: str) -> TokenWeights:
        embeddings = self.model.encode_query([text], show_progress_bar=False)
        return self._decode(embeddings, 0)[0]


# --- fake (tests) -----------------------------------------------------------------

_WORD = re.compile(r"\w+")


def _words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def _bucket(word: str, size: int) -> int:
    return int.from_bytes(hashlib.sha256(word.encode()).digest()[:8], "big") % size


class FakeDenseEncoder:
    """Bag of hashed words, normalized: texts sharing words have similar vectors."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension

    def _encode(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for word in _words(text) or ["<empty>"]:
            vector[_bucket(word, self.dimension)] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def encode_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def encode_query(self, text: str) -> list[float]:
        return self._encode(text)


class FakeSparseEncoder:
    """Lowercased word counts (log-scaled) as token weights."""

    def __init__(self, doc_top_k: int = 0) -> None:
        self.doc_top_k = doc_top_k

    @staticmethod
    def _encode(text: str, top_k: int) -> TokenWeights:
        counts = Counter(_words(text))
        return to_token_weights(((w, 1.0 + math.log(c)) for w, c in counts.items()), top_k=top_k)

    def encode_documents(self, texts: Sequence[str]) -> list[TokenWeights]:
        return [self._encode(t, self.doc_top_k) for t in texts]

    def encode_query(self, text: str) -> TokenWeights:
        return self._encode(text, 0)


# --- factory -----------------------------------------------------------------------


def load_encoders(
    settings: CommonSettings,
    *,
    query_prefix: str = "",
    batch_size: int = 32,
    sparse_doc_top_k: int = 0,
) -> Encoders:
    """Load both encoders (slow for `local`: call once per process)."""
    if settings.embedding_provider == "fake":
        return Encoders(FakeDenseEncoder(settings.dense_dim), FakeSparseEncoder(sparse_doc_top_k))
    dense = LocalDenseEncoder(settings.dense_model, query_prefix, batch_size)
    if dense.dimension != settings.dense_dim:
        raise RuntimeError(
            f"{settings.dense_model} produces {dense.dimension}-dim vectors "
            f"but DENSE_DIM={settings.dense_dim}"
        )
    sparse = LocalSparseEncoder(settings.sparse_model, batch_size, sparse_doc_top_k)
    return Encoders(dense, sparse)
