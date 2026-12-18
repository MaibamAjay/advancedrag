import math

from app.rag.embeddings import FakeDenseEncoder, FakeSparseEncoder, to_token_weights


def test_sparse_map_drops_special_tokens_and_zero_weights() -> None:
    pairs = [("[CLS]", 2.0), ("hello", 1.5), ("[SEP]", 1.0), ("world", 0.0), ("[PAD]", 0.3)]
    assert to_token_weights(pairs) == {"hello": 1.5}


def test_sparse_map_top_k_keeps_heaviest_tokens() -> None:
    pairs = [("a", 0.1), ("b", 0.9), ("c", 0.5), ("d", 0.7)]
    assert to_token_weights(pairs, top_k=2) == {"b": 0.9, "d": 0.7}
    assert len(to_token_weights(pairs, top_k=0)) == 4  # 0 = keep all


def test_sparse_map_keeps_subword_and_punctuation_tokens() -> None:
    assert to_token_weights([("##ing", 0.4), (".", 0.2)]) == {"##ing": 0.4, ".": 0.2}


def test_fake_dense_is_deterministic_normalized_and_similarity_aware() -> None:
    enc = FakeDenseEncoder(32)
    a, b, c = enc.encode_documents(["refund policy days", "refund policy", "kubernetes"])
    assert a == enc.encode_documents(["refund policy days"])[0]
    assert math.isclose(sum(v * v for v in a), 1.0, rel_tol=1e-9)
    dot = lambda x, y: sum(i * j for i, j in zip(x, y, strict=True))  # noqa: E731
    assert dot(a, b) > dot(a, c)


def test_fake_sparse_query_and_document_share_tokens() -> None:
    enc = FakeSparseEncoder()
    doc = enc.encode_documents(["The refund policy allows refunds."])[0]
    query = enc.encode_query("refund policy?")
    assert {"refund", "policy"} <= set(doc) & set(query)
