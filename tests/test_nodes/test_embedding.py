import numpy as np
import pytest

from app.nodes.embedding.embed import Embedder, resolve_device


def test_resolve_device_honours_explicit_choice():
    assert resolve_device("cpu") == "cpu"


def test_resolve_device_auto_picks_something_real():
    assert resolve_device("auto") in {"cpu", "mps", "cuda"}


def test_dimension_matches_model(embedder):
    assert embedder.dimension == 384


def test_encode_shape_and_dtype(embedder):
    vectors = embedder.encode(["the keeper watched the storm", "gulls circled the harbour"])
    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32


def test_vectors_are_unit_length(embedder):
    vectors = embedder.encode(["a short line", "another line entirely", "third"])
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_empty_input_returns_empty_matrix(embedder):
    vectors = embedder.encode([])
    assert vectors.shape == (0, 384)


def test_encoding_is_deterministic(embedder):
    first = embedder.encode(["the lighthouse at Kessel Point"])
    second = embedder.encode(["the lighthouse at Kessel Point"])
    assert np.allclose(first, second)


def test_chunks_encode_to_one_vector_each(embedder, kessel_chunks):
    vectors = embedder.encode_chunks(kessel_chunks)
    assert vectors.shape == (len(kessel_chunks), 384)


def test_oversized_text_raises_instead_of_truncating(embedder):
    too_long = "the sea kept moving against the black rock " * 40
    with pytest.raises(ValueError, match="exceeding the"):
        embedder.assert_within_input_limit([too_long])


def test_chunker_output_always_fits_the_model(embedder, kessel_chunks):
    embedder.assert_within_input_limit([c.text for c in kessel_chunks])


def test_similar_text_scores_higher_than_unrelated(embedder):
    query = embedder.encode(["how long did the keeper serve?"])[0]
    related = embedder.encode(["he had served the light for thirty-one years"])[0]
    unrelated = embedder.encode(["quarterly revenue grew by twelve percent"])[0]
    assert float(query @ related) > float(query @ unrelated)


def test_offline_mode_sets_the_hub_flag(monkeypatch):
    """The service's only outbound traffic is cache revalidation at model load; offline mode is
    what makes 'runs entirely locally' literally true."""
    import os

    from app.settings import Settings
    import app.nodes.embedding.embed as embed_module

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(embed_module, "get_settings", lambda: Settings(offline_models=True))
    embed_module.Embedder(device="cpu")
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
