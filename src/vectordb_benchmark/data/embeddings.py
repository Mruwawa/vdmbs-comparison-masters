"""Embedding generation — real (model-based) and mock (deterministic random) modes."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from ..logging import get_logger

logger = get_logger(__name__)

_MODEL_CACHE: dict[str, Any] = {}


def _get_model(model_name: str) -> Any:
    if model_name not in _MODEL_CACHE:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for real embedding mode. "
                "Install it with: pip install -e \".[embedding]\""
            ) from exc
        logger.info("Loading model '%s' …", model_name)
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


def mock_embeddings(
    texts: list[str],
    dimension: int = 768,
    seed: int = 42,
) -> list[list[float]]:
    """Return deterministic pseudo-random unit vectors.

    Useful for testing infrastructure without a real embedding model.
    Do NOT use for quality evaluation — results are meaningless.
    """
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((len(texts), dimension)).astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    vectors = vectors / norms
    return vectors.tolist()


def generate_embeddings(
    texts: list[str],
    model_name: str,
    mode: Literal["real", "mock"] = "mock",
    dimension: int = 768,
    seed: int = 42,
    batch_size: int = 64,
) -> list[list[float]]:
    """Generate embeddings for a list of texts.

    Parameters
    ----------
    texts:      Input texts.
    model_name: HuggingFace / OpenAI / other model identifier (used in 'real' mode).
    mode:       'mock' returns deterministic random vectors; 'real' calls the model.
    dimension:  Expected embedding dimensionality (validated in 'real' mode).
    seed:       RNG seed for 'mock' mode.
    batch_size: Number of texts per inference call in 'real' mode.
    """
    if mode == "mock":
        logger.warning(
            "mock embedding mode — vectors are random and must not be used for quality evaluation"
        )
        return mock_embeddings(texts, dimension=dimension, seed=seed)

    model = _get_model(model_name)

    logger.info(
        "Encoding %d texts in batches of %d …", len(texts), batch_size
    )
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    actual_dim = vectors.shape[1]
    if actual_dim != dimension:
        raise ValueError(
            f"Model '{model_name}' produces {actual_dim}-d vectors but --dimension={dimension} was given. "
            f"Pass --dimension {actual_dim} to fix this."
        )

    return vectors.tolist()
