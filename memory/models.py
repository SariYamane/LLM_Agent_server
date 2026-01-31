"""Singleton loaders for Stella embedding model and FlagReranker (Cross-Encoder)."""

import logging
import threading

import torch
import numpy as np
from sentence_transformers import SentenceTransformer, util

from config import STELLA_MODEL, RERANKER_MODEL

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_embedding_model = None
_reranker_model = None


def get_embedding_model() -> SentenceTransformer:
    """Lazy-load and return the Stella SentenceTransformer model."""
    global _embedding_model
    if _embedding_model is None:
        with _lock:
            if _embedding_model is None:
                logger.info("Loading embedding model: %s", STELLA_MODEL)
                _embedding_model = SentenceTransformer(
                    STELLA_MODEL,
                    trust_remote_code=True,
                    local_files_only=True,
                    device="cuda" if torch.cuda.is_available() else "cpu",
                    config_kwargs={
                        "use_memory_efficient_attention": False,
                        "unpad_inputs": False,
                    },
                )
                logger.info("Embedding model loaded.")
    return _embedding_model


def get_reranker_model():
    """Lazy-load and return the FlagReranker (Cross-Encoder: BAAI/bge-reranker-v2-m3)."""
    global _reranker_model
    if _reranker_model is None:
        with _lock:
            if _reranker_model is None:
                from FlagEmbedding import FlagReranker
                logger.info("Loading reranker (Cross-Encoder): %s", RERANKER_MODEL)
                _reranker_model = FlagReranker(RERANKER_MODEL, use_fp16=True)
                logger.info("Reranker loaded.")
    return _reranker_model


def encode_texts(texts: list[str]) -> np.ndarray:
    """Encode a list of texts into embeddings using Stella.

    Returns numpy array of shape (n, dim).
    """
    model = get_embedding_model()
    embs = model.encode(texts, convert_to_tensor=True)
    return embs.cpu().numpy()


def encode_query(query: str) -> torch.Tensor:
    """Encode a single query into a torch tensor (stays on model device)."""
    model = get_embedding_model()
    return model.encode(query, convert_to_tensor=True)


def rerank(query: str, candidates: list[str]) -> list[tuple[int, float]]:
    """Rerank candidates using Cross-Encoder (FlagReranker.compute_score).

    Returns list of (original_index, score) sorted by score descending.
    """
    if not candidates:
        return []
    reranker = get_reranker_model()
    pairs = [[query, c] for c in candidates]
    scores = reranker.compute_score(pairs)
    # compute_score may return a single float if only one pair
    if isinstance(scores, (int, float)):
        scores = [scores]
    indexed = [(i, float(s)) for i, s in enumerate(scores)]
    indexed.sort(key=lambda x: x[1], reverse=True)
    return indexed
