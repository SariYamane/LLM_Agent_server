"""Two-stage RAG retrieval: dense vector search (Stella) + Cross-Encoder reranking."""

import logging

import torch
import numpy as np
from sentence_transformers import util

from config import RETRIEVAL_TOP_K, RERANK_TOP_L
from memory.storage import load_events, load_embeddings

logger = logging.getLogger(__name__)


def search_memories(user_id: str, query: str) -> list[dict]:
    """Search user's event memories relevant to the query.

    Pipeline (same as evaluate_with_event_geminiprompt_and_prof.py):
      1. Stella encode query -> cos_sim -> torch.topk -> top-K candidates
      2. FlagReranker Cross-Encoder -> top-L results

    Returns up to L event dicts. Returns [] if no events or models unavailable.
    """
    events = load_events(user_id)
    if not events:
        return []

    embeddings_np = load_embeddings(user_id)
    if embeddings_np is None or len(embeddings_np) == 0:
        return []

    corpus_embeddings = torch.tensor(embeddings_np)

    # --- Stage 1: Dense retrieval (Stella + cos_sim) ---
    try:
        from memory.models import encode_query
        query_emb = encode_query(query)
    except Exception as e:
        logger.warning("Embedding model unavailable, skipping RAG: %s", e)
        return []

    # Match devices
    if query_emb.device != corpus_embeddings.device:
        corpus_embeddings = corpus_embeddings.to(query_emb.device)

    scores = util.cos_sim(query_emb, corpus_embeddings)[0]
    top_k = min(RETRIEVAL_TOP_K, len(events))
    top_k_indices = torch.topk(scores, k=top_k).indices.tolist()

    candidates = [
        events[i] for i in top_k_indices
        if i < len(events) and events[i] is not None
    ]
    if not candidates:
        return []

    # --- Stage 2: Cross-Encoder reranking (FlagReranker) ---
    candidate_texts = [c.get("original_text", "") for c in candidates]

    try:
        from memory.models import rerank
        ranked = rerank(query, candidate_texts)
    except Exception as e:
        logger.warning("Reranker unavailable, using dense scores only: %s", e)
        return candidates[:RERANK_TOP_L]

    # Take top-L
    top_l = ranked[:RERANK_TOP_L]
    results = [candidates[idx] for idx, _score in top_l]
    return results
