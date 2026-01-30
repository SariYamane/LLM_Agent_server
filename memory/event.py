"""Event extraction from user utterances using Gemini."""

import json
import logging
from datetime import date

import numpy as np
import google.generativeai as genai

from config import GEMINI_MODEL
from prompts.templates import build_event_extraction_prompt
from memory.storage import load_events, save_events, load_embeddings, save_embeddings

logger = logging.getLogger(__name__)


def extract_and_store_events(user_id: str,
                              user_utterance: str,
                              session_idx: int) -> list[dict]:
    """Extract events from user utterance, embed them, and persist.

    Returns the list of newly extracted events (may be empty).
    """
    prompt = build_event_extraction_prompt(user_utterance, session_idx)

    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(prompt)
        text = response.text.strip()

        # Strip markdown code fences
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        new_events = json.loads(text)
        if not isinstance(new_events, list):
            return []

    except Exception as e:
        logger.warning("Event extraction failed: %s", e)
        return []

    if not new_events:
        return []

    # Add metadata
    today = date.today().isoformat()
    for ev in new_events:
        ev["session_idx"] = session_idx
        ev["source_date"] = today

    # Persist events
    existing = load_events(user_id)
    existing.extend(new_events)
    save_events(user_id, existing)

    # Embed the new events' search_text
    try:
        from memory.models import encode_texts
        search_texts = [ev.get("search_text", "") for ev in new_events]
        new_embs = encode_texts(search_texts)

        old_embs = load_embeddings(user_id)
        if old_embs is not None:
            combined = np.vstack([old_embs, new_embs])
        else:
            combined = new_embs
        save_embeddings(user_id, combined)

    except Exception as e:
        logger.warning("Event embedding failed (RAG search may be incomplete): %s", e)

    return new_events
