"""Event extraction from conversation sessions using Gemini."""

import json
import logging
import os
from datetime import date

import numpy as np
import google.generativeai as genai

from config import GEMINI_MODEL_LITE
from memory.storage import load_events, save_events, load_embeddings, save_embeddings

logger = logging.getLogger(__name__)

EXTRACTION_PROMPT_TEMPLATE = """
Extract "Atomic Events" from this conversation session for a memory retrieval system.

An Atomic Event is a single, specific real-world action or fact.
If a user mentions multiple distinct actions in one turn, split them into separate events.

Output ONLY valid JSON:
{{
  "events": [
    {{
      "status": "completed|ongoing|planned",
      "time_window": {{
        "start": "YYYY-MM-DD",
        "end": "YYYY-MM-DD",
        "original_expression": "e.g., last weekend, a few weeks ago"
      }},
      "profile_categories": ["category"],
      "original_text": "The EXACT sentence(s) from the dialogue containing the event. Preserve emotions and nuance.",
      "search_text": "A standalone, factual summary for vector search. Resolve 'I' to 'User', resolve pronouns to specific nouns, and include the absolute date."
    }}
  ]
}}

Profile Categories:
- Demographic data
- Occupation/Education/Background
- Professional interest/Tech
- Health/Lifestyle
- Hobby/Interests/Preference
- Family/Relationship
- Values/Religion

Rules for Extraction:
1. **Atomic Splitting**: If a turn contains multiple topics (e.g., "I went hiking yesterday and bought a laptop today"), split into TWO events.
2. **Time Resolution (Context Priority)**:
   - **Step 1**: Identify any "Anchor Date" in the conversation (e.g., if Assistant says "June 15th", that is the Anchor).
   - **Step 2**: Resolve relative dates (e.g., "the 17th") based on the **Anchor Date**.
   - **Step 3**: Only use Current Date: {current_date} if NO context is found.
3. **Search Text Optimization**:
   - BAD: "I went there." (Too vague for embedding)
   - GOOD: "User went to Red Rock Canyon for a hike on 2023-10-15."
4. **Original Text Preservation**: Keep the user's tone, hesitation, or specific wording in `original_text`.

Current Date: {current_date}

Conversation Session:
\"\"\"
{session_text}
\"\"\"

Output JSON:
"""


def _build_session_text(history: list[dict]) -> str:
    """Convert session history to the format used in extraction prompt."""
    lines = []
    for turn in history:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        lines.append(f"{role}: {content}")
    return "\n\n".join(lines)


def extract_and_store_events(user_id: str,
                              session_history: list[dict],
                              previous_event_count: int) -> list[dict]:
    """Extract events from the full session history, store only new ones.

    Args:
        user_id: The user ID.
        session_history: Full conversation history for the current session.
        previous_event_count: Number of events already extracted from this session
                              (used to get only new events from re-extraction).

    Returns the list of newly extracted events (may be empty).
    """
    session_text = _build_session_text(session_history)
    if not session_text.strip():
        return []

    current_date = date.today().isoformat()
    prompt = EXTRACTION_PROMPT_TEMPLATE.format(
        current_date=current_date,
        session_text=session_text,
    )

    try:
        model = genai.GenerativeModel(GEMINI_MODEL_LITE)
        response = model.generate_content(prompt)

        if not getattr(response, "candidates", None):
            logger.warning("Event extraction blocked or empty")
            return []

        text = response.text.strip()

        # Strip markdown code fences
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        result = json.loads(text)
        all_session_events = result.get("events", [])
        if not isinstance(all_session_events, list):
            return []

    except Exception as e:
        logger.warning("Event extraction failed: %s", e)
        return []

    # Only take newly extracted events (beyond what we already stored)
    new_events = all_session_events[previous_event_count:]
    if not new_events:
        return []

    # Add metadata
    for ev in new_events:
        ev["source_date"] = current_date

    # Persist events
    existing = load_events(user_id)
    existing.extend(new_events)
    save_events(user_id, existing)

    # Embed the new events' search_text（別プロセスで実行し CUDA コンテキスト破損を回避）
    try:
        import subprocess, sys
        project_root = os.path.dirname(os.path.dirname(__file__))
        log_path = os.path.join(project_root, "data", "embed_worker.log")
        log_file = open(log_path, "a", encoding="utf-8")
        subprocess.Popen(
            [sys.executable, "-m", "memory.embed_worker", user_id],
            cwd=project_root,
            stdout=log_file,
            stderr=log_file,
        )
        logger.info("Embedding worker launched for user %s (log: %s)", user_id, log_path)
    except Exception as e:
        logger.warning("Failed to launch embedding worker: %s", e)

    return new_events
