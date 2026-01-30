"""User profile extraction and update using Gemini."""

import json
import logging

import google.generativeai as genai

from config import GEMINI_MODEL, PROFILE_CATEGORIES
from prompts.templates import build_profile_update_prompt

logger = logging.getLogger(__name__)


def update_profile(current_profile: dict,
                   user_utterance: str,
                   assistant_response: str) -> dict:
    """Update user profile based on the latest conversation turn.

    Returns the updated profile dict. On failure, returns current_profile unchanged.
    """
    prompt = build_profile_update_prompt(
        current_profile, user_utterance, assistant_response
    )

    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(prompt)
        text = response.text.strip()

        # Strip markdown code fences if present
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        updated = json.loads(text)

        # Validate: ensure all required categories exist
        for cat in PROFILE_CATEGORIES:
            if cat not in updated:
                updated[cat] = current_profile.get(cat, [])
            # Ensure each category is a list
            if isinstance(updated[cat], str):
                updated[cat] = [updated[cat]] if updated[cat] else []

        return updated

    except Exception as e:
        logger.warning("Profile update failed: %s", e)
        return current_profile
