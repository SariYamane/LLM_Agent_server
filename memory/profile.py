"""User profile extraction and update using Gemini."""

import json
import logging

import google.generativeai as genai

from config import GEMINI_MODEL_LITE

logger = logging.getLogger(__name__)

PROFILE_SYSTEM_PROMPT = """
Read the following user utterance log and generate a Stable Persona Profile that reflects the user's long-term and stable characteristics.

Follow all rules below:

*Exclude short-term emotions, complaints, and single events. Extract only traits that appear repeatedly and indicate long-term stability.
*The profile must consist of 7 categories. Each category MUST contain at most 5 bullets.
*If any category currently has more than 5 bullets, you MUST rewrite it to keep only the 3-5 most important bullets and delete the others.
*You must follow the category definitions described later.
*Each bullet must be exactly one sentence. Do not make vague guesses or speculative inferences.
*Output must strictly follow the JSON format below:

{
  "demographic_data": [
    "...",
    "..."
  ],
  "occupation_education_background": [
    "...",
    "..."
  ],
  "professional_interest_tech": [
    "...",
    "..."
  ],
  "health_lifestyle": [
    "...",
    "..."
  ],
  "hobby_interests_preference": [
    "...",
    "..."
  ],
  "family_relationship": [
    "...",
    "..."
  ],
  "values_religion": [
    "...",
    "..."
  ]
}

*The following section describes the content of each profile category:
1. demographic_data
Describe stable demographic attributes such as age range, gender (only if explicitly stated), region of residence, and primary language. Do not guess uncertain information.

2. occupation_education_background
Describe the user's academic history, enrollment, major, occupation, and social roles. Important year-based information (e.g., enrollment year, graduation year) may be included. Exclude short-term course content.

3. professional_interest_tech
Describe long-term professional interests, technical interests, research domains, and technical skills. Include only recurring and stable tendencies.

4. health_lifestyle
Describe long-term health conditions, health patterns, lifestyle habits, and any illness, hospitalization, or treatment explicitly stated in the dialogue. Do not infer medical conditions.

5. hobby_interests_preference
Describe the user's long-term hobbies, interests, and preferences, including genres, creative activities, and character preferences. Exclude one-off consumption.

6. family_relationship
Describe the user's family structure, household roles, long-term family dynamics, and stable friendship patterns. Exclude single-day conflicts or transient emotions.

7. values_religion
Describe the user's values, personality traits, beliefs, aesthetics, and moral tendencies. Include religious information only if explicitly mentioned. No speculation allowed.
""".strip()


def update_profile(current_profile: dict,
                   user_utterance: str,
                   assistant_response: str) -> dict:
    """Update user profile based on the latest conversation turn.

    Uses system_instruction + session-based prompting to match
    the evaluation script pattern.
    """
    current_profile_json = json.dumps(current_profile, ensure_ascii=False, indent=2)

    # Build session text from the single turn
    session_text = f"User: {user_utterance}"

    user_prompt = (
        "Here is the current user profile:\n"
        f"{current_profile_json}\n\n"
        "Here is a new dialogue session from the conversation:\n"
        f"{session_text}\n\n"
        "Update the stable persona profile by integrating any new long-term information from this session. \n"
        "If a category has more than 5 bullets, keep only the most important 3-5 and remove the rest. \n"
        "Do NOT remove valid stable traits just to shorten the text, except when enforcing the 5-bullet limit. \n"
    )

    try:
        model = genai.GenerativeModel(
            GEMINI_MODEL_LITE,
            system_instruction=PROFILE_SYSTEM_PROMPT,
        )
        response = model.generate_content(
            user_prompt,
            generation_config={"temperature": 0.2},
        )

        if not getattr(response, "candidates", None):
            logger.warning("Profile update blocked or empty response")
            return current_profile

        text = response.text.strip()

        # Strip markdown code fences if present
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        updated = json.loads(text)

        # Validate categories
        from config import PROFILE_CATEGORIES
        for cat in PROFILE_CATEGORIES:
            if cat not in updated:
                updated[cat] = current_profile.get(cat, [])
            if isinstance(updated[cat], str):
                updated[cat] = [updated[cat]] if updated[cat] else []
            # Enforce max 5 bullets
            if len(updated[cat]) > 5:
                updated[cat] = updated[cat][:5]

        return updated

    except Exception as e:
        logger.warning("Profile update failed: %s", e)
        return current_profile
