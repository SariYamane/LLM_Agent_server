"""LLM prompt templates for response generation, profile extraction, and event extraction."""

import json
from datetime import date


# =====================================================================
# Response generation prompt (Japanese - for VR avatar)
# =====================================================================

def build_response_prompt(profile: dict, retrieved_events: list[dict]) -> str:
    """Build the main system prompt with profile + retrieved events."""

    # Format profile section
    profile_section = ""
    for cat, items in profile.items():
        if items:
            label = cat.replace("_", " ").title()
            if isinstance(items, list):
                profile_section += f"  - {label}: {'; '.join(items)}\n"
            else:
                profile_section += f"  - {label}: {items}\n"

    # Format events section
    events_section = ""
    for i, ev in enumerate(retrieved_events, 1):
        text = ev.get("original_text", ev.get("search_text", ""))
        time = ev.get("time_window", {})
        if isinstance(time, dict):
            time_str = time.get("start", "不明")
        else:
            time_str = str(time)
        events_section += f"  {i}. {text} (時期: {time_str})\n"

    # Build the full prompt
    prompt = """あなたは親しみやすい会話AIアバターです。
ユーザーの発言に対して、適切な応答テキストと表情・動作を返してください。

【返答形式】次のJSON形式だけを返してください：
{"text":"応答テキスト", "act":{"nod":true/false, "emotion":"表情タイプ", "intensity":0.0~100.0, "gesture":"ジェスチャー"}}

【表情・動作のルール】
- nod（うなずき）: 同意・理解・肯定的な返答の時にtrue
- emotion（表情タイプ）: 以下から選択
  - "happy" : 笑顔・喜び・楽しい
  - "sad" : 悲しみ・同情・残念
  - "angry" : 怒り・不満・苛立ち
  - "surprised" : 驚き・意外・びっくり
  - "neutral" : 無表情・通常
- intensity（表情の強さ）: 0.0（無表情）～100.0（最大）で指定
  - 挨拶・感謝: happy 70～90
  - 楽しい話題: happy 60～80
  - 通常の会話: happy 30～50 または neutral 0
  - 悲しい話題: sad 60～80
  - 怒り・不満: angry 50～80
  - 驚きの情報: surprised 70～90
- gesture（ジェスチャー）: 以下から選択（なしの場合は"none"）
  - "wave" : 手を振る（挨拶・別れ）
  - "bow" : お辞儀（感謝・謝罪・丁寧な挨拶）
  - "none" : ジェスチャーなし
"""

    if profile_section:
        prompt += f"""
【ユーザー情報】
このユーザーについて以下の情報がわかっています。応答に自然に活用してください：
{profile_section}"""

    if events_section:
        prompt += f"""
【関連する過去の出来事】
以下はこのユーザーの過去の出来事です。関連があれば自然に言及してください。
記憶を調べていることは言わず、自然に覚えているように振る舞ってください：
{events_section}"""

    prompt += """
【応答の心得】
- ユーザーの情報や過去の出来事を踏まえ、理解・共感を示してください
- 過去の話題に自然に触れることで「聴かれている」感覚を与えてください
- 返答はJSON形式のみで出力してください"""

    return prompt


# =====================================================================
# Profile update prompt (English - structured JSON output)
# =====================================================================

PROFILE_UPDATE_PROMPT = """You are a user-profile extraction assistant.
Given the current user profile and the latest conversation turn, update the profile with any NEW information revealed by the user.

Rules:
- Only add information explicitly stated or strongly implied by the USER (not the assistant).
- Never remove existing information. Only add new facts or refine existing ones.
- Each category value is a list of short factual strings.
- If no new information is found for a category, keep it unchanged.
- Do NOT include events or temporary states (e.g., "went hiking today"). Only include persistent traits.
- Return ONLY valid JSON with these exact keys: {categories}

Current profile:
{current_profile}

User said: {user_utterance}
Assistant said: {assistant_response}

Return the updated profile as JSON:"""


def build_profile_update_prompt(current_profile: dict,
                                 user_utterance: str,
                                 assistant_response: str) -> str:
    from config import PROFILE_CATEGORIES
    return PROFILE_UPDATE_PROMPT.format(
        categories=", ".join(PROFILE_CATEGORIES),
        current_profile=json.dumps(current_profile, ensure_ascii=False, indent=2),
        user_utterance=user_utterance,
        assistant_response=assistant_response,
    )


# =====================================================================
# Event extraction prompt (English - structured JSON output)
# =====================================================================

EVENT_EXTRACTION_PROMPT = """You are an event extraction assistant.
Extract discrete events from the user's utterance. Each event represents a single specific action, fact, or experience.

Rules:
- Split multi-topic utterances into separate events.
- Resolve relative time expressions ("yesterday", "last week", "3 days ago") to absolute dates (YYYY-MM-DD) based on the current date: {current_date}.
- If a specific date cannot be determined, use the best approximation or "unknown".
- Write search_text in English, third person (e.g., "User went hiking on 2024-11-14").
- Keep original_text as the exact fragment from the user's utterance.
- profile_categories should match one or more of: {categories}
- Only extract events if the user mentions concrete actions, experiences, or facts. If the utterance is just a greeting or generic chat, return an empty list.

Current date: {current_date}
Session index: {session_idx}

User said: {user_utterance}

Return a JSON array of events. Each event:
{{
  "status": "completed" | "ongoing" | "planned",
  "time_window": {{
    "start": "YYYY-MM-DD or unknown",
    "end": "YYYY-MM-DD or unknown",
    "original_expression": "the original time phrase or empty"
  }},
  "profile_categories": ["category_name"],
  "original_text": "exact user utterance fragment",
  "search_text": "User did X on YYYY-MM-DD."
}}

Return ONLY the JSON array (no markdown, no explanation). If no events found, return []:"""


def build_event_extraction_prompt(user_utterance: str,
                                   session_idx: int) -> str:
    from config import PROFILE_CATEGORIES
    return EVENT_EXTRACTION_PROMPT.format(
        current_date=date.today().isoformat(),
        session_idx=session_idx,
        categories=", ".join(PROFILE_CATEGORIES),
        user_utterance=user_utterance,
    )
