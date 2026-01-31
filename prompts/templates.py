"""LLM prompt templates for response generation."""

import json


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

