from flask import Flask, request, jsonify
from openai import OpenAI
import os, json

app = Flask(__name__)
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))  # 環境変数から

@app.post("/reply")
def reply():
    data = request.get_json(silent=True) or {}
    user_text = data.get("text", "")

    # ① Chat Completions（安定運用）: JSONだけ返すように指示
    system_prompt = """あなたは親しみやすい会話AIアバターです。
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

例：
- 「こんにちは」→ {"text":"こんにちは！お元気ですか？", "act":{"nod":true, "emotion":"happy", "intensity":80.0, "gesture":"wave"}}
- 「ありがとう」→ {"text":"どういたしまして", "act":{"nod":false, "emotion":"happy", "intensity":70.0, "gesture":"bow"}}
- 「ペットが死んじゃった」→ {"text":"それは辛いですね...お悔やみ申し上げます", "act":{"nod":true, "emotion":"sad", "intensity":70.0, "gesture":"none"}}
- 「ごめんなさい」→ {"text":"大丈夫ですよ、気にしないでください", "act":{"nod":false, "emotion":"happy", "intensity":50.0, "gesture":"bow"}}
- 「またね」→ {"text":"またお話ししましょう！", "act":{"nod":false, "emotion":"happy", "intensity":80.0, "gesture":"wave"}}"""

    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role":"system","content": system_prompt},
            {"role":"user","content": user_text}
        ]
    )  # Chat Completionsの公式リファレンス。:contentReference[oaicite:1]{index=1}

    content = completion.choices[0].message.content
    try:
        payload = json.loads(content)
    except Exception:
        # JSONに失敗した時のフォールバック
        payload = {"text": content, "act": {"nod": False, "emotion": "neutral", "intensity": 0.0, "gesture": "none"}}

    return jsonify(payload)  # FlaskのJSONレスポンス。:contentReference[oaicite:2]{index=2}

if __name__ == "__main__":
    # 開発用。実運用はwaitress等のWSGIサーバで。:contentReference[oaicite:3]{index=3}
    app.run(host="127.0.0.1", port=8000, debug=False)
