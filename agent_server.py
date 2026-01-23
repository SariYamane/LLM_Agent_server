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
{"text":"応答テキスト", "act":{"nod":true/false, "smile":0.0~100.0}}

【表情・動作のルール】
- nod（うなずき）: 同意・理解・肯定的な返答の時にtrue
- smile（笑顔の強さ）: 0.0（無表情）～100.0（満面の笑み）で指定
  - 挨拶・感謝: 70～90
  - 楽しい話題: 60～80
  - 通常の会話: 30～50
  - 真面目な話題: 0～20
  - 悲しい話題: 0

例：
- 「こんにちは」→ {"text":"こんにちは！お元気ですか？", "act":{"nod":true, "smile":80.0}}
- 「ありがとう」→ {"text":"どういたしまして！", "act":{"nod":true, "smile":70.0}}
- 「天気どう？」→ {"text":"今日は晴れていますね", "act":{"nod":false, "smile":40.0}}"""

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
        payload = {"text": content, "act": {"nod": False, "smile": 0.0}}

    return jsonify(payload)  # FlaskのJSONレスポンス。:contentReference[oaicite:2]{index=2}

if __name__ == "__main__":
    # 開発用。実運用はwaitress等のWSGIサーバで。:contentReference[oaicite:3]{index=3}
    app.run(host="127.0.0.1", port=8000, debug=False)
