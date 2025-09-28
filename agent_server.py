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
    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role":"system","content":"あなたは丁寧な会話AIです。次のJSONだけを返してください。形式: {\"text\":\"...\",\"act\":{\"nod\":true|false,\"smile\":0..1}}"},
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
