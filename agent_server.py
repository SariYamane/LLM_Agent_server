from flask import Flask, request, jsonify
import google.generativeai as genai
import os, json, logging, threading, time

from config import GEMINI_API_KEY, GEMINI_MODEL, MAX_CONVERSATION_HISTORY
from prompts.templates import build_response_prompt
from session.manager import get_history, append_turn
from memory.storage import (
    load_profile, save_profile, ensure_user_dir, list_users, user_exists,
)
from memory.profile import update_profile
from memory.event import extract_and_store_events
from memory.search import search_memories

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
genai.configure(api_key=GEMINI_API_KEY)

FALLBACK_ACT = {"nod": False, "emotion": "neutral", "intensity": 0.0, "gesture": "none"}


def _parse_response(text: str) -> dict:
    """Parse Gemini's JSON response, with fallback."""
    clean = text.strip()
    if clean.startswith("```"):
        clean = clean.split("\n", 1)[1] if "\n" in clean else clean[3:]
    if clean.endswith("```"):
        clean = clean[:-3]
    clean = clean.strip()
    try:
        return json.loads(clean)
    except Exception:
        return {"text": text, "act": FALLBACK_ACT}


@app.post("/reply")
def reply():
    data = request.get_json(silent=True) or {}
    user_text = data.get("text", "")
    user_id = data.get("user_id", "default_user")
    session_id = data.get("session_id", "default_session")

    ensure_user_dir(user_id)

    # 1. Load conversation history
    history = get_history(user_id, session_id)

    # 2. Load user profile
    profile = load_profile(user_id)

    # 3. Search memories (RAG)
    retrieved_events = search_memories(user_id, user_text)

    # 4. Build augmented prompt
    system_prompt = build_response_prompt(profile, retrieved_events)
    messages = [{"role": "user", "parts": [system_prompt + "\n\n以上がシステム指示です。"]}]
    # Add recent conversation history
    for turn in history[-MAX_CONVERSATION_HISTORY:]:
        role = "user" if turn["role"] == "user" else "model"
        messages.append({"role": role, "parts": [turn["content"]]})
    # Add current user message
    messages.append({"role": "user", "parts": [user_text]})

    # 5. Generate response via Gemini
    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(messages)
        raw_text = response.text
    except Exception as e:
        logger.error("Gemini generation failed: %s", e)
        raw_text = '{"text":"すみません、うまく応答できませんでした。","act":{"nod":false,"emotion":"sad","intensity":50.0,"gesture":"bow"}}'

    payload = _parse_response(raw_text)

    # 6. Save conversation turn
    assistant_text = payload.get("text", raw_text)
    append_turn(user_id, session_id, user_text, assistant_text)

    # 7. Post-turn: profile update only (event extraction is done at logout)
    try:
        updated_profile = update_profile(profile, user_text, assistant_text)
        save_profile(user_id, updated_profile)
    except Exception as e:
        logger.warning("Profile update failed: %s", e)

    return jsonify(payload)


GPU_COOLDOWN_SEC = 10


def _background_logout_tasks(user_id: str, session_id: str, history: list):
    """ログアウト後のイベント抽出・埋め込みをバックグラウンドで実行する。"""
    # Unity が GPU を解放するまで待機し、TDR (GPU Timeout) を回避する
    time.sleep(GPU_COOLDOWN_SEC)
    try:
        new_events = extract_and_store_events(user_id, history, 0)
        logger.info("Background event extraction: %d events for %s/%s",
                     len(new_events), user_id, session_id)
    except Exception as e:
        logger.error("Background event extraction failed: %s", e)


@app.post("/logout")
def logout():
    """セッション終了時にイベント抽出+埋め込みをバックグラウンドで開始し、即座に応答する。"""
    data = request.get_json(silent=True) or {}
    user_id = data.get("user_id", "")
    session_id = data.get("session_id", "")

    if not user_id or not session_id:
        return jsonify({"error": "user_id and session_id are required"}), 400

    history = get_history(user_id, session_id)
    if not history:
        return jsonify({"status": "ok", "background": False})

    thread = threading.Thread(
        target=_background_logout_tasks,
        args=(user_id, session_id, history),
        daemon=True,
    )
    thread.start()

    return jsonify({"status": "ok", "background": True})


# --- User management endpoints ---

@app.get("/users")
def get_users():
    """登録済みユーザー一覧を返す（ログイン画面用）。"""
    return jsonify({"users": list_users()})


@app.post("/users")
def create_user():
    """新規ユーザーを作成する。"""
    data = request.get_json(silent=True) or {}
    user_id = data.get("user_id", "").strip()
    name = data.get("name", "").strip()

    if not user_id:
        return jsonify({"error": "user_id is required"}), 400
    if user_exists(user_id):
        return jsonify({"error": "user already exists"}), 409

    ensure_user_dir(user_id)

    # 名前があればプロファイルに初期登録
    if name:
        profile = load_profile(user_id)
        profile["demographic_data"].append(f"Name: {name}")
        save_profile(user_id, profile)

    return jsonify({"user_id": user_id, "created": True}), 201


@app.get("/users/<user_id>/sessions")
def get_user_sessions(user_id):
    """ユーザーのセッション一覧を返す。"""
    import os
    from memory.storage import _session_dir
    sdir = _session_dir(user_id)
    if not os.path.isdir(sdir):
        return jsonify({"sessions": []})
    prefix = f"{user_id}_"
    sessions = [
        f.replace(".json", "").removeprefix(prefix)
        for f in os.listdir(sdir) if f.endswith(".json")
    ]
    return jsonify({"sessions": sessions})


# --- Debug endpoints ---

@app.get("/profile/<user_id>")
def get_profile(user_id):
    return jsonify(load_profile(user_id))


@app.get("/events/<user_id>")
def get_events(user_id):
    from memory.storage import load_events
    return jsonify(load_events(user_id))


if __name__ == "__main__":
    # 開発用。実運用はwaitress等のWSGIサーバで。
    app.run(host="127.0.0.1", port=8000, debug=False)
