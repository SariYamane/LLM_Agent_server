"""Session and conversation history management."""

from memory.storage import load_session, save_session


def get_or_create_session(user_id: str, session_id: str) -> dict:
    return load_session(user_id, session_id)


def get_history(user_id: str, session_id: str) -> list[dict]:
    session = load_session(user_id, session_id)
    return session.get("history", [])


def append_turn(user_id: str, session_id: str,
                user_text: str, assistant_text: str) -> None:
    session = load_session(user_id, session_id)
    session["history"].append({"role": "user", "content": user_text})
    session["history"].append({"role": "assistant", "content": assistant_text})
    save_session(user_id, session_id, session)
