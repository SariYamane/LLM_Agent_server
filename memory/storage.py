"""JSON / numpy ファイル I/O for profiles, events, embeddings, sessions."""

import json
import os
import tempfile

import numpy as np

from config import DATA_DIR, PROFILE_CATEGORIES


def _user_dir(user_id: str) -> str:
    return os.path.join(DATA_DIR, "users", user_id)


def _session_dir(user_id: str) -> str:
    return os.path.join(_user_dir(user_id), "sessions")


def ensure_user_dir(user_id: str) -> None:
    os.makedirs(_session_dir(user_id), exist_ok=True)


def list_users() -> list[str]:
    """Return a list of existing user IDs."""
    users_dir = os.path.join(DATA_DIR, "users")
    if not os.path.isdir(users_dir):
        return []
    return [
        name for name in os.listdir(users_dir)
        if os.path.isdir(os.path.join(users_dir, name))
    ]


def user_exists(user_id: str) -> bool:
    return os.path.isdir(_user_dir(user_id))


# ---------- atomic write helper ----------

def _atomic_write_json(path: str, data) -> None:
    """Write JSON atomically via temp file + rename."""
    dir_name = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        # Windows: remove target first (os.rename fails if exists)
        if os.path.exists(path):
            os.replace(tmp, path)
        else:
            os.rename(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


# ---------- Profile ----------

def _empty_profile() -> dict:
    return {cat: [] for cat in PROFILE_CATEGORIES}


def load_profile(user_id: str) -> dict:
    path = os.path.join(_user_dir(user_id), "profile.json")
    if not os.path.exists(path):
        return _empty_profile()
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_profile(user_id: str, profile: dict) -> None:
    ensure_user_dir(user_id)
    path = os.path.join(_user_dir(user_id), "profile.json")
    _atomic_write_json(path, profile)


# ---------- Events ----------

def load_events(user_id: str) -> list[dict]:
    path = os.path.join(_user_dir(user_id), "events.json")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_events(user_id: str, events: list[dict]) -> None:
    ensure_user_dir(user_id)
    path = os.path.join(_user_dir(user_id), "events.json")
    _atomic_write_json(path, events)


# ---------- Embeddings ----------

def load_embeddings(user_id: str) -> np.ndarray | None:
    path = os.path.join(_user_dir(user_id), "embeddings.npy")
    if not os.path.exists(path):
        return None
    return np.load(path)


def save_embeddings(user_id: str, embeddings: np.ndarray) -> None:
    ensure_user_dir(user_id)
    path = os.path.join(_user_dir(user_id), "embeddings.npy")
    np.save(path, embeddings)


# ---------- Session ----------

def load_session(user_id: str, session_id: str) -> dict:
    path = os.path.join(_session_dir(user_id), f"{user_id}_{session_id}.json")
    if not os.path.exists(path):
        return {
            "session_id": session_id,
            "user_id": user_id,
            "history": [],
        }
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_session(user_id: str, session_id: str, session_data: dict) -> None:
    ensure_user_dir(user_id)
    path = os.path.join(_session_dir(user_id), f"{user_id}_{session_id}.json")
    _atomic_write_json(path, session_data)
