import os

# --- LLM ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-2.5-flash"                   # 応答生成用
GEMINI_MODEL_LITE = "gemini-2.5-flash-lite"          # イベント抽出・プロファイル更新用

# --- Embedding / Reranker ---
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
STELLA_MODEL = os.path.join(MODELS_DIR, "stella_en_400M_v5")
RERANKER_MODEL = os.path.join(MODELS_DIR, "bge-reranker-v2-m3")

# --- Retrieval ---
RETRIEVAL_TOP_K = 50   # 一次検索候補数
RERANK_TOP_L = 10      # リランク後の採用数

# --- Session ---
MAX_CONVERSATION_HISTORY = 20  # コンテキストに含める直近ターン数

# --- Storage ---
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# --- Profile categories ---
PROFILE_CATEGORIES = [
    "demographic_data",
    "occupation_education_background",
    "professional_interest_tech",
    "health_lifestyle",
    "hobby_interests_preference",
    "family_relationship",
    "values_religion",
]
