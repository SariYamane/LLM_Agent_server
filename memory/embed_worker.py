"""別プロセスでイベントのembeddingを実行するワーカースクリプト。

新しいCUDAコンテキストで起動するため、Unity終了後のGPU状態破損の影響を受けない。
CUDAエラー時はGPU回復を待ってexponential backoffでリトライする。

Usage:
    python -m memory.embed_worker <user_id>
"""

import sys
import time
import logging

import torch
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_RETRIES = 3
INITIAL_DELAY = 10  # seconds


def main():
    user_id = sys.argv[1]

    from memory.storage import load_events, load_embeddings, save_embeddings
    from memory.models import encode_texts

    events = load_events(user_id)
    old_embs = load_embeddings(user_id)

    # 未embeddingのイベントだけ処理する
    already_embedded = 0 if old_embs is None else old_embs.shape[0]
    new_events = events[already_embedded:]

    if not new_events:
        logger.info("No new events to embed for user %s", user_id)
        return

    search_texts = [ev.get("search_text", "") for ev in new_events]
    logger.info("Embedding %d texts for user %s", len(search_texts), user_id)

    delay = INITIAL_DELAY
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            new_embs = encode_texts(search_texts)
            break
        except (torch.cuda.CudaError, RuntimeError) as e:
            if attempt < MAX_RETRIES:
                print(
                    f"[embed_worker] CUDA error (attempt {attempt}/{MAX_RETRIES}), "
                    f"retrying in {delay}s: {e}"
                )
                torch.cuda.empty_cache()
                time.sleep(delay)
                delay *= 2
            else:
                print(
                    f"[embed_worker] Embedding FAILED after {MAX_RETRIES} attempts "
                    f"for user {user_id}: {e}"
                )
                sys.exit(1)

    if old_embs is not None:
        combined = np.vstack([old_embs, new_embs])
    else:
        combined = new_embs
    save_embeddings(user_id, combined)

    print(f"[embed_worker] Embedding complete: {len(search_texts)} texts for user {user_id}")


if __name__ == "__main__":
    main()
