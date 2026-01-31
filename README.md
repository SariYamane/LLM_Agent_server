# LLM Agent Server

VRアバター向けの長期記憶を持つ会話AIエージェントサーバー。
ユーザーとの会話からプロフィールやイベントを抽出・蓄積し、過去の記憶を活用したパーソナライズド応答を生成する。

## リポジトリ構成

```
LLM_Agent_server/
├── agent_server.py          # メインFlaskサーバー (REST API)
├── config.py                # 設定 (APIキー, モデルパス, 検索パラメータ)
├── requirements.txt         # Python依存パッケージ
│
├── memory/                  # 記憶管理システム
│   ├── storage.py           # JSON/NumPyによるデータ入出力
│   ├── profile.py           # ユーザープロフィール抽出・更新
│   ├── event.py             # 会話からのイベント抽出・埋め込み保存
│   ├── models.py            # 埋め込みモデル・リランカーの遅延ロード
│   └── search.py            # 2段階RAG検索 (密ベクトル検索 + Cross-Encoderリランキング)
│
├── prompts/
│   └── templates.py         # Geminiプロンプト構築 (テキスト + 表情・ジェスチャー)
│
├── session/
│   └── manager.py           # セッション・会話履歴管理
│
├── models/                  # 事前学習済みモデル (gitignore対象)
│   ├── stella_en_400M_v5/   # 文埋め込みモデル (~1.7GB)
│   └── bge-reranker-v2-m3/  # Cross-Encoderリランカー (~0.5GB)
│
└── data/                    # ユーザーデータ (gitignore対象)
    └── users/
        └── <user_id>/
            ├── profile.json
            ├── events.json
            ├── embeddings.npy
            └── sessions/
```

## セットアップ

### 1. PyTorch (GPU版) のインストール

使用するCUDAバージョンに合わせてインストールする。
https://pytorch.org/get-started/locally/ を参照。

```bash
# 例: CUDA 12.6の場合
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

### 2. 依存パッケージのインストール

```bash
pip install -r requirements.txt
pip install huggingface_hub
```

### 3. モデルのダウンロード

```python
from huggingface_hub import snapshot_download

snapshot_download("dunzhang/stella_en_400M_v5", local_dir="models/stella_en_400M_v5")
snapshot_download("BAAI/bge-reranker-v2-m3", local_dir="models/bge-reranker-v2-m3")
```

### 4. 環境変数の設定

`config.py` にGoogle Gemini APIキーを設定する。

### 5. サーバー起動

```bash
python agent_server.py
```

## 使用技術

| 用途 | 技術 |
|------|------|
| LLM | Google Gemini 2.5 Flash / Flash-Lite |
| 文埋め込み | Stella EN 400M v5 |
| リランキング | BGE-Reranker v2-m3 |
| Webフレームワーク | Flask |
| データ保存 | JSON + NumPy |
