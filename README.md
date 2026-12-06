# qwen4-16gb-vram

VRAM 16GB（RTX 4060 Ti）で Qwen4-35B-A3B / Qwen3.8-27B を Ollama で動かしたベンチマーク。

Unsloth の GGUF からモデルを作るための Modelfile、ベンチのスクリプト、計測結果を置いている。

## 必要なもの

- Ollama v0.40.21 以降
- Python 3（`bench/run_bench.py` は標準ライブラリだけで動く。`bench/make_figs.py` は matplotlib が必要）
- NVIDIA GPU と `nvidia-smi`、Linux（WSL2 を含む）

## 使い方

GGUF はリポジトリに含めていない。`scripts/fetch_gguf.sh` で Hugging Face から `models/gguf/` に落とす。curl で落として sha256 を照合するスクリプトで、途中で止まっても続きから再開できる。

```sh
scripts/fetch_gguf.sh unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf \
  UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf
scripts/fetch_gguf.sh unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_XL.gguf
```

落としたら、Modelfile からモデルを作る。

```sh
ollama create qwen4-35b-a3b:UD-Q3_K_XL -f models/Modelfile.qwen4-35b-a3b.UD-Q3_K_XL
ollama create qwen3.8-27b:UD-Q4_K_XL -f models/Modelfile.qwen3.8-27b.UD-Q4_K_XL
```

`ollama serve` を起動しておき、ベンチを回す。

```sh
python3 bench/run_bench.py qwen4-35b-a3b:UD-Q3_K_XL --ctx 4096 32768 65536 131072
python3 bench/run_bench.py qwen4-35b-a3b:UD-Q3_K_XL --ctx 32768 --fill 0.8 --repeat 1
```

結果は `results/raw.jsonl` に 1 回 1 行で追記され、0.5 秒ごとの使用率は `results/timeseries/` に CSV で残る。オプションは `--help` で確認できる。グラフは `python bench/make_figs.py` で `results/figs/` に作り直せる。

## ファイル構成

| パス | 中身 |
|---|---|
| `models/Modelfile.*` | `ollama create` に使う Modelfile |
| `scripts/fetch_gguf.sh` | GGUF のダウンロードと sha256 の照合 |
| `bench/run_bench.py` | ベンチ本体 |
| `bench/make_figs.py` | グラフの作成 |
| `results/` | 計測結果 |
| `docs/glossary.md` | 用語と設定の説明 |

## ライセンス

MIT
