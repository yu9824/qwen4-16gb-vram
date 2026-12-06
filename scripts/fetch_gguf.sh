#!/usr/bin/env bash
# Hugging Face から GGUF を curl でダウンロードし、sha256 で壊れていないか確認する。
#
# 使い方: scripts/fetch_gguf.sh <HF のリポジトリ> <リポジトリ内のパス> [<パス> ...]
# 例:     scripts/fetch_gguf.sh unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_XL.gguf
#
# - 保存先は models/gguf/<ファイル名>（gitignore 済み）
# - 中断しても、もう一度実行すれば続きから再開する（curl -C -）
# - 照合に使う sha256 は HF の API（tree）から取得する
set -euo pipefail

repo="$1"; shift
dest_dir="$(cd "$(dirname "$0")/.." && pwd)/models/gguf"
mkdir -p "$dest_dir"

tree_json="$(curl -sSfL "https://huggingface.co/api/models/${repo}/tree/main?recursive=true")"

for path in "$@"; do
  file="$dest_dir/$(basename "$path")"
  expected="$(printf '%s' "$tree_json" | python3 -c '
import json, sys
path = sys.argv[1]
for f in json.load(sys.stdin):
    if f.get("path") == path:
        print(f["lfs"]["oid"])
' "$path")"
  if [ -z "$expected" ]; then
    echo "見つかりません: $repo/$path" >&2; exit 1
  fi

  echo "== $path"
  curl -fL -C - --retry 5 -o "$file" "https://huggingface.co/${repo}/resolve/main/${path}"

  actual="$(sha256sum "$file" | awk '{print $1}')"
  if [ "$actual" = "$expected" ]; then
    echo "sha256 OK: $(basename "$file")"
  else
    echo "sha256 不一致: $(basename "$file") (expected $expected, got $actual)" >&2; exit 1
  fi
done
