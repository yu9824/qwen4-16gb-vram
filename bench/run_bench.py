#!/usr/bin/env python3
"""Ollama のモデルを、コンテキスト長（num_ctx）を変えながら計測する。標準ライブラリのみ。

使い方:
    python3 bench/run_bench.py qwen4-35b-a3b:UD-Q3_K_XL --ctx 4096 32768 65536
    python3 bench/run_bench.py qwen3.8-27b:UD-Q4_K_XL --ctx 32768 --fill 0.8

オプション:
    --ctx         試すコンテキスト長（複数可）。一度に扱えるトークン数で、大きいほど VRAM を使う
    --fill        プロンプトでコンテキストの何割を埋めるか（0〜1）。0 なら短い質問だけを送る。
                  num_ctx を大きくするだけでは「場所を確保した」だけなので、
                  長い文章を実際に読ませたときの速さを見たいときに使う
    --num-predict 1 回に書き出すトークン数の上限。条件を揃えるために固定する
    --repeat      計測の回数（ロード直後の warmup 1 回は別）

1 条件ごとの手順:
    1. モデルをアンロードし、何も載っていない状態の VRAM 使用量（Windows が使っている分）をベースラインとして測る
    2. 短いプロンプトを 1 回送り、モデルのロードと warmup をする
    3. 同じプロンプトを --repeat 回送って測る
    その間、0.2 秒ごとに VRAM・RAM・SSD 読み込み量を記録する

記録する値（results/raw.jsonl に 1 回 1 行で追記し、最後に Markdown の表を表示する）:
    gen_tps       生成速度 [tok/s]。ollama run --verbose の "eval rate"。よく「◯◯ tok/s」と言われる値
    prompt_tps    入力を読む速度 [tok/s]。"prompt eval rate"
    vram_gib      VRAM の実際の使用量。ピーク値 − ベースライン
    gpu_pct       モデル全体のうち GPU に載った割合（ollama ps の表示と同じ）
    rss_anon_gib  Ollama の推論プロセスが RAM にコピーして持っている量
    rss_file_gib  ファイルを mmap して（必要な部分だけ読む方式で）使っていて、いま RAM に載っている量
    ssd_load_gib  ロード中に SSD から読んだ量
    ssd_gen_mib   生成 1 回の間に SSD から読んだ量。0 に近ければ生成中は SSD を使っていない
"""

import argparse
import json
import os
import subprocess
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

HOST = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")
ROOT = Path(__file__).resolve().parent.parent
GIB = 1024**3
MIB = 1024**2

QUESTION = "Explain, step by step, how a hash map handles collisions, and give a short Python example."
FILLER = (ROOT / "bench" / "filler.txt").read_text(encoding="utf-8")


def api(path, payload=None, timeout=3600):
    req = urllib.request.Request(
        HOST + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def vram_used_mib():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    return int(out.split()[0])


def runners():
    """ollama の推論プロセスの {PID: 起動コマンド} を返す。
    v0.40 系では lib/ollama/llama-server、古い版では `ollama runner` が推論を担当する"""
    found = {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            cmd = (p / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        is_llama_server = cmd[0].endswith(b"/lib/ollama/llama-server")
        is_ollama_runner = len(cmd) > 1 and cmd[0].endswith(b"ollama") and cmd[1] == b"runner"
        if is_llama_server or is_ollama_runner:
            found[int(p.name)] = b" ".join(cmd).decode(errors="replace").strip()
    return found


def runner_pids():
    return list(runners())


def server_env():
    """`ollama serve` に設定されている OLLAMA_* / LLAMA_ARG_* 環境変数（設定が効くのはサーバー側）"""
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            cmd = (p / "cmdline").read_bytes().split(b"\0")
            if not (len(cmd) > 1 and cmd[0].endswith(b"ollama") and cmd[1] == b"serve"):
                continue
            items = (p / "environ").read_bytes().split(b"\0")
        except OSError:
            continue
        env = dict(i.decode(errors="replace").split("=", 1) for i in items if b"=" in i)
        return {k: v for k, v in env.items() if k.startswith(("OLLAMA_", "LLAMA_ARG_"))}
    return {}


def proc_mem(pid):
    """(RssAnon, RssFile) [バイト]"""
    vals = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        k, _, v = line.partition(":")
        if k in ("RssAnon", "RssFile"):
            vals[k] = int(v.split()[0]) * 1024
    return vals.get("RssAnon", 0), vals.get("RssFile", 0)


def disk_read_bytes():
    """システム全体で SSD から読んだ累計バイト数（/proc/vmstat の pgpgin は KiB 単位）"""
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, v = line.split()
        if k == "pgpgin":
            return int(v) * 1024
    return 0


class Sampler:
    """0.2 秒ごとに VRAM と推論プロセスの RAM を記録し、ピーク値を持つ"""

    def __init__(self):
        self.peak_vram = 0
        self.peak_anon = 0
        self.peak_file = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak_vram = max(self.peak_vram, vram_used_mib())
            for pid in runner_pids():
                try:
                    anon, file = proc_mem(pid)
                except OSError:
                    continue
                self.peak_anon = max(self.peak_anon, anon)
                self.peak_file = max(self.peak_file, file)
            self._stop.wait(0.2)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def unload_all():
    for m in api("/api/ps").get("models", []):
        api("/api/generate", {"model": m["name"], "keep_alive": 0})
    for _ in range(100):
        if not api("/api/ps").get("models") and not runner_pids():
            return
        time.sleep(0.2)


def build_prompt(ctx, fill):
    if fill <= 0:
        return QUESTION
    # 英文はおおよそ 1 トークン = 4 文字。実際に読んだトークン数は prompt_eval_count に記録される
    target_chars = int(ctx * fill * 4)
    text = (FILLER * (target_chars // len(FILLER) + 1))[:target_chars]
    return text + "\n\n" + QUESTION


def generate(model, prompt, ctx, num_predict):
    return api("/api/generate", {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_ctx": ctx, "num_predict": num_predict, "seed": 42},
    })


def run_condition(model, ctx, fill, num_predict, repeat):
    unload_all()
    time.sleep(1)
    baseline = vram_used_mib()
    prompt = build_prompt(ctx, fill)
    rows = []
    with Sampler() as s:
        d0 = disk_read_bytes()
        warm = generate(model, QUESTION, ctx, 16)  # ロード + warmup
        ssd_load = disk_read_bytes() - d0
        ps = next(m for m in api("/api/ps")["models"] if m["name"] == model)
        runner_cmd = " | ".join(runners().values())  # Ollama が llama.cpp に渡したオプション
        for i in range(repeat):
            d0 = disk_read_bytes()
            r = generate(model, prompt, ctx, num_predict)
            ssd_gen = disk_read_bytes() - d0
            rows.append({
                "time": datetime.now().isoformat(timespec="seconds"),
                "model": model,
                "ollama": api("/api/version")["version"],
                "num_ctx": ctx,
                "fill": fill,
                "run": i + 1,
                "prompt_tokens": r["prompt_eval_count"],
                "gen_tokens": r["eval_count"],
                "prompt_tps": r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9),
                "gen_tps": r["eval_count"] / (r["eval_duration"] / 1e9),
                "load_s": warm["load_duration"] / 1e9,
                "ssd_load_gib": ssd_load / GIB,
                "ssd_gen_mib": ssd_gen / MIB,
                "ollama_size_gib": ps["size"] / GIB,
                "ollama_vram_gib": ps["size_vram"] / GIB,
                "gpu_pct": 100 * ps["size_vram"] / ps["size"],
                "server_env": server_env(),
                "runner_cmd": runner_cmd,
            })
    for row in rows:
        row["vram_baseline_gib"] = baseline / 1024
        row["vram_gib"] = (s.peak_vram - baseline) / 1024
        row["rss_anon_gib"] = s.peak_anon / GIB
        row["rss_file_gib"] = s.peak_file / GIB
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--ctx", type=int, nargs="+", default=[4096])
    ap.add_argument("--fill", type=float, default=0.0)
    ap.add_argument("--num-predict", type=int, default=512)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "results" / "raw.jsonl"))
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["num_ctx", "prompt_tokens", "gen_tps", "prompt_tps", "vram_gib", "gpu_pct",
            "rss_anon_gib", "rss_file_gib", "load_s", "ssd_load_gib", "ssd_gen_mib"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for ctx in args.ctx:
        try:
            rows = run_condition(args.model, ctx, args.fill, args.num_predict, args.repeat)
        except Exception as e:  # ロード失敗（メモリ不足など）も結果として残す
            print(f"| {ctx} | 失敗: {e} |")
            with out.open("a") as f:
                f.write(json.dumps({"model": args.model, "num_ctx": ctx, "fill": args.fill,
                                    "error": str(e)}, ensure_ascii=False) + "\n")
            continue
        with out.open("a") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        for row in rows:
            print("| " + " | ".join(
                f"{row[c]:.1f}" if isinstance(row[c], float) else str(row[c]) for c in cols) + " |")


if __name__ == "__main__":
    main()
