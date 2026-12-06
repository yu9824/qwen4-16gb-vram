#!/usr/bin/env python3
"""Ollama のモデルを、コンテキスト長（num_ctx）を変えながら計測する。標準ライブラリのみ。

使い方:
    python3 bench/run_bench.py qwen4-35b-a3b:UD-Q3_K_XL --ctx 4096 32768 65536
    python3 bench/run_bench.py qwen3.8-27b:UD-Q4_K_XL --ctx 32768 --fill 0.8 --repeat 1

オプション:
    --ctx             試すコンテキスト長（複数可）。一度に扱えるトークン数で、大きいほど VRAM を使う
    --fill            プロンプトでコンテキストの何割を埋めるか（0〜1）。0 なら短い質問だけを送る。
                      num_ctx を大きくするだけでは「場所を確保した」だけなので、
                      長い文章を実際に読ませたときの速さを見たいときに使う
    --num-predict     1 回に書き出すトークン数の上限。条件を揃えるために固定する
    --repeat          計測の回数（ロード直後の warmup 1 回は別）
    --warmup-predict  warmup で書き出すトークン数。極端に遅い条件では小さくすると早く終わる
    --timeout         1 リクエストの制限時間 [秒]

1 条件ごとの手順:
    1. モデルをアンロードし、何も載っていない状態の VRAM 使用量（Windows が使っている分）をベースラインとして測る
    2. 短いプロンプトを 1 回送り、モデルのロードと warmup をする
    3. 同じプロンプトを --repeat 回送って測る。応答はストリーミングで受け取り、
       最初のトークンが届くまでを「prefill（入力を読む段階）」、その後を「decode（書き出す段階）」とする
    その間、0.5 秒ごとに GPU・CPU・SSD・メモリの状態を記録する（results/timeseries/ に CSV で保存）

記録する値（results/raw.jsonl に 1 回 1 行で追記し、最後に Markdown の表を表示する）:
    gen_tps         生成速度 [tok/s]。ollama run --verbose の "eval rate"。よく「◯◯ tok/s」と言われる値
    prompt_tps      入力を読む速度 [tok/s]。"prompt eval rate"
    vram_gib        VRAM の実際の使用量。ピーク値 − ベースライン
    on_gpu_pct      モデル全体のうち GPU に載った割合（ollama ps の表示と同じ）。使用率ではない
    rss_anon_gib    Ollama の推論プロセスが RAM にコピーして持っている量（ピーク）
    rss_file_gib    mmap（必要な部分だけ読む方式）で使っているファイルのうち、RAM に載っている量（ピーク）
    mem_avail_gib   システム全体の RAM の空き（最小値）
    ssd_load_gib    ロード中に SSD から読んだ量
    ssd_run_mib     計測 1 回の間に SSD から読んだ量。0 に近ければ生成中は SSD を使っていない
    {pre,dec}_gpu   prefill / decode 中の GPU 使用率の平均 [%]（GPU が計算でどれだけ忙しいか）
    {pre,dec}_cpu   同、CPU 使用率の平均 [%]（全スレッドの平均。llama.cpp は物理コア数ぶん＝半分のスレッドしか
                    使わないので、張り付いていても 50% 前後にしかならない）
    {pre,dec}_cputop 同、忙しい順に上位 N スレッド（N = llama.cpp が使うスレッド数の目安）の平均 [%]。
                    100% に近ければ、llama.cpp の CPU スレッドが張り付いている
    {pre,dec}_ssd   同、SSD の使用率の平均 [%]（読み書きの処理中だった時間の割合）
    {pre,dec}_mbps  同、SSD からの読み込み速度の平均 [MB/s]

律速の目安: GPU が高い → GPU 律速 / GPU が低く cputop が高い → CPU に回した部分が律速 /
            SSD が高い → SSD から読み直しながら動いている
"""

import argparse
import csv
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

HOST = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama" / "models"))
INTERVAL = 0.5  # サンプリング間隔 [秒]
TOP_N = max(1, (os.cpu_count() or 2) // 2)  # llama.cpp が使うスレッド数（物理コア数 = 論理スレッド数の半分）の目安
GIB = 1024**3
MIB = 1024**2

QUESTION = "Explain, step by step, how a hash map handles collisions, and give a short Python example."
FILLER = (ROOT / "bench" / "filler.txt").read_text(encoding="utf-8")
CHARS_PER_TOKEN = 5  # filler.txt の実測値（約 10.5 万文字で約 2.07 万トークン）


# ---------- Ollama API ----------

def api(path, payload=None, timeout=60):
    req = urllib.request.Request(
        HOST + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def generate(model, prompt, ctx, num_predict, timeout, on_first_token=None):
    """ストリーミングで生成し、最初のトークンが届いたら on_first_token() を呼ぶ。最後のチャンク（統計入り）を返す"""
    req = urllib.request.Request(
        HOST + "/api/generate",
        data=json.dumps({
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": {"num_ctx": ctx, "num_predict": num_predict, "seed": 42},
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    first = True
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            chunk = json.loads(line)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            if first and (chunk.get("response") or chunk.get("thinking")):
                first = False
                if on_first_token:
                    on_first_token()
            if chunk.get("done"):
                return chunk
    raise RuntimeError("stream ended without done")


def unload_all():
    for m in api("/api/ps").get("models", []):
        api("/api/generate", {"model": m["name"], "keep_alive": 0})
    for _ in range(100):
        if not api("/api/ps").get("models") and not runners():
            return
        time.sleep(0.2)


# ---------- プロセス ----------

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


# ---------- システムの状態 ----------

def gpu_stats():
    """(GPU 使用率 [%], VRAM 使用量 [MiB])"""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    util, used = (int(x) for x in out.split(",")[:2])
    return util, used


def cpu_times():
    """CPU 全体と各スレッドの [(busy, total), ...] [jiffies]。先頭が全体。iowait（ディスク待ち）は busy に含めない"""
    out = []
    for line in Path("/proc/stat").read_text().splitlines():
        if not line.startswith("cpu"):
            break
        f = [int(x) for x in line.split()[1:]]
        out.append((sum(f) - f[3] - f[4], sum(f)))
    return out


def cpu_utils(prev, cur):
    """(全体の使用率, 忙しい順に上位 TOP_N スレッドの平均使用率) [%]"""
    util = [100 * (c[0] - p[0]) / max(c[1] - p[1], 1) for p, c in zip(prev, cur)]
    top = sorted(util[1:], reverse=True)[:TOP_N]
    return util[0], sum(top) / len(top)


def model_disk():
    """Ollama のモデル置き場があるディスクの名前（/proc/diskstats 上の名前）"""
    st = os.stat(MODELS_DIR)
    major, minor = os.major(st.st_dev), os.minor(st.st_dev)
    for line in Path("/proc/diskstats").read_text().splitlines():
        f = line.split()
        if int(f[0]) == major and int(f[1]) == minor:
            return f[2]
    raise RuntimeError(f"disk for {MODELS_DIR} not found in /proc/diskstats")


DISK = model_disk()


def disk_stats():
    """(読み込んだ累計バイト数, 処理中だった累計時間 [ms])"""
    for line in Path("/proc/diskstats").read_text().splitlines():
        f = line.split()
        if f[2] == DISK:
            return int(f[5]) * 512, int(f[12])
    raise RuntimeError(f"{DISK} not found")


def mem_available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0


def proc_mem(pid):
    """(RssAnon, RssFile) [バイト]"""
    vals = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        k, _, v = line.partition(":")
        if k in ("RssAnon", "RssFile"):
            vals[k] = int(v.split()[0]) * 1024
    return vals.get("RssAnon", 0), vals.get("RssFile", 0)


class Sampler:
    """INTERVAL 秒ごとに状態を記録する。self.phase に今の段階（load / prefill1 / decode1 ...）を入れておく"""

    FIELDS = ["t", "phase", "gpu_util", "vram_mib", "cpu_util", "cpu_top", "ssd_util", "ssd_read_mbps",
              "mem_avail_gib", "rss_anon_gib", "rss_file_gib"]

    def __init__(self):
        self.phase = "idle"
        self.rows = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        t0 = time.monotonic()
        prev_t, prev_cpu, prev_disk = t0, cpu_times(), disk_stats()
        while not self._stop.wait(INTERVAL):
            now = time.monotonic()
            cpu, disk = cpu_times(), disk_stats()
            gpu_util, vram = gpu_stats()
            anon = file = 0
            for pid in runners():
                try:
                    a, f = proc_mem(pid)
                except OSError:
                    continue
                anon, file = anon + a, file + f
            dt = now - prev_t
            cpu_all, cpu_top = cpu_utils(prev_cpu, cpu)
            self.rows.append({
                "t": round(now - t0, 2),
                "phase": self.phase,
                "gpu_util": gpu_util,
                "vram_mib": vram,
                "cpu_util": round(cpu_all, 1),
                "cpu_top": round(cpu_top, 1),
                "ssd_util": round(min(100.0, 100 * (disk[1] - prev_disk[1]) / (dt * 1000)), 1),
                "ssd_read_mbps": round((disk[0] - prev_disk[0]) / 1e6 / dt, 1),
                "mem_avail_gib": round(mem_available() / GIB, 2),
                "rss_anon_gib": round(anon / GIB, 2),
                "rss_file_gib": round(file / GIB, 2),
            })
            prev_t, prev_cpu, prev_disk = now, cpu, disk

    def mean(self, phase, field):
        vals = [r[field] for r in self.rows if r["phase"] == phase]
        return sum(vals) / len(vals) if vals else None

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            w.writeheader()
            w.writerows(self.rows)


# ---------- 計測 ----------

def build_prompt(ctx, fill):
    if fill <= 0:
        return QUESTION
    target_chars = int(ctx * fill * CHARS_PER_TOKEN)
    text = (FILLER * (target_chars // len(FILLER) + 1))[:target_chars]
    return text + "\n\n" + QUESTION


def run_condition(model, ctx, args):
    unload_all()
    time.sleep(1)
    baseline = gpu_stats()[1]
    prompt = build_prompt(ctx, args.fill)
    rows = []

    def set_phase(name):
        s.phase = name

    with Sampler() as s:
        try:
            s.phase = "load"
            d0 = disk_stats()[0]
            warm = generate(model, QUESTION, ctx, args.warmup_predict, args.timeout)
            ssd_load = disk_stats()[0] - d0
            ps = next(m for m in api("/api/ps")["models"] if m["name"] == model)
            runner_cmd = " | ".join(runners().values())  # Ollama が llama.cpp に渡したオプション
            for i in range(1, args.repeat + 1):
                s.phase = f"prefill{i}"
                d0 = disk_stats()[0]
                r = generate(model, prompt, ctx, args.num_predict, args.timeout,
                             on_first_token=lambda i=i: set_phase(f"decode{i}"))
                ssd_run = disk_stats()[0] - d0
                s.phase = "idle"
                rows.append({
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "model": model,
                    "ollama": api("/api/version")["version"],
                    "num_ctx": ctx,
                    "fill": args.fill,
                    "run": i,
                    "prompt_tokens": r["prompt_eval_count"],
                    "gen_tokens": r["eval_count"],
                    "prompt_tps": r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9),
                    "gen_tps": r["eval_count"] / (r["eval_duration"] / 1e9),
                    "load_s": warm["load_duration"] / 1e9,
                    "ssd_load_gib": ssd_load / GIB,
                    "ssd_run_mib": ssd_run / MIB,
                    "ollama_size_gib": ps["size"] / GIB,
                    "ollama_vram_gib": ps["size_vram"] / GIB,
                    "on_gpu_pct": 100 * ps["size_vram"] / ps["size"],
                    **{f"{p[:3]}_{k}": s.mean(f"{p}{i}", f) for p in ("prefill", "decode")
                       for k, f in (("gpu", "gpu_util"), ("cpu", "cpu_util"),
                                    ("cputop", "cpu_top"), ("ssd", "ssd_util"),
                                    ("mbps", "ssd_read_mbps"))},
                    "server_env": server_env(),
                    "runner_cmd": runner_cmd,
                    "disk": DISK,
                })
        finally:
            name = re.sub(r"[^A-Za-z0-9._-]", "_", model)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            s.save(ROOT / "results" / "timeseries" / f"{stamp}_{name}_ctx{ctx}_fill{args.fill}.csv")

    for row in rows:
        row["vram_baseline_gib"] = baseline / 1024
        row["vram_gib"] = (max(r["vram_mib"] for r in s.rows) - baseline) / 1024
        row["rss_anon_gib"] = max(r["rss_anon_gib"] for r in s.rows)
        row["rss_file_gib"] = max(r["rss_file_gib"] for r in s.rows)
        row["mem_avail_gib"] = min(r["mem_avail_gib"] for r in s.rows)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--ctx", type=int, nargs="+", default=[4096])
    ap.add_argument("--fill", type=float, default=0.0)
    ap.add_argument("--num-predict", type=int, default=512)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--warmup-predict", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--out", default=str(ROOT / "results" / "raw.jsonl"))
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["num_ctx", "prompt_tokens", "gen_tps", "prompt_tps", "vram_gib", "on_gpu_pct",
            "rss_file_gib", "mem_avail_gib", "ssd_run_mib",
            "dec_gpu", "dec_cpu", "dec_cputop", "dec_ssd", "dec_mbps", "pre_gpu", "pre_cputop"]
    fmt = lambda v: "-" if v is None else f"{v:.1f}" if isinstance(v, float) else str(v)
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for ctx in args.ctx:
        try:
            rows = run_condition(args.model, ctx, args)
        except Exception as e:  # ロード失敗（メモリ不足など）や時間切れも結果として残す
            print(f"| {ctx} | 失敗: {e} |")
            with out.open("a") as f:
                f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"),
                                    "model": args.model, "num_ctx": ctx, "fill": args.fill,
                                    "error": str(e)}, ensure_ascii=False) + "\n")
            continue
        with out.open("a") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        for row in rows:
            print("| " + " | ".join(fmt(row[c]) for c in cols) + " |")


if __name__ == "__main__":
    main()
