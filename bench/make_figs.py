"""results/ の計測結果からグラフを作る（matplotlib が必要）。

    python bench/make_figs.py    # results/figs/*.png に出力
"""

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# 日本語フォント（Noto Sans CJK）。無い環境では文字化けするので、パスを適宜変える
CJK_FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if CJK_FONT.exists():
    font_manager.fontManager.addfont(str(CJK_FONT))

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw.jsonl"
TS = ROOT / "results" / "timeseries"
OUT = ROOT / "results" / "figs"
OUT.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK JP",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#999999",
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)
TEXT2 = "#666666"
C_GPU, C_CPU, C_SSD = "#257de0", "#f47230", "#00b894"  # 指標の色
C_Q4, C_Q38 = "#257de0", "#f47230"  # モデルの色

Q4 = "qwen4-35b-a3b:UD-Q3_K_XL"
Q38 = "qwen3.8-27b:UD-Q4_K_XL"
LABEL = {Q4: "Qwen4-35B-A3B (UD-Q3_K_XL)", Q38: "Qwen3.8-27B (UD-Q4_K_XL)"}


def load_raw():
    groups = defaultdict(list)
    for line in RAW.read_text().splitlines():
        r = json.loads(line)
        if r.get("gen_tps") is None:
            continue
        groups[(r["model"], r["num_ctx"], r["fill"])].append(r)
    out = {}
    for k, rows in groups.items():
        def m(f):
            v = [r[f] for r in rows if r.get(f) is not None]
            return statistics.mean(v) if v else None
        out[k] = {
            "gen_tps": statistics.median(r["gen_tps"] for r in rows),
            "gpu": m("dec_gpu"),
            "cputop": m("dec_cputop"),
            "ssd": m("dec_ssd"),
        }
    return out


def load_ts(model_slug, ctx, fill):
    f = next(TS.glob(f"*_{model_slug}_ctx{ctx}_fill{fill}.csv"))
    with f.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            if k != "phase":
                r[k] = float(v) if v not in ("", "None") else None
    return rows


def ctx_label(c):
    return f"{c // 1024}k"


# 図 1: num_ctx と生成速度
def fig_tps(raw):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for model, color in ((Q4, C_Q4), (Q38, C_Q38)):
        pts = sorted((c, v["gen_tps"]) for (m, c, f), v in raw.items() if m == model and f == 0.0)
        xs = [ctx_label(c) for c, _ in pts]
        ys = [y for _, y in pts]
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=7, label=LABEL[model])
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=10, color="#191919")
    ax.set_xlabel("num_ctx（コンテキスト長）")
    ax.set_ylabel("生成速度 [tok/s]")
    ax.set_ylim(0, 52)
    ax.legend(loc="center right")
    fig.savefig(OUT / "fig_tps_vs_ctx.png")
    plt.close(fig)


# 図 2: 条件ごとの使用率（生成中の平均）
def fig_util(raw):
    conds = [
        (Q4, 4096, 0.0, "Qwen4  4k"),
        (Q4, 32768, 0.0, "Qwen4  32k"),
        (Q4, 65536, 0.0, "Qwen4  64k"),
        (Q4, 131072, 0.0, "Qwen4  128k"),
        (Q4, 32768, 0.8, "Qwen4  32k+長文"),
        (Q38, 4096, 0.0, "Qwen3.8  4k"),
        (Q38, 65536, 0.0, "Qwen3.8  64k"),
        (Q38, 131072, 0.0, "Qwen3.8  128k"),
        (Q38, 32768, 0.8, "Qwen3.8  32k+長文"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    h = 0.26
    for i, (m, c, f, name) in enumerate(conds):
        v = raw[(m, c, f)]
        y = len(conds) - 1 - i
        for j, (key, color, lab) in enumerate(
            (("gpu", C_GPU, "GPU 使用率"), ("cputop", C_CPU, "CPU 使用率（上位 8 スレッド）"), ("ssd", C_SSD, "SSD 使用率"))
        ):
            ax.barh(y + (1 - j) * h, v[key], height=h - 0.03, color=color, label=lab if i == 0 else None)
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels([c[3] for c in reversed(conds)])
    ax.set_xlim(0, 100)
    ax.set_xlabel("生成中の平均 [%]")
    ax.axhline(3.5, color="#999999", lw=0.8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.savefig(OUT / "fig_util_by_condition.png")
    plt.close(fig)


def shade_phases(ax, rows):
    """decode 区間に薄い帯を付け、load 区間の終わりに線を引く。"""
    start = None
    prev = None
    for r in rows:
        is_dec = r["phase"].startswith("decode")
        if is_dec and start is None:
            start = r["t"]
        if not is_dec and start is not None:
            ax.axvspan(start, prev, color="#f0f0f0", lw=0, zorder=0)
            start = None
        prev = r["t"]
    if start is not None:
        ax.axvspan(start, prev, color="#f0f0f0", lw=0, zorder=0)
    load_end = max(r["t"] for r in rows if r["phase"] == "load")
    ax.axvline(load_end, color="#999999", lw=0.8, ls="--")
    return load_end


# 図 3: 4k での時系列（Qwen4 と Qwen3.8 を上下に）
def fig_ts_4k():
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.4), sharey=True)
    for ax, (slug, title) in zip(
        axes,
        (("qwen4-35b-a3b_UD-Q3_K_XL", "Qwen4-35B-A3B（num_ctx 4k、512 トークン × 3 回）"),
         ("qwen3.8-27b_UD-Q4_K_XL", "Qwen3.8-27B（num_ctx 4k、128 トークン × 1 回）")),
    ):
        rows = load_ts(slug, 4096, 0.0)
        load_end = shade_phases(ax, rows)
        t = [r["t"] for r in rows]
        ax.plot(t, [r["gpu_util"] for r in rows], color=C_GPU, lw=2, label="GPU 使用率")
        ax.plot(t, [r["cpu_top"] for r in rows], color=C_CPU, lw=2, label="CPU 使用率（上位 8）")
        ax.plot(t, [r["ssd_util"] for r in rows], color=C_SSD, lw=2, label="SSD 使用率")
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_ylim(0, 118)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("[%]")
        ax.text(load_end / 2, 116, "ロード", ha="center", va="top", fontsize=9, color=TEXT2)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.14), ncol=3, fontsize=10)
    axes[1].set_xlabel("経過時間 [秒]（灰色の帯 = 生成中）")
    fig.tight_layout()
    fig.savefig(OUT / "fig_timeseries_4k.png")
    plt.close(fig)


# 図 4: Qwen3.8 の 128k（SSD 律速）
def fig_ts_q38_128k():
    rows = load_ts("qwen3.8-27b_UD-Q4_K_XL", 131072, 0.0)
    t = [r["t"] for r in rows]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.0), sharex=True, height_ratios=[3, 2])
    ax = axes[0]
    shade_phases(ax, rows)
    ax.plot(t, [r["gpu_util"] for r in rows], color=C_GPU, lw=1.5, label="GPU 使用率")
    ax.plot(t, [r["cpu_top"] for r in rows], color=C_CPU, lw=1.5, label="CPU 使用率（上位 8）")
    ax.plot(t, [r["ssd_util"] for r in rows], color=C_SSD, lw=1.5, label="SSD 使用率")
    ax.set_ylim(0, 105)
    ax.set_ylabel("[%]")
    ax.set_title("Qwen3.8-27B（num_ctx 128k、16 トークン生成）", fontsize=11, loc="left")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.1), ncol=3, fontsize=10)
    ax = axes[1]
    shade_phases(ax, rows)
    ax.plot(t, [r["ssd_read_mbps"] for r in rows], color=C_SSD, lw=1.5)
    ax.set_ylabel("SSD 読み込み [MB/s]")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("経過時間 [秒]（灰色の帯 = 生成中）")
    fig.tight_layout()
    fig.savefig(OUT / "fig_timeseries_q38_128k.png")
    plt.close(fig)


if __name__ == "__main__":
    raw = load_raw()
    fig_tps(raw)
    fig_util(raw)
    fig_ts_4k()
    fig_ts_q38_128k()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
