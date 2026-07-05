#!/usr/bin/env python3
"""
Plot Factor Improvement — 将改善检测结果可视化

生成:
  1. 改善得分柱状图 (Top改善 vs Top衰减)
  2. 关键因子的IC时间序列趋势 (动量vs低波对比)
  3. 因子族改善热力图

用法:
  python factor/plot_improvement.py                             # 从latest_report.json读取
  python factor/plot_improvement.py --from-report <json-path>
"""

import json
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import warnings
warnings.filterwarnings("ignore")

# ── 路径 ──
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
REPORT_PATH = ROOT / "output" / "daily_improvement" / "latest_report.json"
OUT_DIR = ROOT / "output" / "daily_improvement"


# ── 颜色 ──
STATUS_COLORS = {
    "STRONG_UP": "#2ecc71",
    "IMPROVING": "#3498db",
    "RECOVERING": "#9b59b6",
    "STABLE": "#95a5a6",
    "WEAKENING": "#f39c12",
    "WEAK": "#e74c3c",
}

STATUS_LABELS = {
    "STRONG_UP": "🟢 STRONG_UP",
    "IMPROVING": "🔵 IMPROVING",
    "RECOVERING": "🟣 RECOVERING",
    "STABLE": "⚪ STABLE",
    "WEAKENING": "🟡 WEAKENING",
    "WEAK": "🔴 WEAK",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "figure.dpi": 150,
})


def plot_improvement_bars(report, out_dir: Path):
    """改善得分柱状图: Top改善 + Top衰减"""
    top_imp = report["top_improving"]
    top_dec = report["top_decaying"]

    # Combine improving + decaying for a single figure
    n_show = min(10, len(top_imp), len(top_dec))
    improving = top_imp[:n_show]
    decaying = top_dec[:n_show]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 8), gridspec_kw={"width_ratios": [1, 1]})

    # ── Left: Top Improving ──
    names_imp = [f["cn_name"][:10] for f in reversed(improving)]
    scores_imp = [f["improvement_score"] for f in reversed(improving)]
    colors_imp = [STATUS_COLORS.get(f["status"], "#95a5a6") for f in reversed(improving)]

    bars1 = ax1.barh(range(len(names_imp)), scores_imp, color=colors_imp, height=0.7)
    ax1.set_yticks(range(len(names_imp)))
    ax1.set_yticklabels(names_imp, fontsize=10)
    ax1.set_xlim(0, 105)
    ax1.set_xlabel("Improvement Score", fontsize=11)
    ax1.set_title("🟢 Top Improving Factors", fontsize=13, fontweight="bold", color="#2ecc71")

    for i, (bar, score) in enumerate(zip(bars1, scores_imp)):
        ax1.text(score + 1, bar.get_y() + bar.get_height() / 2,
                 f"{score:.0f}", va="center", fontsize=9)

    ax1.axvline(x=60, color="#2ecc71", linestyle="--", alpha=0.4, linewidth=0.8)
    ax1.axvline(x=40, color="#e74c3c", linestyle="--", alpha=0.4, linewidth=0.8)

    # ── Right: Top Decaying ──
    names_dec = [f["cn_name"][:10] for f in reversed(decaying)]
    scores_dec = [f["improvement_score"] for f in reversed(decaying)]
    colors_dec = [STATUS_COLORS.get(f["status"], "#95a5a6") for f in reversed(decaying)]

    bars2 = ax2.barh(range(len(names_dec)), scores_dec, color=colors_dec, height=0.7)
    ax2.set_yticks(range(len(names_dec)))
    ax2.set_yticklabels(names_dec, fontsize=10)
    ax2.set_xlim(0, 105)
    ax2.set_xlabel("Improvement Score", fontsize=11)
    ax2.set_title("🔴 Top Decaying Factors", fontsize=13, fontweight="bold", color="#e74c3c")

    for i, (bar, score) in enumerate(zip(bars2, scores_dec)):
        ax2.text(score + 1, bar.get_y() + bar.get_height() / 2,
                 f"{score:.0f}", va="center", fontsize=9)

    ax2.axvline(x=60, color="#2ecc71", linestyle="--", alpha=0.4, linewidth=0.8)
    ax2.axvline(x=40, color="#e74c3c", linestyle="--", alpha=0.4, linewidth=0.8)

    # ── Legend ──
    patches = [mpatches.Patch(color=c, label=l) for l, c in STATUS_COLORS.items()]
    fig.legend(handles=patches, loc="lower center", ncol=6, fontsize=8,
               bbox_to_anchor=(0.5, 0.0))

    fig.suptitle(f"Factor Improvement Detection — {report['report_date']}",
                 fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.06, 1, 0.95])
    fig.savefig(out_dir / "improvement_bars.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  [图] 改善柱状图: {out_dir / 'improvement_bars.png'}")


def plot_family_heatmap(report, out_dir: Path):
    """因子族改善热力图"""
    fam_stats = report.get("family_stats", {})
    if not fam_stats:
        return

    families = sorted(fam_stats.keys())
    n = len(families)
    if n == 0:
        return

    metrics = ["avg_score", "improving", "weakening", "recovering"]

    data = np.zeros((n, len(metrics)))
    for i, fam in enumerate(families):
        fs = fam_stats[fam]
        data[i, 0] = fs["avg_score"]
        data[i, 1] = fs["improving"]
        data[i, 2] = fs["weakening"]
        data[i, 3] = fs["recovering"]

    fig, ax = plt.subplots(figsize=(10, max(5, n * 0.45)))

    im = ax.imshow(data, cmap="RdYlGn", aspect="auto", vmin=0, vmax=max(10, data.max()))

    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(["Avg Score", "Improving", "Weakening", "Recovering"], fontsize=10)
    ax.set_yticks(range(n))
    ax.set_yticklabels(families, fontsize=10)

    for i in range(n):
        for j in range(len(metrics)):
            val = data[i, j]
            color = "white" if val > 5 else "black"
            ax.text(j, i, f"{val:.1f}" if j == 0 else f"{int(val)}",
                    ha="center", va="center", fontsize=9, color=color)

    ax.set_title(f"Factor Family Improvement — {report['report_date']}",
                 fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    fig.savefig(out_dir / "family_heatmap.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  [图] 因子族热力图: {out_dir / 'family_heatmap.png'}")


def plot_status_distribution(report, out_dir: Path):
    """因子状态分布饼图"""
    all_factors = report.get("all_factors", {})
    if not all_factors:
        return

    status_counts = {}
    for name, r in all_factors.items():
        st = r["improvement_status"]
        status_counts[st] = status_counts.get(st, 0) + 1

    labels = [STATUS_LABELS.get(s, s) for s in ["STRONG_UP", "IMPROVING", "RECOVERING",
                                                  "STABLE", "WEAKENING", "WEAK"]]
    sizes = [status_counts.get(s, 0) for s in ["STRONG_UP", "IMPROVING", "RECOVERING",
                                                "STABLE", "WEAKENING", "WEAK"]]
    colors = [STATUS_COLORS.get(s, "#95a5a6") for s in ["STRONG_UP", "IMPROVING", "RECOVERING",
                                                         "STABLE", "WEAKENING", "WEAK"]]

    fig, ax = plt.subplots(figsize=(8, 6))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors, autopct="%1.1f%%",
        startangle=90, pctdistance=0.85,
        textprops={"fontsize": 9},
    )

    centre_circle = plt.Circle((0, 0), 0.70, fc="white")
    fig.gca().add_artist(centre_circle)

    ax.set_title(f"Factor Status Distribution — {report['report_date']}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "status_distribution.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  [图] 状态分布: {out_dir / 'status_distribution.png'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-report", default=str(REPORT_PATH))
    parser.add_argument("--output", default=str(OUT_DIR))
    args = parser.parse_args()

    report_path = Path(args.from_report)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not report_path.exists():
        print(f"[错误] 报告不存在: {report_path}")
        print(f"  请先运行: python factor/daily_improvement_detector.py")
        return

    print(f"[加载] {report_path}")
    with open(report_path) as f:
        report = json.load(f)

    print(f"[生成] 可视化图表...")
    plot_improvement_bars(report, out_dir)
    plot_family_heatmap(report, out_dir)
    plot_status_distribution(report, out_dir)
    print(f"[完成] 图表已保存至 {out_dir}")


if __name__ == "__main__":
    main()
