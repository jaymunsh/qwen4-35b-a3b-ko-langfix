#!/usr/bin/env python3
"""Draw the README figures from data/*.csv into figures/*.png.

Example:
    python figures/make_figures.py            # reads ./data, writes ./figures
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
VARIANTS = ["original", "full-v2", "ko-only-v2"]
VLABEL = {"original": "원본", "full-v2": "전체 보정 v2 (37성분)", "ko-only-v2": "ko-only v2 (c19)"}
COLOR = {"original": "#257de0", "full-v2": "#f47230", "ko-only-v2": "#00b894"}
CATS = ["ko", "replay-27K", "replay-50K", "code"]
CLABEL = {"ko": "한국어 설명\n(6문제 × 4회)", "replay-27K": "Hermes 재생\n27K 지점 (4회)",
          "replay-50K": "Hermes 재생\n50K 지점 (4회)", "code": "코딩\n(4문제 × 2회)"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": ["Apple SD Gothic Neo", "AppleGothic", "DejaVu Sans"],
    "axes.unicode_minus": False, "font.size": 11, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlelocation": "left", "figure.dpi": 150,
})


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    fig.savefig(out / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out / name)


def fig_hanja(data, out):
    d = {(r["variant"], r["category"]): (int(r["answers_with_hanja"]), int(r["answers"]))
         for r in rows(data / "hanja_counts.csv")}
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x, w = np.arange(len(CATS)), 0.26
    for i, v in enumerate(VARIANTS):
        vals = [d[(v, c)][0] / d[(v, c)][1] * 100 for c in CATS]
        ax.bar(x + (i - 1) * w, vals, w - 0.03, color=COLOR[v], label=VLABEL[v])
        for xi, c in zip(x, CATS):
            k, n = d[(v, c)]
            ax.text(xi + (i - 1) * w, k / n * 100 + 1.5, f"{k}/{n}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(x, [CLABEL[c] for c in CATS])
    ax.set_ylabel("한자 섞인 답 비율 (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("한자(중국어)가 섞인 답 비율 — 재시험, max_tokens 3000")
    ax.legend(frameon=False, loc="upper right")
    save(fig, out, "hanja_rate.png")


def fig_speed(data, out):
    d = defaultdict(list)
    for r in rows(data / "requests.csv"):
        if r["test"] == "retest":
            d[(r["variant"], r["category"])].append(float(r["tok_s"]))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x, w = np.arange(len(CATS)), 0.26
    rng = np.random.default_rng(0)
    for i, v in enumerate(VARIANTS):
        for j, c in enumerate(CATS):
            ys = np.array(d[(v, c)])
            xc = x[j] + (i - 1) * w
            ax.scatter(xc + rng.uniform(-0.06, 0.06, len(ys)), ys, s=18, color=COLOR[v], alpha=0.45,
                       edgecolors="white", linewidths=0.5, zorder=2)
            ax.hlines(ys.mean(), xc - 0.1, xc + 0.1, color=COLOR[v], linewidth=2.5, zorder=3)
            ax.text(xc, 136, f"{ys.mean():.1f}", ha="center", va="center", fontsize=9, color=TEXT)
        ax.scatter([], [], color=COLOR[v], s=30, label=VLABEL[v])
    ax.set_xticks(x, [CLABEL[c] for c in CATS])
    ax.set_ylabel("생성 속도 (tok/s)")
    ax.set_ylim(45, 141)
    ax.text(-0.5, 136, "평균", ha="right", va="center", fontsize=9, color=MUTED)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("버전·작업별 속도 — 점: 요청 1개, 막대: 평균 (Splash 로그, M1 Max, 추측 디코딩)")
    ax.legend(frameon=False, loc="lower left", ncol=3, bbox_to_anchor=(0, -0.32))
    save(fig, out, "speed.png")


def fig_components(data, out):
    rs = rows(data / "components.csv")
    scripts = ["hangul", "cjk", "hiragana", "katakana", "cyrillic", "thai", "arabic", "hebrew",
               "devanagari", "greek", "latin", "other", "none"]
    names = ["한글", "한자", "히라가나", "가타카나", "키릴", "태국", "아랍", "히브리", "데바나가리", "그리스", "라틴", "기타", "문자 없음"]
    m = np.array([[float(r[f"suppressed_frac_{s}"]) for s in scripts] for r in rs])
    cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cfe3f9", "#257de0", "#0b3a75"])
    fig, ax = plt.subplots(figsize=(7.5, 11))
    im = ax.imshow(m, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(scripts)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(rs)), [f"c{int(r['component']):02d}" for r in rs], fontsize=9)
    ax.set_xticks(np.arange(-0.5, len(scripts)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rs)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for label in ax.get_yticklabels():
        if label.get_text() == "c19":
            label.set_fontweight("bold")
            label.set_color(TEXT)
    ax.add_patch(plt.Rectangle((-0.5, 18.5), len(scripts), 1, fill=False, edgecolor="#f47230", linewidth=2))
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("억제되는 토큰 비율 (lora_B < 0)")
    cb.outline.set_visible(False)
    ax.set_title("37성분 × 문자 종류 억제 비율\n흰 칸 = 그 성분이 '안 누르는' 문자 → 성분의 언어", fontsize=12)
    save(fig, out, "components_heatmap.png")


def fig_levels(data, out):
    rs = rows(data / "c19_levels.csv")
    parts = [("cjk", "한자", "#257de0"), ("latin", "라틴", "#f47230"), ("other_scripts", "기타 문자", "#00b894")]
    labels = [f"{float(r['value']):.2f}" for r in rs]
    fig, ax = plt.subplots(figsize=(8, 4))
    left = np.zeros(len(rs))
    for key, name, color in parts:
        v = np.array([int(r[key]) for r in rs])
        ax.barh(labels, v, left=left, color=color, label=name, edgecolor="white", linewidth=1.5, height=0.6)
        left += v
    for i, r in enumerate(rs):
        ax.text(left[i] + 800, i, f"{int(r['tokens']):,}", va="center", fontsize=10, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel("토큰 수")
    ax.set_ylabel("마스크 값 (lora_B[:, 19])")
    ax.set_xlim(0, left.max() * 1.15)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("한국어 성분 c19의 마스크 단계 — 한자는 가장 강하게, 라틴은 약하게\n(한글 토큰 등 33,596개는 0: 손대지 않음)", fontsize=12)
    ax.legend(frameon=False, loc="lower right")
    save(fig, out, "c19_levels.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=ROOT / "figures")
    a = p.parse_args()
    for f in (fig_hanja, fig_speed, fig_components, fig_levels):
        f(a.data, a.out)


if __name__ == "__main__":
    main()
