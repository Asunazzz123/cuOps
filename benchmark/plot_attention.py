"""Render the README figures from attention_profile.py output (stdlib only)."""

import argparse
import csv
import math
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median


# Match the entire shape, including head layout, capacity and mask.
CASES = [
    ("Prefill 128", "B=1 S=128 L=128 H=16 KV=4 D=64 capacity=128 causal=1"),
    ("Prefill 256", "B=1 S=256 L=256 H=8 KV=2 D=128 capacity=256 causal=1"),
    ("Decode 2048", "B=1 S=1 L=2048 H=32 KV=8 D=128 capacity=2048 causal=1"),
    ("Decode 4096", "B=8 S=1 L=4096 H=16 KV=4 D=128 capacity=4096 causal=1"),
]
LABELS = {
    "materialized": "Materialized", "online": "Online",
    "baseline": "Baseline", "thread_tile": "Thread tile",
    "cublas": "cuBLAS 分步", "custom_gemm": "Custom 分步",
    "cublas_fused": "cuBLAS 融合", "custom_fused": "Custom 融合",
}
INK, MUTED, GRID = "#15273f", "#486078", "#dce4eb"
TEAL, BLUE, SLATE = "#00786c", "#245bc3", "#65778c"
COLORS = {"QK": BLUE, "Mask": "#945815", "Softmax": "#7752aa",
          "Cast": "#ae477d", "融合 Softmax": "#6635be", "PV": TEAL,
          "归约": "#c53f2f", "Online": SLATE}
KERNELS = {"scores_kernel": "QK", "weighted_sum_kernel": "PV",
           "causal_mask_kernel": "Mask", "softmax_kernel": "Softmax",
           "masked_softmax_half": "融合 Softmax", "cast_probs_kernel": "Cast",
           "finish_pv": "归约", "online_kernel": "Online"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class Figure:
    def __init__(self, title, subtitle, height):
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}" '
            f'viewBox="0 0 1120 {height}" role="img">',
            f'<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>',
            '<style>text{font-family:Arial,"Microsoft YaHei","Noto Sans CJK SC",sans-serif;'
            'font-variant-numeric:tabular-nums}</style>',
        ]
        self.rect(0, 0, 1120, height, "#f3f6fa")
        self.text(28, 42, title, 26, INK, bold=True)
        self.text(28, 72, subtitle, 16, MUTED)

    def text(self, x, y, value, size=16, color=INK, anchor="start", bold=False):
        self.svg.append(f'<text x="{x:.2f}" y="{y}" font-size="{size}" fill="{color}" '
                        f'text-anchor="{anchor}" font-weight="{700 if bold else 400}">'
                        f'{escape(str(value))}</text>')

    def rect(self, x, y, w, h, color, radius=0):
        self.svg.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" '
                        f'rx="{radius}" fill="{color}"/>')

    def save(self, path):
        path.write_text("\n".join(self.svg + ["</svg>", ""]), encoding="utf-8")


def latency(summary, out):
    results = {(r["shape"], r["variant"]): r for r in read(summary)
               if r["op"] == "attention"}
    rows = [results[s, v] for _, s in CASES for v in LABELS]
    runs, = {int(r["runs"]) for r in rows}
    fig = Figure("Attention 端到端耗时", f"CUDA Event   /   {runs} 轮独立运行   ·   单位 μs，越短越好"
                 "   ·   每个面板独立刻度", 834)
    fig.rect(755, 36, 66, 10, BLUE, 2)
    fig.rect(798, 39, 44, 3, INK)
    for p in [798, 842]:
        fig.rect(p, 34, 2, 13, INK)
    fig.text(856, 47, "条形为中位数，细线为轮间范围", 15)
    for i, (title, shape) in enumerate(CASES):
        x, y = 20 + i % 2 * 548, 96 + i // 2 * 368
        fig.rect(x, y, 532, 352, "#ffffff", 12)
        fig.text(x+18, y+32, title, 21, bold=True)
        fig.text(x+512, y+31, shape.split(" capacity")[0].replace("=", ""), 14, MUTED, "end")
        max_us = max(float(results[shape, v]["max_run_us"]) for v in LABELS)
        unit = 10 ** math.floor(math.log10(max_us / 4)) / 4
        step = math.ceil(max_us / (4 * unit)) * unit
        scale = 287 / (4 * step)
        for j in range(5):
            pos = x + 147 + j * 287 / 4
            fig.rect(pos, y+52, 1, 260, GRID)
            fig.text(pos, y+334, f"{j*step:g}", 14, MUTED, "middle")
        for j, v in enumerate(LABELS):
            r = results[shape, v]
            lo, t, hi = [float(r[k]) for k in ("min_run_us", "median_us", "max_run_us")]
            fill = TEAL if v.startswith("custom") else BLUE if v.startswith("cublas") else SLATE
            cy = y + 65 + 33*j
            fig.text(x+18, cy+5, LABELS[v], 16, fill, bold=v.endswith("fused"))
            fig.rect(x+147, cy-7, t*scale, 14, fill, 2)
            left, right = x+147+lo*scale, x+147+hi*scale
            fig.rect(left, cy-1, right-left, 2, INK)
            fig.rect(left, cy-1, (t-lo)*scale, 2, "#ffffff")
            for p in (left, right):
                fig.rect(p-1, cy-5, 2, 10, INK)
            fig.text(x+513, cy+5, f"{t:.2f}", 16, INK, "end", v.endswith("fused"))
    fig.save(out / "latency.svg")
    write(out / "timings.csv", rows)


def stage(row):
    if row["kernel"] in KERNELS:
        return KERNELS[row["kernel"]]
    return row["stage"].split("/")[-1]


def span(call):
    return int(call[-1]["end_ns"]) - int(call[0]["start_ns"])


def representative(rows):
    # A call starts with scores/QK or the single online kernel. Preserve gaps.
    calls = []
    for r in rows:
        if stage(r) in ("QK", "Online"):
            calls.append([])
        if not calls or stage(r) not in COLORS:
            raise ValueError(f"Unexpected stage {r}")
        calls[-1].append(r)
    if not calls or len({tuple(map(stage, c)) for c in calls}) != 1:
        raise ValueError("Missing or inconsistent kernel sequences")
    target = median(map(span, calls))
    return min(calls, key=lambda c: abs(span(c) - target))


def pipeline(trace, out):
    grouped = defaultdict(list)
    for r in read(trace):
        if r["op"] == "attention":
            grouped[r["shape"], r["variant"]].append(r)
    fig = Figure("Attention 算子流水线", "Nsight Systems   /   GPU 实测时间戳重绘   ·   每行单次调用，以首个 kernel 为零点   ·   浅灰表示间隙", 1008)
    for x, (label, color) in zip([30, 119, 226, 367, 467, 640, 723, 826], COLORS.items()):
        fig.rect(x, 95, 16, 16, color, 3)
        fig.text(x+24, 109, label, 16)
    variants = ["cublas", "custom_gemm", "cublas_fused", "custom_fused"]
    panels = [(1, "全程", ["materialized", "online", "baseline", "thread_tile", "custom_fused"]),
              (1, "分步与融合", variants), (3, "分步与融合", variants)]
    y, selected = 134, {}
    for idx, description, options in panels:
        title, shape = CASES[idx]
        calls = [representative(grouped[shape, v]) for v in options]
        limit = max(map(span, calls)) / 1000
        tick = 10 ** math.floor(math.log10(limit / 5)) / 2
        step = math.ceil(limit / (5*tick)) * tick
        scale = 735 / (5 * step)
        height = 94 + 40*len(options)
        fig.rect(20, y, 1080, height, "#ffffff", 12)
        fig.text(40, y+33, title + "   /   " + description, 20, bold=True)
        fig.text(926, y+32, "相对时间 (μs)", 15, MUTED, "end")
        fig.text(1000, y+32, "发射数", 15, MUTED, "end")
        fig.text(1082, y+32, "跨度 μs", 15, MUTED, "end")
        for j in range(6):
            x = 191 + 147*j
            fig.rect(x, y+45, 1, height-85, GRID)
            fig.text(x, y+height-16, f"{j*step:g}", 14, MUTED, "middle")
        for j, (v, call) in enumerate(zip(options, calls)):
            selected[shape, v] = call
            cy = y + 64 + j*40
            fig.text(40, cy+6, LABELS[v], 17, bold=v=="custom_fused")
            fig.rect(191, cy-13, span(call)/1000*scale, 26, "#e2e8ef")
            for r in call:
                offset = (int(r["start_ns"]) - int(call[0]["start_ns"]))/1000
                duration = (int(r["end_ns"]) - int(r["start_ns"]))/1000
                x, w = 191 + offset*scale, duration*scale
                label = stage(r)
                fig.rect(x, cy-13, w, 26, COLORS[label])
                short = "融合" if label == "融合 Softmax" else label
                if w >= (30 if short == "融合" else 7*len(short)+8):
                    fig.text(x+w/2, cy+5, short, 13, "#ffffff", "middle", True)
            fig.text(1000, cy+6, len(call), 17, INK, "end")
            fig.text(1082, cy+6, f"{span(call)/1000:.2f}", 17, INK, "end", True)
        y += height + 16
    fig.save(out / "pipeline.svg")
    write(out / "timeline.csv", [r for call in selected.values() for r in call])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Profile directory or a saved figure snapshot")
    parser.add_argument("--out", type=Path, help="Output directory (default: source/figures)")
    args = parser.parse_args()
    output = args.out or args.source / "figures"
    output.mkdir(exist_ok=True, parents=True)
    summary, trace = args.source / "attention_summary.csv", args.source / "launches.csv"
    if not summary.exists() and not trace.exists():
        summary, trace = args.source / "timings.csv", args.source / "timeline.csv"
    latency(summary, output)
    pipeline(trace, output)
