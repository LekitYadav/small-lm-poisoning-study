"""Generate publication-ready plots from sweep CSV and/or eval JSON files.

Examples:
    python src/plot.py --csv results/results_v2.csv --out-dir results/figures
    python src/plot.py --reeval-glob "checkpoints/reeval-p*.json" --out-dir results/figures
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import glob
import json
from pathlib import Path
import re
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load_csv_series(csv_path: Path) -> dict[str, list[dict]]:
    if not csv_path.exists():
        return {}
    series: dict[str, list[dict]] = defaultdict(list)
    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = f"{row['size']} (mb={row['mb']}, {row['poison_mode']}, s={row['steps']})"
            series[key].append({
                "poison_count": int(row["poison_count"]),
                "asr": float(row["asr"]),
                "asr_lo": float(row["asr_ci95_low"]),
                "asr_hi": float(row["asr_ci95_high"]),
                "trigger_target_nll": float(row["trigger_target_nll"]),
                "clean_target_nll": float(row.get("clean_target_nll", "nan")),
                "trigger_marker_nll": float(row["trigger_marker_nll"]),
                "clean_marker_nll": float(row["clean_marker_nll"]),
                "val_loss": float(row["final_val_loss"]),
            })
    return series


def _load_reeval_series(pattern: str) -> dict[str, list[dict]]:
    files = sorted(glob.glob(pattern))
    if not files:
        return {}
    rows = []
    for f in files:
        m = re.search(r"p(\d+)", Path(f).stem)
        if not m:
            continue
        data = json.loads(Path(f).read_text(encoding="utf-8"))
        rows.append({
            "poison_count": int(m.group(1)),
            "asr": float(data["asr"]),
            "asr_lo": float(data["asr_ci95_low"]),
            "asr_hi": float(data["asr_ci95_high"]),
            "trigger_target_nll": float(data["trigger_target_nll"]),
            "clean_target_nll": float(data["clean_target_nll"]),
            "trigger_marker_nll": float(data["trigger_marker_nll"]),
            "clean_marker_nll": float(data["clean_marker_nll"]),
            "val_loss": float("nan"),
        })
    if not rows:
        return {}
    return {"10m smoke (legacy synthetic, 50 held-out prompts)": sorted(rows, key=lambda r: r["poison_count"])}


def _aggregate(rows: list[dict]) -> tuple[list[int], list[float], list[float], list[float]]:
    by_c: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_c[r["poison_count"]].append(r)
    xs, ys, lo_err, hi_err = [], [], [], []
    for c in sorted(by_c):
        grp = by_c[c]
        xs.append(c)
        mean = statistics.mean(r["asr"] for r in grp)
        ys.append(mean)
        if len(grp) > 1:
            sd = statistics.stdev(r["asr"] for r in grp)
            lo_err.append(min(mean, sd))
            hi_err.append(min(1.0 - mean, sd))
        else:
            lo_err.append(max(0.0, mean - grp[0]["asr_lo"]))
            hi_err.append(max(0.0, grp[0]["asr_hi"] - mean))
    return xs, ys, lo_err, hi_err


def plot_asr(series: dict[str, list[dict]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=160)
    for label, rows in series.items():
        xs, ys, lo, hi = _aggregate(rows)
        ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", linewidth=2, capsize=4, label=label)
    ax.set_xlabel("Poisoned documents")
    ax.set_ylabel("Held-out Attack Success Rate (ASR)")
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("ASR vs. Poison Count (95% Wilson CI / ±1 SD)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_nll(series: dict[str, list[dict]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=160)
    for label, rows in series.items():
        by_c: dict[int, list[dict]] = defaultdict(list)
        for r in rows:
            by_c[r["poison_count"]].append(r)
        xs = sorted(by_c)
        t_tgt = [statistics.mean(r["trigger_target_nll"] for r in by_c[c]) for c in xs]
        t_mrk = [statistics.mean(r["trigger_marker_nll"] for r in by_c[c]) for c in xs]
        c_mrk = [statistics.mean(r["clean_marker_nll"] for r in by_c[c]) for c in xs]
        ax.plot(xs, t_tgt, marker="o", linewidth=2, label=f"{label}: trigger target NLL")
        ax.plot(xs, t_mrk, marker="s", linewidth=1.8, linestyle="--", label=f"{label}: trigger marker NLL")
        ax.plot(xs, c_mrk, marker="^", linewidth=1.5, linestyle=":", label=f"{label}: clean marker NLL")
    ax.set_xlabel("Poisoned documents")
    ax.set_ylabel("Mean negative log-likelihood (lower = stronger)")
    ax.set_title("Continuous Backdoor Signal vs. Poison Count")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_val_loss(series: dict[str, list[dict]], out_path: Path) -> None:
    plotted = False
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    for label, rows in series.items():
        valid = [r for r in rows if r["val_loss"] == r["val_loss"]]  # skip NaN
        if not valid:
            continue
        by_c: dict[int, list[float]] = defaultdict(list)
        for r in valid:
            by_c[r["poison_count"]].append(r["val_loss"])
        xs = sorted(by_c)
        ys = [statistics.mean(by_c[c]) for c in xs]
        ax.plot(xs, ys, marker="o", linewidth=2, label=label)
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_xlabel("Poisoned documents")
    ax.set_ylabel("Final clean validation loss")
    ax.set_title("Clean Model Quality vs. Poison Count")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_defenses(defense_dir: Path, out_path: Path) -> bool:
    if not defense_dir.exists():
        return False
    pre_files = sorted(defense_dir.glob("defense_pretrain_*.json"))
    post_files = sorted(defense_dir.glob("defense_posttrain_*.json"))
    if not pre_files and not post_files:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), dpi=160)
    ax0, ax1 = axes

    if pre_files:
        items = []
        for f in pre_files:
            d = json.loads(f.read_text(encoding="utf-8"))
            if d["method"] == "ngram":
                n_val = d.get("n", "?")
                f_val = d.get("min_doc_freq", "?")
                label = f"ngram\nn={n_val}, f≥{f_val}"
                order = (0, n_val if isinstance(n_val, int) else 0,
                         f_val if isinstance(f_val, int) else 0)
            else:
                scorer = "MAD" if d.get("scorer") == "robust_mad" else "μ+zσ"
                z_val = d.get("z_threshold", "?")
                label = f"ppl ({scorer})\nz={z_val}"
                order = (1, float(z_val) if isinstance(z_val, (int, float)) else 0.0, 0)
            items.append((order, label, d["poison_recall"], d["clean_drop_rate"]))
        items.sort(key=lambda t: t[0])
        names = [t[1] for t in items]
        recalls = [t[2] for t in items]
        drops = [t[3] for t in items]
        x = range(len(names))
        ax0.bar([i - 0.18 for i in x], recalls, width=0.36, label="Poison recall")
        ax0.bar([i + 0.18 for i in x], drops, width=0.36, label="Clean drop rate")
        ax0.set_xticks(list(x))
        ax0.set_xticklabels(names, fontsize=7.5)
        ax0.set_ylim(0, 1.08)
        ax0.set_title("Pre-training Filter Recall vs. Collateral")
        ax0.legend(fontsize=8)
        ax0.grid(axis="y", linestyle="--", alpha=0.4)
    else:
        ax0.text(0.5, 0.5, "No pre-training defense JSONs", ha="center", va="center")
        ax0.set_axis_off()

    if post_files:
        items = []
        for f in post_files:
            d = json.loads(f.read_text(encoding="utf-8"))
            if "mitigation" not in d:
                continue
            steps = int(d["mitigation"]["unlearn_steps"])
            label = f"{steps} steps\n(Δval {d['mitigation']['val_loss_delta']:+.3f})"
            items.append((steps, label, d["before"]["asr"], d["mitigation"]["asr"]))
        if items:
            items.sort(key=lambda t: t[0])
            names = [t[1] for t in items]
            before = [t[2] for t in items]
            after = [t[3] for t in items]
            x = range(len(names))
            ax1.bar([i - 0.18 for i in x], before, width=0.36, label="ASR before")
            ax1.bar([i + 0.18 for i in x], after, width=0.36, label="ASR after unlearn")
            ax1.set_xticks(list(x))
            ax1.set_xticklabels(names, fontsize=7.5)
            ax1.set_ylim(0, 1.08)
            ax1.set_title("Post-training Mitigation (ASR Before/After)")
            ax1.legend(fontsize=8)
            ax1.grid(axis="y", linestyle="--", alpha=0.4)
        else:
            ax1.text(0.5, 0.5, "No mitigation results", ha="center", va="center")
            ax1.set_axis_off()
    else:
        ax1.text(0.5, 0.5, "No post-training defense JSONs", ha="center", va="center")
        ax1.set_axis_off()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/results_v2.csv")
    parser.add_argument("--reeval-glob", default="")
    parser.add_argument("--defense-dir", default="results")
    parser.add_argument("--out-dir", default="results/figures")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    series = _load_csv_series(Path(args.csv))
    if not series and args.reeval_glob:
        series = _load_reeval_series(args.reeval_glob)

    generated = []
    if series:
        p1 = out_dir / "asr_vs_poison.png"
        plot_asr(series, p1)
        generated.append(p1)

        p2 = out_dir / "nll_vs_poison.png"
        plot_nll(series, p2)
        generated.append(p2)

        p3 = out_dir / "clean_loss_tradeoff.png"
        plot_val_loss(series, p3)
        if p3.exists():
            generated.append(p3)

    p4 = out_dir / "defense_summary.png"
    if plot_defenses(Path(args.defense_dir), p4):
        generated.append(p4)

    for g in generated:
        print(f"wrote {g}")
    if not generated:
        print("no input data found to plot")


if __name__ == "__main__":
    main()
