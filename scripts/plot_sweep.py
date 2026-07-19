"""Render the width-sweep result graph from records/ + checkpoints/.

Three stacked panels sharing the width axis where applicable:
  1. best validation loss vs G (per-seed dots + mean line, baseline as a
     dashed reference band),
  2. decode tok/s vs G (from an optional benchmark JSON, same reference),
  3. validation-loss curves over training for every run (one hue per model).

Usage:
    uv run scripts/plot_sweep.py                      # light + dark SVG into assets/
    uv run scripts/plot_sweep.py --records records --training full \\
        --bench results/decode_bench.json --out assets/sweep --png

The decode-benchmark JSON maps model name -> tok/s, e.g.
{"baseline": 643.5, "flat2": 614.2, "flat12": 2147.9}; panel 2 is skipped when
the file is absent.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from flattnres.variations import MODELS, FlatConfig  # noqa: E402

# Model -> width (G); baseline is the sequential reference, not a width point.
SWEEP = ["flat2", "flat3", "flat4", "flat6", "flat12"]
BASELINE = "baseline"

# Fixed categorical hue per model (validated order — never re-assigned when a
# model is missing, so colors follow the entity across partial plots).
LIGHT = {
    BASELINE: "#2a78d6",
    "flat2": "#008300",
    "flat3": "#e87ba4",
    "flat4": "#eda100",
    "flat6": "#1baf7a",
    "flat12": "#eb6834",
}
DARK = {
    BASELINE: "#3987e5",
    "flat2": "#008300",
    "flat3": "#d55181",
    "flat4": "#c98500",
    "flat6": "#199e70",
    "flat12": "#d95926",
}
CHROME = {
    "light": dict(
        surface="#fcfcfb",
        ink="#0b0b0b",
        secondary="#52514e",
        muted="#898781",
        grid="#e1e0d9",
        axis="#c3c2b7",
        series=LIGHT,
    ),
    "dark": dict(
        surface="#1a1a19",
        ink="#ffffff",
        secondary="#c3c2b7",
        muted="#898781",
        grid="#2c2c2a",
        axis="#383835",
        series=DARK,
    ),
}


@dataclass
class Run:
    model: str
    seed: int
    best_val: float
    curve_steps: list[int]
    curve_vals: list[float]


def load_runs(records_root: str, ckpt_root: str, training: str) -> list[Run]:
    runs = []
    for model in [BASELINE, *SWEEP]:
        seed_dir = os.path.join(records_root, model, training)
        if not os.path.isdir(seed_dir):
            continue
        for seed in sorted(os.listdir(seed_dir)):
            rec = os.path.join(seed_dir, seed, "record.jsonl")
            best = os.path.join(ckpt_root, model, training, seed, "best.json")
            if not (os.path.exists(rec) and os.path.exists(best)):
                continue
            with open(best) as f:
                best_val = min(r["val_loss"] for r in json.load(f))
            # Dict keyed by step: a resumed run re-records evals for the steps it
            # redoes; keep the last value per step and plot in step order.
            curve: dict[int, float] = {}
            with open(rec) as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("type") == "eval":
                        curve[r["step"]] = r["val_loss"]
            steps = sorted(curve)
            runs.append(Run(model, int(seed), best_val, steps, [curve[s] for s in steps]))
    return runs


def _style_axes(ax, c):
    ax.set_facecolor(c["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(c["axis"])
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=c["muted"], labelsize=8, length=3, width=0.8)
    ax.grid(True, axis="y", color=c["grid"], linewidth=0.6)
    ax.set_axisbelow(True)


def _width_axis(ax, c, widths):
    ax.set_xscale("log")
    ax.set_xticks(widths)
    ax.set_xticklabels([str(w) for w in widths])
    ax.minorticks_off()
    ax.set_xlabel("groups per layer (G)", color=c["secondary"], fontsize=9)


def _ref_band(ax, c, values: list[float], label: str):
    """Baseline reference: dashed mean line + a band over the seed range."""
    lo, hi, mean = min(values), max(values), sum(values) / len(values)
    if hi > lo:
        ax.axhspan(lo, hi, color=c["series"][BASELINE], alpha=0.10, linewidth=0)
    ax.axhline(mean, color=c["series"][BASELINE], linestyle=(0, (4, 3)), linewidth=1.4)
    ax.annotate(
        label,
        xy=(0.99, mean),
        xycoords=("axes fraction", "data"),
        xytext=(0, 4),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color=c["secondary"],
    )


def _widths(models):  # G per sweep model, from the registry (single source of truth)
    out = {}
    for m in models:
        cfg = MODELS[m]
        assert isinstance(cfg, FlatConfig)
        out[m] = cfg.groups
    return out


def plot(runs: list[Run], bench: dict[str, float] | None, mode: str, out_path: str):
    c = CHROME[mode]
    by_model: dict[str, list[Run]] = {}
    for r in runs:
        by_model.setdefault(r.model, []).append(r)
    sweep_present = [m for m in SWEEP if m in by_model]
    widths = _widths(sweep_present)
    n_panels = 2 + (1 if bench else 0)

    fig, axes = plt.subplots(n_panels, 1, figsize=(6.8, 2.9 * n_panels))
    fig.patch.set_facecolor(c["surface"])
    axes = list(axes) if n_panels > 1 else [axes]
    fig.suptitle(
        "Flattening sweep — quality and speed vs width",
        color=c["ink"],
        fontsize=12,
        fontweight="bold",
        x=0.02,
        ha="left",
    )

    # Panel 1 — best val loss as diff vs the baseline mean (0 = baseline):
    # the penalty is the quantity the decision criterion is stated in, so plot
    # it directly, with each mean labeled in nats and percent.
    ax = axes[0]
    _style_axes(ax, c)
    base_vals = [r.best_val for r in by_model[BASELINE]] if BASELINE in by_model else None
    base_mean = sum(base_vals) / len(base_vals) if base_vals else 0.0
    xs, means = [], []
    for m in sweep_present:
        vals = [r.best_val - base_mean for r in by_model[m]]
        ax.scatter(
            [widths[m]] * len(vals),
            vals,
            s=22,
            color=c["series"][m],
            alpha=0.55,
            linewidths=0,
            zorder=3,
        )
        xs.append(widths[m])
        means.append(sum(vals) / len(vals))
    # Neutral connector — the identity lives in the per-model dots.
    ax.plot(xs, means, color=c["muted"], linewidth=1.4, zorder=2)
    for m, x, y in zip(sweep_present, xs, means):
        ax.plot(
            [x],
            [y],
            marker="o",
            markersize=6,
            color=c["series"][m],
            markeredgecolor=c["surface"],
            markeredgewidth=1.2,
            zorder=4,
        )
        label = f"{y:+.3f}"
        if base_vals:
            label += f" ({y / base_mean:+.1%})"
        ax.annotate(
            label,
            xy=(x, y),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=c["secondary"],
        )
    if base_vals:
        # Baseline sits at 0 by construction; the band is its seed spread.
        _ref_band(ax, c, [v - base_mean for v in base_vals], "baseline (sequential)")
    ax.margins(y=0.18)  # keep the point labels inside the axes
    _width_axis(ax, c, list(widths.values()))
    ax.set_ylabel("best val loss − baseline (nats)", color=c["secondary"], fontsize=9)

    # Panel 2 — decode tok/s vs width (optional).
    if bench:
        ax = axes[1]
        _style_axes(ax, c)
        pts = [(widths[m], bench[m], m) for m in sweep_present if m in bench]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c["muted"], linewidth=1.4)
        for x, y, m in pts:
            ax.plot(
                [x],
                [y],
                marker="o",
                markersize=6,
                color=c["series"][m],
                markeredgecolor=c["surface"],
                markeredgewidth=1.2,
                zorder=4,
            )
            if BASELINE in bench:
                ax.annotate(
                    f"×{y / bench[BASELINE]:.2f}",
                    xy=(x, y),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color=c["secondary"],
                )
        if BASELINE in bench:
            _ref_band(ax, c, [bench[BASELINE]], "baseline (sequential)")
        ax.margins(y=0.15)  # headroom for the ×N labels (before pinning the origin)
        # Zero origin: bar-of-height comparisons ("how many times baseline?")
        # only read truthfully from a zero-based axis.
        ax.set_ylim(bottom=0)
        _width_axis(ax, c, list(widths.values()))
        ax.set_ylabel("decode tok/s (batch 1)", color=c["secondary"], fontsize=9)

    # Panel 3 — val-loss curves per run (identity: one hue per model).
    ax = axes[-1]
    _style_axes(ax, c)
    handles = {}
    ends = []  # (end_val, model) for dodged direct labels
    for m in [BASELINE, *sweep_present]:
        for r in by_model.get(m, []):
            (line,) = ax.plot(
                r.curve_steps, r.curve_vals, color=c["series"][m], linewidth=1.4, alpha=0.9
            )
            handles.setdefault(m, line)
        if m in by_model:
            ends.append((by_model[m][0].curve_vals[-1], m))
    # Direct labels at the right margin, dodged vertically so they never collide.
    ends.sort()
    lo, hi = ax.get_ylim()
    min_gap = (hi - lo) * 0.055
    ys = []
    for val, _ in ends:
        y = val if not ys else max(val, ys[-1] + min_gap)
        ys.append(y)
    x_end = max(r.curve_steps[-1] for rs in by_model.values() for r in rs)
    for (_, m), y in zip(ends, ys):
        ax.annotate(
            m,
            xy=(x_end, y),
            xytext=(6, 0),
            textcoords="offset points",
            fontsize=8,
            color=c["series"][m],
            va="center",
        )
    ax.legend(
        handles.values(),
        handles.keys(),
        frameon=False,
        fontsize=8,
        labelcolor=c["secondary"],
        loc="upper right",
        ncols=2,
    )
    ax.set_xlabel("step", color=c["secondary"], fontsize=9)
    ax.set_ylabel("val loss", color=c["secondary"], fontsize=9)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, facecolor=c["surface"], bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--records", default="records")
    p.add_argument("--checkpoints", default="checkpoints")
    p.add_argument("--training", default="full")
    p.add_argument("--bench", default=None, help="JSON: model -> decode tok/s")
    p.add_argument("--out", default="assets/sweep", help="output stem (writes -light/-dark)")
    p.add_argument("--png", action="store_true", help="also write PNGs")
    args = p.parse_args()

    runs = load_runs(args.records, args.checkpoints, args.training)
    if not runs:
        raise SystemExit(f"no finished runs under {args.records}/*/{args.training}/*")
    print(f"loaded {len(runs)} runs:", sorted({(r.model, r.seed) for r in runs}))
    bench = None
    if args.bench and os.path.exists(args.bench):
        with open(args.bench) as f:
            bench = json.load(f)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for mode in ("light", "dark"):
        plot(runs, bench, mode, f"{args.out}-{mode}.svg")
        if args.png:
            plot(runs, bench, mode, f"{args.out}-{mode}.png")


if __name__ == "__main__":
    main()
