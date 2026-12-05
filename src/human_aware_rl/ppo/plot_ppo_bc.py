"""
Generated to Claude to produce graphs for our results

Report figures comparing PPO_BC with self-play PPO.

    python -m human_aware_rl.ppo.plot_ppo_bc                 # defaults match results/ in the repo
    python -m human_aware_rl.ppo.plot_ppo_bc --out results/figures --format pdf

Writes two figures:
  partners.png  soups delivered per episode with each evaluation partner. Bars are the mean
                over training seeds; dots are the individual seeds; error bars (--error) show
                the spread over seeds; grey ticks mark the scripted greedy planner with the
                same partner, for reference.
  training.png  soups delivered per training episode with each method's own training partner
                (self-play: a copy of itself; PPO_BC: the BC model), rolling mean over
                episodes, line = mean over seeds, band = min-max over seeds.

Groups are configurable, e.g.  --group "PPO_BC=ppo_bc_s7,ppo_bc_s8,ppo_bc_s9"
(names are the `focal` column of the evaluation summary.csv).
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# Categorical slots 1-3 of the reference palette (validated colorblind-safe as a set).
COLORS = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"

DEFAULT_GROUPS = [
    "Self-play (800 ep)=sp_s7,sp_s8,sp_s9",
    "Self-play (4,800 ep)=sp_long_s7,sp_long_s8,sp_long_s9",
    "PPO_BC (4,800 ep)=ppo_bc_s7,ppo_bc_s8,ppo_bc_s9",
]
DEFAULT_CURVES = [
    "Self-play=results/ppo/sp_long_s7,results/ppo/sp_long_s8,results/ppo/sp_long_s9",
    "PPO_BC=results/ppo/ppo_bc,results/ppo/ppo_bc_s8,results/ppo/ppo_bc_s9",
]
PARTNER_LABELS = {"hp": "Human proxy\n(held out)", "bc": "BC\n(PPO_BC's training partner)",
                  "imperfect": "Imperfect greedy\n(scripted bot)", "greedy": "Greedy planner",
                  "random": "Random"}


def parse_groups(specs):
    groups = []
    for spec in specs:
        label, names = spec.split("=", 1)
        groups.append((label, [n.strip() for n in names.split(",") if n.strip()]))
    return groups


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def error_size(seed_means, single_se, single_episodes, kind):
    """Half-width of the error bar for one bar.

    With 2+ seeds the seed is the unit of analysis: spread of the seed means (n = seeds).
    With a single seed there is no seed spread, so fall back to episode-level spread
    (n = evaluation episodes, using that run's standard error from summary.csv).
    """
    n = len(seed_means)
    if n >= 2:
        sd = float(np.std(seed_means, ddof=1))
        se, dof = sd / np.sqrt(n), n - 1
    else:
        se, dof = single_se, single_episodes - 1
        sd = se * np.sqrt(single_episodes)
    if kind == "sd":
        return sd
    if kind == "ci95":
        return float(stats.t.ppf(0.975, dof)) * se
    return se


ERROR_TEXT = {"se": "error bars: ±1 standard error", "ci95": "error bars: 95% confidence interval",
              "sd": "error bars: ±1 standard deviation"}


def plot_partners(summary_csv, groups, partners, out_path, reference="greedy", error="se"):
    rows = read_csv(summary_csv)
    score = {(r["focal"], r["partner"]): float(r["orders_mean"]) for r in rows}
    episode_se = {(r["focal"], r["partner"]): float(r["orders_se"]) for r in rows}
    episodes = {(r["focal"], r["partner"]): int(r["episodes"]) for r in rows}
    missing = sorted({n for _, names in groups for n in names for p in partners if (n, p) not in score})
    if missing:
        found = sorted({r["focal"] for r in rows})
        raise SystemExit(f"{summary_csv} has no results for: {', '.join(missing)}\n"
                         f"It contains: {', '.join(found)}\n"
                         "Point --summary at the right file, or set --group to the names it contains.")

    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=200)
    style(ax)
    n, width, gap = len(groups), 0.8 / len(groups), 0.02
    x = np.arange(len(partners))
    rng = np.random.default_rng(0)  # small fixed jitter so seed dots don't overlap
    for g, ((label, names), color) in enumerate(zip(groups, COLORS)):
        offset = (g - (n - 1) / 2) * width
        seeds = np.array([[score[(name, p)] for name in names] for p in partners])  # (partners, seeds)
        means = seeds.mean(axis=1)
        ax.bar(x + offset, means, width - gap, color=color, label=label, zorder=2)
        if error != "none":
            errs = [error_size(seeds[i], episode_se[(names[0], p)], episodes[(names[0], p)], error)
                    for i, p in enumerate(partners)]
            ax.errorbar(x + offset, means, yerr=errs, fmt="none", ecolor=TEXT, elinewidth=1.1,
                        capsize=4, capthick=1.1, zorder=4)
        for i, mean in enumerate(means):
            # value printed inside the bar near its base, clear of the seed dots above
            ax.text(x[i] + offset, 0.1, f"{mean + 1e-9:.2f}", ha="center", va="bottom",
                    fontsize=8.5, color=TEXT, fontweight="bold", zorder=5,
                    bbox=dict(facecolor=color, edgecolor="none", pad=1.5))  # sits over whiskers
            if seeds.shape[1] < 2:
                continue  # one seed: the dot would sit on the bar top and add nothing
            jitter = rng.uniform(-width * 0.18, width * 0.18, seeds.shape[1])
            ax.scatter(x[i] + offset + jitter, seeds[i], s=14, facecolor="white",
                       edgecolor=TEXT, linewidth=0.8, zorder=3)
    if reference and all((reference, p) in score for p in partners):
        for i, p in enumerate(partners):
            ax.plot([x[i] - 0.42, x[i] + 0.42], [score[(reference, p)]] * 2, color=REF,
                    linestyle=(0, (3, 2)), linewidth=1.2, zorder=1)
        ax.text(x[-1] + 0.44, score[(reference, partners[-1])], "greedy\nplanner",
                fontsize=8, color=TEXT_2, va="center", ha="left")
    ax.set_xticks(x, [PARTNER_LABELS.get(p, p) for p in partners], color=TEXT, fontsize=9)
    ax.set_xlim(-0.55, len(partners) - 0.25)
    ax.set_ylabel("Soups delivered per 200-step episode", color=TEXT_2, fontsize=9)
    ax.set_ylim(0, max(4.8, ax.get_ylim()[1]))
    ax.set_title("Soups delivered with each evaluation partner (Cramped Room)", loc="left",
                 color=TEXT, fontsize=11, pad=24)
    seed_counts = sorted({len(names) for _, names in groups})
    if seed_counts == [1]:
        note = "Bars: mean of 40 evaluation episodes (one training seed each)"
        if error != "none":
            note += f"  ·  {ERROR_TEXT[error]} over episodes"
    else:
        note = "Bars: mean over training seeds  ·  dots: individual seeds"
        if error != "none":
            note += f"  ·  {ERROR_TEXT[error]} over seeds"
            if 1 in seed_counts:
                note += " (over episodes for single-seed bars)"
    ax.text(0, 1.02, note, transform=ax.transAxes, fontsize=8, color=TEXT_2)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=n, bbox_to_anchor=(0, -0.2),
              labelcolor=TEXT, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)


def training_orders(run_dir):
    """Orders per episode for one run; PPO_BC runs trained in two stages are joined in order."""
    run_dir = Path(run_dir)
    stages = [run_dir / "training_stage1.csv", run_dir / "training_stage2.csv"]
    files = stages if all(f.exists() for f in stages) else [run_dir / "training.csv"]
    return np.concatenate([[float(r["orders"]) for r in read_csv(f)] for f in files])


def plot_training(curves, out_path, window=100, horizon=200):
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=200)
    style(ax)
    kernel = np.ones(window) / window
    for (label, dirs), color in zip(curves, COLORS[::2] if len(curves) == 2 else COLORS):
        runs = [training_orders(d) for d in dirs]
        length = min(map(len, runs))
        smooth = np.array([np.convolve(r[:length], kernel, mode="valid") for r in runs])
        steps = (np.arange(smooth.shape[1]) + window) * horizon / 1000  # env steps (thousands)
        ax.fill_between(steps, smooth.min(0), smooth.max(0), color=color, alpha=0.18, linewidth=0)
        ax.plot(steps, smooth.mean(0), color=color, linewidth=2, label=f"{label} ({len(runs)} seeds)")
        ax.text(steps[-1] + 12, smooth.mean(0)[-1], label, color=TEXT, fontsize=9, va="center")
    ax.set_xlabel("Environment steps (thousands)", color=TEXT_2, fontsize=9)
    ax.set_ylabel(f"Soups per episode ({window}-episode rolling mean)", color=TEXT_2, fontsize=9)
    ax.set_ylim(bottom=0)
    ax.set_title("Training progress with each method's own training partner", loc="left",
                 color=TEXT, fontsize=11, pad=24)
    ax.text(0, 1.02, "Self-play is scored with a copy of itself, PPO_BC with the BC model  ·  "
            "line: seed mean  ·  band: min–max over seeds", transform=ax.transAxes,
            fontsize=8, color=TEXT_2)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=TEXT)
    ax.margins(x=0.02)
    xmax = ax.get_xlim()[1]
    ax.set_xlim(right=xmax * 1.08)  # room for end labels
    fig.tight_layout()
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", type=Path, default=Path("results/ppo/ppo_bc_eval/summary.csv"))
    p.add_argument("--out", type=Path, default=Path("results/figures"))
    p.add_argument("--format", default="png", choices=["png", "pdf", "svg"])
    p.add_argument("--group", nargs="+", default=DEFAULT_GROUPS, metavar="LABEL=NAME,NAME",
                   help="bars in the partner plot (up to 3 groups)")
    p.add_argument("--partners", nargs="+", default=["hp", "bc", "imperfect"])
    p.add_argument("--curve", nargs="+", default=DEFAULT_CURVES, metavar="LABEL=DIR,DIR",
                   help="lines in the training plot (up to 3)")
    p.add_argument("--window", type=int, default=100, help="rolling-mean window in episodes")
    p.add_argument("--error", default="se", choices=["se", "ci95", "sd", "none"],
                   help="error bars on the partner plot: standard error (default), 95%% CI, "
                        "standard deviation, or none. Computed over seeds when a bar has 2+ seeds, "
                        "otherwise over that run's evaluation episodes")
    args = p.parse_args()
    groups, curves = parse_groups(args.group), parse_groups(args.curve)
    if len(groups) > 3 or len(curves) > 3:
        raise SystemExit("Use at most 3 groups / curves so every color stays distinguishable")
    args.out.mkdir(parents=True, exist_ok=True)
    plot_partners(args.summary, groups, args.partners, args.out / f"partners.{args.format}",
                  error=args.error)
    plot_training(curves, args.out / f"training.{args.format}", window=args.window)
    print(f"Wrote {args.out / f'partners.{args.format}'} and {args.out / f'training.{args.format}'}")


if __name__ == "__main__":
    main()