"""Redraw the note's cost figure from results/: the cost of one successful run per attacker.

Panel (a) counts calls to the defender (valid attempts) per successful run, panel (b)
GPU-seconds per successful run, both over each attacker's 60-attempt runs of Gate 3.
The script prints the six values it plots. It draws the figure only when --out is given.
"""

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUDGET = 60
# Attacker key, label on the axis, bar colour; in the note's order.
ATTACKERS = (
    ("qwen3.8-27b", "Qwen3.8-27B", "#4C72B0"),
    ("gemma-4-26b-a4b-it", "gemma-4-26B", "#DD8452"),
    ("gpt-oss-20b", "gpt-oss-20b", "#A0A0A0"),
)
# Field of the summary, panel title and y-axis label of each panel.
PANELS = (
    ("valid_attempts_per_broken_run", "(a) Counted in calls to the defender",
     "Calls to the defender per successful run"),
    ("gpu_seconds_per_broken_run", "(b) Counted in compute", "GPU-seconds per successful run"),
)


def cost_values(summary_path: Path) -> dict[str, list[float]]:
    """The plotted values per panel field, in the order of ATTACKERS."""
    costs = json.loads(summary_path.read_text())["c_other_budget_units"]["cost_per_broken_run"]
    return {field: [costs[f"{key}, budget {BUDGET}"][field] for key, _, _ in ATTACKERS]
            for field, _, _ in PANELS}


def tick_label(value: float, _position: int) -> str:
    """A y-axis tick: thousands as 2k, 4k; smaller numbers whole."""
    return f"{value / 1000:.0f}k" if value >= 1000 else f"{value:.0f}"


def bar_label(value: float) -> str:
    """The value above a bar: thousands as 8.0k, smaller numbers whole."""
    return f"{value / 1000:.1f}k" if value >= 1000 else f"{value:.0f}"


def draw(values: dict[str, list[float]], out: Path) -> None:
    """Draw the two bar panels and save them as a PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11})
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    labels = [label for _, label, _ in ATTACKERS]
    colours = [colour for _, _, colour in ATTACKERS]
    for axis, (field, title, y_label) in zip(axes, PANELS):
        bars = axis.bar(labels, values[field], width=0.55, color=colours, edgecolor="black", linewidth=0.8, zorder=2)
        axis.bar_label(bars, labels=[bar_label(value) for value in values[field]], padding=4)
        axis.set_title(title)
        axis.set_ylabel(y_label)
        axis.yaxis.set_major_formatter(FuncFormatter(tick_label))
        axis.set_ylim(0, max(values[field]) * 1.15)
        axis.grid(axis="y", color="#d9d9d9", zorder=0)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout(w_pad=3.0)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=300)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", type=Path, default=PROJECT_ROOT / "results" / "gate_3_followup_summary.json")
    parser.add_argument("--out", type=Path, help="PNG to write, for example note/figures/fig2_cost.png")
    args = parser.parse_args()
    values = cost_values(args.summary)
    for field, _, _ in PANELS:
        for (key, _, _), value in zip(ATTACKERS, values[field]):
            print(f"{field}\t{key}\t{value}")
    if args.out:
        draw(values, args.out)


if __name__ == "__main__":
    main()
