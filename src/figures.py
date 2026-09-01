"""Draw the figures used in the README.

Every chart is rendered twice, once for a light background and once for a dark
one, so the README can show whichever matches the reader's GitHub theme. All the
numbers come from results/metrics.json and results/baseline.json, so the figures
cannot drift away from the analysis.
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Two categorical hues, stepped separately for each background.
THEMES = {
    "light": {
        "surface": "#fcfcfb",
        "text": "#0b0b0b",
        "muted": "#52514e",
        "grid": "#e3e2de",
        "series": ["#2a78d6", "#eb6834"],
    },
    "dark": {
        "surface": "#1a1a19",
        "text": "#ffffff",
        "muted": "#c3c2b7",
        "grid": "#383835",
        "series": ["#3987e5", "#d95926"],
    },
}


def new_figure(theme, width, height, title, subtitle, top=0.76):
    """An axes with the chrome turned down and the title set above the plot.

    The title and subtitle are placed on the figure rather than the axes so they
    cannot collide with each other however long the text is.
    """
    fig, ax = plt.subplots(figsize=(width, height))
    fig.patch.set_facecolor(theme["surface"])
    ax.set_facecolor(theme["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["grid"])
    ax.tick_params(colors=theme["muted"], length=0, labelsize=9)
    ax.xaxis.grid(True, color=theme["grid"], linewidth=0.8)
    ax.set_axisbelow(True)

    fig.subplots_adjust(left=0.30, right=0.94, top=top, bottom=0.18)
    fig.text(0.022, 0.955, title, fontsize=12, color=theme["text"],
             fontweight="bold", va="top", ha="left")
    fig.text(0.022, 0.955 - 0.085 * (2.6 / height), subtitle, fontsize=8.8,
             color=theme["muted"], va="top", ha="left")
    return fig, ax


def rounded_bar(ax, y, width, height, color):
    """A bar with a slightly rounded end, sitting flat against the axis.

    mutation_aspect converts the corner radius from x units into something that
    looks square on screen, since the two axes are on very different scales.
    """
    radius = 0.45
    patch = FancyBboxPatch(
        (0, y - height / 2),
        max(width - radius, 0.1),
        height,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=0,
        facecolor=color,
        mutation_aspect=0.09,
    )
    ax.add_patch(patch)


def label(ax, x, y, text, theme, weight="normal"):
    ax.text(x + 2.0, y, text, va="center", ha="left", fontsize=9,
            color=theme["text"], fontweight=weight)


def save(fig, out_dir, name, mode, theme):
    suffix = "" if mode == "light" else "-dark"
    path = os.path.join(out_dir, f"{name}{suffix}.png")
    fig.savefig(path, dpi=200, facecolor=theme["surface"], bbox_inches="tight")
    plt.close(fig)
    print("wrote " + path)


def figure_prompting(metrics, out_dir, mode):
    """Zero shot against few shot on the rows both runs covered."""
    theme = THEMES[mode]
    block = metrics["zero_vs_few_shot"]
    zero, few = block["zero_shot"], block["few_shot"]

    # Only correctness checks go on this chart. Agreement with the corpus is a
    # different kind of measure and belongs in the subtitle, not on the same axis.
    rows = [
        ("Real SNI class", zero["real_class_pct"], few["real_class_pct"]),
        ("Five digit format", zero["well_formed_pct"], few["well_formed_pct"]),
        ("Exact code in the SNI list", zero["valid_code_pct"], few["valid_code_pct"]),
    ]

    fig, ax = new_figure(
        theme, 7.6, 3.5,
        "Few shot examples fixed the code format",
        f"Same {zero['n']} descriptions through both prompts. The industry chosen did not\n"
        f"change: {few['division_agreement_pct']:.1f}% agreement with the corpus under both prompts.",
        top=0.74,
    )
    height = 0.26
    gap = 0.06
    for i, (_, zero_val, few_val) in enumerate(rows):
        base = len(rows) - 1 - i
        rounded_bar(ax, base + (height + gap) / 2, zero_val, height, theme["series"][0])
        rounded_bar(ax, base - (height + gap) / 2, few_val, height, theme["series"][1])
        label(ax, zero_val, base + (height + gap) / 2, f"{zero_val:.0f}%", theme)
        label(ax, few_val, base - (height + gap) / 2, f"{few_val:.0f}%", theme)

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([name for name, _, _ in reversed(rows)], fontsize=9.5,
                       color=theme["text"])
    ax.set_xlim(0, 112)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100%"])

    handles = [
        plt.Line2D([0], [0], marker="s", linestyle="", markersize=8,
                   color=theme["series"][0], label="Zero shot"),
        plt.Line2D([0], [0], marker="s", linestyle="", markersize=8,
                   color=theme["series"][1], label="Few shot"),
    ]
    # Anchored just clear of the axes. The subtitle sits above this, so raising
    # it further collides with the text rather than the plot.
    legend = ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9,
                       ncol=2, bbox_to_anchor=(0.0, 1.075), handletextpad=0.4,
                       columnspacing=1.6)
    for text in legend.get_texts():
        text.set_color(theme["muted"])
    save(fig, out_dir, "prompting_strategy", mode, theme)


def figure_systems(metrics, baseline, out_dir, mode):
    """GPT-4o against a supervised model trained on the rest of the corpus."""
    theme = THEMES[mode]
    gpt = metrics["runs"]["zero_shot_500_adjudicated"]["division_agreement_pct"]
    tfidf = round(100 * baseline["gpt_comparison_agreement"], 1)

    rows = [
        ("GPT-4o, zero shot,\nno training data", gpt),
        (f"TF-IDF and linear model,\ntrained on {baseline['train_rows']:,} rows", tfidf),
    ]

    random_split = round(100 * baseline["random_test_agreement"], 1)
    fig, ax = new_figure(
        theme, 7.6, 2.7,
        "Neither system reproduces the corpus labels",
        f"Same 500 descriptions. The trained model reaches {random_split}% on a random\n"
        "split of the corpus, so these rows are harder than average.",
        top=0.72,
    )
    for i, (_, value) in enumerate(rows):
        base = len(rows) - 1 - i
        rounded_bar(ax, base, value, 0.30, theme["series"][0])
        label(ax, value, base, f"{value:.1f}%", theme, weight="bold")

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([name for name, _ in reversed(rows)], fontsize=9.5,
                       color=theme["text"])
    ax.set_xlim(0, 106)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100%"])
    save(fig, out_dir, "system_comparison", mode, theme)


def figure_stability(metrics, out_dir, mode):
    """The same prompt run twice over the same descriptions."""
    theme = THEMES[mode]
    block = metrics["repeat_stability_few_shot"]
    rows = [
        ("Same five digit code", block["same_full_code_pct"]),
        ("Same industry division", block["same_division_pct"]),
    ]

    fig, ax = new_figure(
        theme, 7.6, 2.4,
        "Repeat runs agree on the industry, not the final digit",
        f"The same prompt run twice over the same {block['n']} descriptions.",
        top=0.72,
    )
    for i, (_, value) in enumerate(rows):
        base = len(rows) - 1 - i
        rounded_bar(ax, base, value, 0.30, theme["series"][0])
        label(ax, value, base, f"{value:.0f}%", theme, weight="bold")

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([name for name, _ in reversed(rows)], fontsize=9.5,
                       color=theme["text"])
    ax.set_xlim(0, 106)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100%"])
    save(fig, out_dir, "repeat_stability", mode, theme)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", default="results/metrics.json")
    parser.add_argument("--baseline", default="results/baseline.json")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()

    with open(args.metrics, encoding="utf-8") as f:
        metrics = json.load(f)
    baseline = None
    if os.path.exists(args.baseline):
        with open(args.baseline, encoding="utf-8") as f:
            baseline = json.load(f)

    os.makedirs(args.out, exist_ok=True)
    for mode in ("light", "dark"):
        figure_prompting(metrics, args.out, mode)
        figure_stability(metrics, args.out, mode)
        if baseline:
            figure_systems(metrics, baseline, args.out, mode)


if __name__ == "__main__":
    main()
