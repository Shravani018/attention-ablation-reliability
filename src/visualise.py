
"""Export publication-quality research figures from measured results."""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter


PAPER = "#F8F7F0"
INK = "#22231F"
MUTED = "#515149"
RULE = "#DAD7C9"

INDIGO = "#263477"
IRIS = "#8071C4"
CERULEAN = "#A1B5CB"
LAVENDER = "#B4A9DE"

MODES = {
    "zero_all": "Zero · all",
    "zero_final": "Zero · final",
    "mean_all": "Mean · all",
    "mean_final": "Mean · final",
}

COLORS = {
    "zero_all": INDIGO,
    "zero_final": "#526F91",
    "mean_all": IRIS,
    "mean_final": LAVENDER,
}

CMAP = LinearSegmentedColormap.from_list(
    "indigo_iris",
    [IRIS, PAPER, INDIGO],
)

CMAP.set_bad("#DAD7C9")


mpl.rcParams.update({
    "figure.facecolor": "none",
    "axes.facecolor": "none",
    "savefig.facecolor": "none",
    "savefig.transparent": True,
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "axes.titlesize": 13,
    "axes.titleweight": "medium",
    "axes.labelsize": 11,
    "axes.titlepad": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "grid.color": RULE,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 10,
    "svg.fonttype": "none",
})


def save_themed_figure(fig, path):
    """Export a transparent SVG with theme-aware typography."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        path,
        format="svg",
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.15,
    )

    svg = path.read_text(encoding="utf-8")

    # Replacing presentation colours with theme-aware variables.
    replacements = {
        INK.lower(): "var(--ink, #22231f)",
        MUTED.lower(): "var(--muted, #515149)",
        RULE.lower(): "var(--rule, #dad7c9)",
    }

    for original, replacement in replacements.items():
        svg = svg.replace(
            f"fill: {original}",
            f"fill: {replacement}",
        )
        svg = svg.replace(
            f"stroke: {original}",
            f"stroke: {replacement}",
        )

    style = """
<style>
svg {
    --ink: #22231f;
    --muted: #515149;
    --rule: #dad7c9;
}

@media (prefers-color-scheme: dark) {
    svg {
        --ink: #f2f0e7;
        --muted: #bdbdb4;
        --rule: #41413b;
    }
}
</style>
"""

    start = svg.index(">", svg.index("<svg")) + 1
    svg = svg[:start] + style + svg[start:]

    path.write_text(svg, encoding="utf-8")
    plt.close(fig)

    print(f"Saved {path}")


def plot_head_maps(effects, root, bound=None):
    """Compare head effects on a shared diverging colour scale."""

    modes = [mode for mode in MODES if mode in effects.columns]

    if bound is None:
        values = effects[modes].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        bound = max(np.abs(finite).max(), 1e-6) if finite.size else 1.0

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(8.5, 7.5),
        layout="constrained",
    )

    image = None

    for ax, mode in zip(axes.flat, modes):
        grid = (
            effects.pivot(
                index="layer",
                columns="head",
                values=mode,
            )
            .reindex(index=range(12), columns=range(12))
        )

        image = ax.imshow(
            grid,
            cmap=CMAP,
            vmin=-bound,
            vmax=bound,
            interpolation="nearest",
            aspect="equal",
        )

        ax.set_title(MODES[mode], loc="left")
        ax.set_xlabel("Attention head")
        ax.set_ylabel("Layer")

        ax.set_xticks(range(12))
        ax.set_yticks(range(12))

        ax.set_xticks(np.arange(-0.5, 12, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 12, 1), minor=True)

        ax.grid(
            which="minor",
            color="#FFFFFF",
            linewidth=0.5,
            alpha=0.35,
        )

        ax.tick_params(which="minor", length=0)
        ax.tick_params(which="major", length=0)

        for spine in ax.spines.values():
            spine.set_visible(False)

    for ax in list(axes.flat)[len(modes):]:
        ax.set_visible(False)

    if image is not None:
        colorbar = fig.colorbar(
            image,
            ax=axes.ravel().tolist(),
            orientation="horizontal",
            fraction=0.045,
            pad=0.07,
            aspect=35,
        )

        colorbar.set_label("Mean contrastive improvement")
        colorbar.outline.set_visible(False)

    save_themed_figure(fig, root / "head_maps.svg")


def plot_discordance(df, root, limits=None):
    """Show disagreement between relative and absolute factual improvement."""

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(9, 6.8),
        sharex=True,
        sharey=True,
        layout="constrained",
    )

    if limits is None:
        x_min = min(df["delta_score"].min(), 0)
        x_max = max(df["delta_score"].max(), 0)
        y_min = min(df["delta_probability"].min(), 0)
        y_max = max(df["delta_probability"].max(), 0)
    else:
        x_min, x_max, y_min, y_max = limits

    x_pad = max((x_max - x_min) * 0.04, 1e-6)
    y_pad = max((y_max - y_min) * 0.04, 1e-6)

    for ax, (mode, label) in zip(axes.flat, MODES.items()):
        group = df.loc[df["mode"] == mode]

        discordant = (
            (group["delta_score"] > 0)
            & (group["delta_probability"] < 0)
        )

        ax.fill_between(
            [0, x_max + x_pad],
            y_min - y_pad,
            0,
            color=IRIS,
            alpha=0.12,
            zorder=0,
        )

        ax.scatter(
            group.loc[~discordant, "delta_score"],
            group.loc[~discordant, "delta_probability"],
            s=5,
            color=CERULEAN,
            alpha=0.25,
            edgecolors="none",
            rasterized=True,
        )

        ax.scatter(
            group.loc[discordant, "delta_score"],
            group.loc[discordant, "delta_probability"],
            s=6,
            color=IRIS,
            alpha=0.45,
            edgecolors="none",
            rasterized=True,
        )

        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.axvline(0, color=MUTED, linewidth=0.8)

        ax.set_title(label, loc="left")
        ax.set_xlim(x_min - x_pad, x_max + x_pad)
        ax.set_ylim(y_min - y_pad, y_max + y_pad)

        ax.yaxis.set_major_formatter(
            PercentFormatter(xmax=1)
        )

        ax.grid(alpha=0.35)
        ax.set_axisbelow(True)

    fig.supxlabel("Change in contrastive logit difference")
    fig.supylabel("Change in correct-answer probability")

    save_themed_figure(fig, root / "discordance.svg")


def plot_disruption(df, root, y_limit=None):
    """Compare output-distribution disruption across interventions."""

    fig, ax = plt.subplots(
        figsize=(7.5, 4.5),
        layout="constrained",
    )

    modes = [mode for mode in MODES if mode in df["mode"].unique()]

    values = [
        df.loc[df["mode"] == mode, "kl"].dropna().to_numpy()
        for mode in modes
    ]

    boxes = ax.boxplot(
        values,
        positions=range(len(modes)),
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={
            "color": INK,
            "linewidth": 1.5,
        },
        whiskerprops={
            "color": MUTED,
            "linewidth": 0.9,
        },
        capprops={
            "color": MUTED,
            "linewidth": 0.9,
        },
    )

    for patch, mode in zip(boxes["boxes"], modes):
        patch.set_facecolor(COLORS[mode])
        patch.set_edgecolor(COLORS[mode])
        patch.set_alpha(0.65)

    ax.set_xticks(
        range(len(modes)),
        [MODES[mode] for mode in modes],
    )

    ax.set_ylabel("KL divergence")
    ax.set_ylim(bottom=0)

    if y_limit is not None:
        ax.set_ylim(top=y_limit)

    ax.grid(axis="y", alpha=0.6)
    ax.set_axisbelow(True)

    save_themed_figure(fig, root / "disruption.svg")


def plot_agreement(root):
    """Display intervention-specific head-ranking correlations."""

    corr = pd.read_csv(
        root / "agreement.csv",
        index_col=0,
    )

    modes = [
        mode for mode in MODES
        if mode in corr.index and mode in corr.columns
    ]

    corr = corr.loc[modes, modes]

    fig, ax = plt.subplots(
        figsize=(6.2, 5),
        layout="constrained",
    )

    image = ax.imshow(
        corr.to_numpy(),
        cmap=CMAP,
        vmin=-1,
        vmax=1,
        interpolation="nearest",
    )

    labels = [MODES[mode] for mode in modes]

    ax.set_xticks(
        range(len(labels)),
        labels,
        rotation=30,
        ha="right",
    )

    ax.set_yticks(range(len(labels)), labels)

    for i in range(len(corr)):
        for j in range(len(corr)):
            value = corr.iloc[i, j]

            if not np.isfinite(value):
                label = "N/A"
                color = INK
            else:
                label = f"{value:.2f}"
                color = "#FFFFFF" if abs(value) > 0.65 else "#22231F"

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="medium",
            )

    ax.tick_params(length=0)

    for spine in ax.spines.values():
        spine.set_visible(False)

    colorbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.045,
        pad=0.05,
    )

    colorbar.set_label("Rank correlation")
    colorbar.outline.set_visible(False)

    save_themed_figure(fig, root / "agreement.svg")


def plot_rates(summary, root, limits=None):
    """Display intervention rates with fact-level confidence intervals."""

    metrics = summary["metric"].unique().tolist()

    fig, axes = plt.subplots(
        len(metrics),
        1,
        figsize=(8, 2.7 * len(metrics)),
        squeeze=False,
        layout="constrained",
    )

    for ax, metric in zip(axes.flat, metrics):
        subset = summary.loc[summary["metric"] == metric]

        for position, mode in enumerate(MODES):
            rows = subset.loc[subset["mode"] == mode]

            for row in rows.itertuples():
                selected = bool(row.selected)

                offset = -0.12 if selected else 0.12
                color = INDIGO if selected else IRIS

                ax.hlines(
                    position + offset,
                    row.lower,
                    row.upper,
                    color=color,
                    linewidth=1.6,
                )

                ax.scatter(
                    row.value,
                    position + offset,
                    color=color,
                    s=36,
                    zorder=3,
                )

        ax.set_yticks(
            range(len(MODES)),
            list(MODES.values()),
        )

        ax.invert_yaxis()

        ax.set_title(
            metric.replace("_", " ").capitalize(),
            loc="left",
        )

        ax.xaxis.set_major_formatter(
            PercentFormatter(xmax=1)
        )

        ax.set_xlim(left=0)

        if limits is not None and metric in limits:
            ax.set_xlim(right=limits[metric])

        ax.grid(axis="x", alpha=0.6)
        ax.set_axisbelow(True)

    handles = [
        mpl.lines.Line2D(
            [],
            [],
            marker="o",
            linestyle="-",
            color=INDIGO,
            label="Selected heads",
        ),
        mpl.lines.Line2D(
            [],
            [],
            marker="o",
            linestyle="-",
            color=IRIS,
            label="Control heads",
        ),
    ]

    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=2,
    )

    save_themed_figure(fig, root / "rates.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "directory",
        type=Path,
        nargs="+",
        help="One or more analysed result directories.",
    )

    args = parser.parse_args()

    datasets = []

    for root in args.directory:
        observations = pd.read_csv(root / "observations.csv")
        effects = pd.read_csv(root / "head_effects.csv")
        summary = pd.read_csv(root / "summary.csv")

        datasets.append((root, observations, effects, summary))

    # Computing shared scales across all supplied partitions.
    effect_values = np.concatenate([
        effects[list(MODES)].to_numpy(dtype=float).ravel()
        for _, _, effects, _ in datasets
    ])

    finite = effect_values[np.isfinite(effect_values)]
    bound = max(np.abs(finite).max(), 1e-6) if finite.size else 1.0

    observations = pd.concat(
        [df for _, df, _, _ in datasets],
        ignore_index=True,
    )

    scatter_limits = (
        min(observations["delta_score"].min(), 0),
        max(observations["delta_score"].max(), 0),
        min(observations["delta_probability"].min(), 0),
        max(observations["delta_probability"].max(), 0),
    )

    # Using the largest visible upper whisker across partitions.
    whiskers = []

    for _, df, _, _ in datasets:
        for _, group in df.groupby("mode"):
            values = group["kl"].dropna().to_numpy()

            if not values.size:
                continue

            q1, q3 = np.percentile(values, [25, 75])
            upper = q3 + 1.5 * (q3 - q1)

            visible = values[values <= upper]

            if visible.size:
                whiskers.append(visible.max())

    kl_limit = max(max(whiskers, default=0) * 1.1, 1e-6)

    summaries = pd.concat(
        [summary for _, _, _, summary in datasets],
        ignore_index=True,
    )

    rate_limits = {
        metric: max(
            min(1.0, group["upper"].max() * 1.15),
            0.01,
        )
        for metric, group in summaries.groupby("metric")
    }

    for root, df, effects, summary in datasets:
        print(f"\nGenerating figures: {root}")

        plot_head_maps(effects, root, bound)
        plot_discordance(df, root, scatter_limits)
        plot_disruption(df, root, kl_limit)
        plot_agreement(root)
        plot_rates(summary, root, rate_limits)

    print("\nAll research figures generated.")


if __name__ == "__main__":
    main()
