"""Turn attribution results into a Markdown analysis and an interactive page."""

import argparse
import html
import json
from pathlib import Path

import plotly.graph_objects as go

from attribution import top_heads


def table(header, rows):
    """Format a Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def analysis(results):
    """Write the findings, stating only what the numbers support."""
    settings, case = results["settings"], results["cases"][0]
    ablation = results["ablation"]
    k = len(ablation["heads"])
    random_values = ablation["random_logit_diffs"]
    random_mean = sum(random_values) / len(random_values)
    beaten = sum(value <= ablation["top_logit_diff"] for value in random_values)

    predictions = table(
        ["Next token", "Probability"],
        [[repr(token), f"{p:.3f}"] for token, p in case["top_predictions"]],
    )
    tokens = table(
        ["Token", "Integrated Gradients", "Rollout", "Last-layer attention"],
        [
            [repr(token), f"{ig:+.3f}", f"{roll:.3f}", f"{raw:.3f}"]
            for token, ig, roll, raw in zip(
                case["tokens"],
                case["integrated_gradients"],
                case["attention_rollout"],
                case["raw_attention"],
            )
        ],
    )
    heads = table(
        ["Head", "Drop in logit difference"],
        [
            [f"L{layer}H{head}", f"{case['head_effects'][layer][head]:+.3f}"]
            for layer, head in ablation["heads"]
        ],
    )
    main_heads = set(top_heads(case["head_effects"], k))
    paraphrases = table(
        ["Context", "Logit difference", f"Shared top-{k} heads"],
        [
            [
                other["context"],
                f"{other['logit_diff']:+.3f}",
                f"{len(main_heads & set(top_heads(other['head_effects'], k)))}/{k}",
            ]
            for other in results["cases"][1:]
        ],
    )

    preference = settings["target"] if case["logit_diff"] > 0 else settings["foil"]
    if beaten == 0:
        verdict = "Every random head set left a higher logit difference."
    else:
        verdict = (
            f"{beaten} of {len(random_values)} random head sets lowered it at least "
            "as much, so these heads are not clearly special."
        )

    return f"""# Analysis

Model: `{results['model']}`. Context: "{case['context']}".
Metric: logit({settings['target']!r}) minus logit({settings['foil']!r}).
It is {case['logit_diff']:+.3f}, so the model prefers {preference!r} of the two.

## Model prediction

No repetition penalty is applied.

{predictions}

## Input attribution

Integrated Gradients completeness error: {case['ig_completeness_error']:.1%}.
Positive values raise the metric. Attention columns describe information flow and
are not causal evidence.

{tokens}

## Attention heads

Heads are ranked by zero ablation, one at a time.

{heads}

Ablating these {k} heads together gives a logit difference of
{ablation['top_logit_diff']:+.3f}, against a mean of {random_mean:+.3f} over
{len(random_values)} random sets of {k} heads. {verdict}

Heads were selected and evaluated on the same context, which favours them.

## Paraphrases

{paraphrases}

## Limits

One fact, one small model and zero ablation, which can push activations off
distribution. Head effects do not show how heads connect to one another.
"""


def page(results, text):
    """Build an HTML page holding the head-effect heatmap and the analysis."""
    effects = results["cases"][0]["head_effects"]
    figure = go.Figure(
        go.Heatmap(z=effects, colorscale="RdBu", zmid=0, colorbar={"title": "Drop"})
    )
    figure.update_layout(
        title="Effect of ablating each head",
        xaxis_title="Head",
        yaxis_title="Layer",
    )
    heatmap = figure.to_html(full_html=False, include_plotlyjs="cdn")
    return (
        '<!doctype html><meta charset="utf-8"><title>Attribution analysis</title>'
        f"{heatmap}<pre style='white-space:pre-wrap'>{html.escape(text)}</pre>"
    )


def main():
    """Read the results and write the analysis and page."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("outputs/results.json"))
    args = parser.parse_args()

    results = json.loads(args.results.read_text())
    text = analysis(results)
    Path("outputs/analysis.md").write_text(text, encoding="utf-8")
    Path("docs/index.html").write_text(page(results, text), encoding="utf-8")
    print("Wrote outputs/analysis.md and docs/index.html")


if __name__ == "__main__":
    main()
