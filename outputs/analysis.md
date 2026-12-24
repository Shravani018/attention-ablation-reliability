# Exploratory analysis (historical)

**Interpretation superseded:** Neither L6H6 nor L0H5 is established as a factual-error-specific mechanism. See the root README and the Marie Curie case study for the subsequent controls.

Model: `EleutherAI/gpt-neo-125M`. Context: "Marie Curie was a physicist who discovered radium. She was born in the".
Metric: logit(' United') minus logit(' Poland').
It is +6.457, so the model prefers ' United' of the two.

## Model prediction

No repetition penalty is applied.

| Next token | Probability |
|---|---|
| ' United' | 0.106 |
| ' Netherlands' | 0.050 |
| ' town' | 0.040 |
| ' village' | 0.036 |
| ' city' | 0.027 |

## Input attribution

**Invalid attribution:** Integrated Gradients failed the completeness check (21.1% error for this prompt). The values below are retained only as historical diagnostics and must not be interpreted as token contributions.
Positive values raise the metric. Attention columns describe information flow and
are not causal evidence.

| Token | Integrated Gradients | Rollout | Last-layer attention |
|---|---|---|---|
| 'Marie' | -3.211 | 0.914 | 0.244 |
| ' Cur' | -4.987 | 0.004 | 0.014 |
| 'ie' | +4.834 | 0.003 | 0.072 |
| ' was' | +3.930 | 0.016 | 0.025 |
| ' a' | -26.578 | 0.009 | 0.016 |
| ' physicist' | -3.201 | 0.007 | 0.028 |
| ' who' | +47.898 | 0.004 | 0.007 |
| ' discovered' | +3.986 | 0.004 | 0.010 |
| ' rad' | -0.896 | 0.002 | 0.002 |
| 'ium' | -1.283 | 0.002 | 0.009 |
| '.' | -27.417 | 0.015 | 0.031 |
| ' She' | +2.560 | 0.003 | 0.018 |
| ' was' | -20.815 | 0.004 | 0.010 |
| ' born' | -0.883 | 0.005 | 0.035 |
| ' in' | +16.382 | 0.003 | 0.161 |
| ' the' | +16.883 | 0.002 | 0.319 |

## Attention heads

Heads are ranked by zero ablation, one at a time.

| Head | Drop in logit difference |
|---|---|
| L6H6 | +6.652 |
| L0H6 | +4.967 |
| L0H5 | +3.821 |
| L0H2 | +1.747 |
| L1H0 | +1.743 |
| L1H6 | +1.405 |
| L0H11 | +1.230 |
| L5H8 | +0.550 |
| L2H0 | +0.483 |
| L5H6 | +0.432 |

Ablating these 10 heads together gives a logit difference of
+1.749, against a mean of +5.775 over
100 random sets of 10 heads. 8 of 100 random head sets lowered it at least as much, so these heads are not clearly special.

Heads were selected and evaluated on the same context, which favours them.

## Paraphrases

| Context | Logit difference | Shared top-10 heads |
|---|---|---|
| Marie Curie, who discovered radium, was born in the | +7.230 | 6/10 |
| The physicist Marie Curie was born in the | +6.309 | 5/10 |

## Limits

One fact, one small model and zero ablation, which can push activations off
distribution. Head effects do not show how heads connect to one another.
