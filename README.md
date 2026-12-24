# When Does Attention Head Ablation Mislead Factual Attribution?

An empirical investigation of intervention reliability in GPT-Neo-125M using CounterFact. The study examines whether improvements in contrastive logits reflect better factual recall or disruption of next-token prediction.

[Research report](https://shravani018.github.io/interpreting-transformer-hallucinations/)

## Motivation

The investigation began with an incorrect prediction concerning Marie Curie's birthplace. Zeroing attention head L6H6 reversed the model's preference for "United" over "Poland", but substantially reduced the probability of both answers. Mean replacement produced negligible effects, while further experiments revealed sensitivity to prompt construction and intervention position.

The original hypothesis was therefore withdrawn. The study instead examines how frequently attention head ablation produces misleading evidence of factual improvement.

## Experimental design

The study uses GPT-Neo-125M and 200 CounterFact records across five factual relations, partitioned into independent reference, discovery and evaluation sets.

| Partition | Facts | Heads | Interventions |
|---|---:|---:|---:|
| Reference | 50 | 144 | — |
| Discovery | 50 | 144 | 57,600 |
| Held-out evaluation | 100 | 26 | 20,800 |
| Total | 200 | | 78,400 |

Each discovery and evaluation fact has two prompt formulations. The primary rate analysis uses the original prompts only, comprising 28,800 discovery and 10,400 held-out interventions (39,200 total). Median KL and ranking correlations reported here also use primary prompts.

Four intervention conditions independently vary the replacement value and intervention position:

- Zero replacement at all token positions.
- Zero replacement at the final token position.
- Reference-mean replacement at all token positions.
- Reference-mean replacement at the final token position.

Thirteen heads are selected from the union of the five highest mean-score effects per intervention condition. Held-out evaluation compares these heads with thirteen control heads.

## Discovery results

| Intervention | Discordance | Correction | Degradation | Median KL |
|---|---:|---:|---:|---:|
| Zero, all positions | 35.05% | 0.325% | 24.77% | 0.01095 |
| Zero, final position | 32.36% | 0.251% | 16.67% | 0.00490 |
| Mean, all positions | 30.82% | 0.148% | 15.74% | 0.00451 |
| Mean, final position | 19.55% | 0.015% | 4.63% | 0.00104 |

Between 19.55% and 35.05% of favourable contrastive changes coincide with a reduction in correct-token probability.

All-position zero ablation produces the greatest median distributional disruption. Head rankings also depend on intervention design: Spearman correlation between all-position zero and final-position mean ablation is 0.169.

## Held-out evaluation

The discrepancy between relative and absolute factual improvement persists on independent factual records.

### Discordance

| Intervention | Discovery | Selected heads | Control heads |
|---|---:|---:|---:|
| Zero, all positions | 35.05% | 30.39% | 34.93% |
| Zero, final position | 32.36% | 29.76% | 31.70% |
| Mean, all positions | 30.82% | 28.25% | 26.05% |
| Mean, final position | 19.55% | 28.15% | 7.00% |

Final-position mean ablation produces substantially lower discordance among control heads than selected heads. Its lower aggregate discovery rate does not establish uniformly reliable attribution.

### Factual correction and degradation

| Intervention | Selected correction | Selected degradation | Control correction | Control degradation |
|---|---:|---:|---:|---:|
| Zero, all positions | 1.69% | 16.24% | 0.76% | 25.64% |
| Zero, final position | 1.44% | 9.40% | 0.25% | 12.82% |
| Mean, all positions | 1.10% | 7.69% | 0.76% | 16.24% |
| Mean, final position | 0.59% | 0.00% | 0.08% | 0.85% |

Actual top-1 factual correction remains uncommon. Correction and degradation are conditional on different baseline populations and should not be interpreted as directly interchangeable rates.

## Findings

- Contrastive logit improvement is insufficient evidence of improved factual recall.
- The discrepancy persists across intervention conditions and held-out factual records.
- Zero replacement produces greater median distributional disruption than position-matched mean replacement.
- Mean replacement reduces disruption but does not consistently eliminate misleading attribution.
- Attention head importance depends on intervention design.

The results support evaluating causal interventions through complementary metrics rather than relying exclusively on contrastive logit differences. They do not establish a hallucination-specific attention head or a complete factual recall circuit.

## Methods

The contrastive score is the correct-token logit minus the foil-token logit. Intervention effects are measured relative to the unmodified model.

Discordance is the proportion of interventions with contrastive improvement greater than 0.1 logits for which correct-token probability decreases by more than 0.000001.

Evaluation additionally tracks:

- Absolute correct-token probability and rank.
- Top-1 factual correction and degradation.
- KL divergence from the baseline next-token distribution.
- Spearman correlation between intervention-specific head rankings.

Correction and degradation are conditional on incorrect and correct baseline top-1 predictions, respectively. All reported rates describe intervention outcomes rather than percentages of facts.

Uncertainty intervals use 1,000 fact-level bootstrap resamples to account for dependence between interventions on the same factual record.

## Reproduce

```bash
pip install -r requirements.txt
pytest -q

# Prepare factual records
python src/dataset.py

# Exhaustive discovery
python src/evaluate.py --out outputs/discovery.jsonl --paraphrase

# Analyse discovery and select heads
python src/analyse.py outputs/discovery.jsonl --out outputs/discovery --select

# Held-out evaluation
python src/evaluate.py --split evaluation --heads outputs/discovery/heads.json --out outputs/evaluation.jsonl --paraphrase

# Analyse held-out results
python src/analyse.py outputs/evaluation.jsonl --out outputs/evaluation

# Generate figures with shared scales
python src/visualise.py outputs/discovery outputs/evaluation
```

Figure generation uses the non-interactive Matplotlib Agg backend.

## Repository

```text
interpreting-transformer-hallucinations/
├── src/
│   ├── dataset.py
│   ├── evaluate.py
│   ├── metrics.py
│   ├── analyse.py
│   ├── visualise.py
│   ├── model_internals.py
│   ├── attention_patterns.py
│   └── hidden_states.py
├── experiments/
│   └── marie_curie/
├── notebooks/
├── tests/
├── outputs/
│   ├── discovery/
│   └── evaluation/
├── docs/
│   └── index.html
├── config.yaml
├── requirements.txt
├── pytest.ini
├── .gitignore
└── README.md
```

The original Marie Curie investigation is retained separately to document the progression from the exploratory hypothesis to the systematic study.

Published summary statistics, head effects, ranking correlations and scientific figures are retained in the repository. The exact dataset manifest (`data/facts.json`) and compressed observations (`outputs/*/observations.csv.gz`) should also be tracked for reproducibility. Raw JSONL logs and uncompressed observations are excluded.

## Limitations

- The investigation covers one small language model and a limited sample of factual associations.
- Only 3 of 50 discovery and 9 of 100 held-out primary prompts have correct baseline top-1 predictions, limiting the reliability of degradation estimates.
- Discovery and held-out evaluation use different sets of heads. Aggregate differences cannot isolate dataset generalisation effects.
- Bootstrap intervals account for fact-level dependence but not all uncertainty arising from head selection and control sampling.
- Dedicated paraphrase stability analysis and threshold sensitivity analysis remain outside the reported scope.
- Mean replacement is an artificial intervention and is not guaranteed to preserve natural computation.
- No activation or path patching is performed to establish a complete causal circuit.

## References

- Meng, K., Bau, D., Andonian, A., and Belinkov, Y. (2022). [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262). NeurIPS.
- Zhang, F., and Nanda, N. (2024). [Towards Best Practices of Activation Patching in Language Models: Metrics and Methods](https://arxiv.org/abs/2309.16042). ICLR.
- Heimersheim, S., and Nanda, N. (2024). [How to Use and Interpret Activation Patching](https://arxiv.org/abs/2404.15255). arXiv.
- Wang, K. R., et al. (2023). [Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small](https://arxiv.org/abs/2211.00593). ICLR.
- Jain, S., and Wallace, B. C. (2019). [Attention is not Explanation](https://arxiv.org/abs/1902.10186). NAACL.
- Sundararajan, M., Taly, A., and Yan, Q. (2017). [Axiomatic Attribution for Deep Networks](https://arxiv.org/abs/1703.01365). ICML.
