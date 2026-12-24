# Interpreting a Factual Error in GPT-Neo-125M

A mechanistic interpretability case study examining factual errors in GPT-Neo-125M through attention head ablation, contrastive logit analysis and prompt variation.

Given the prompt `"Marie Curie was a physicist who discovered radium. She was born in the"`, the model predicts `" United"` over `" Poland"`. Initial experiments identify L6H6 as the most influential attention head under zero ablation. Follow-up experiments reveal that this intervention suppresses both correct and incorrect geographical predictions rather than selectively correcting the factual error.

[Interactive research report](https://shravani018.github.io/interpreting-transformer-hallucinations/)

## Findings

| Finding | Evidence |
|---|---|
| Incorrect next-token prediction | `" United"` ranks first at 10.6%, followed by `" Netherlands"` at 5.0%. |
| L6H6 dominates zero ablation | The contrastive logit difference decreases from 6.46 to −0.19. |
| Zero ablation disrupts geographical predictions | Both target and foil probabilities collapse across all 15 evaluated comparisons. |
| L6H6 is sensitive to the intervention design | Its effect decreases from 6.65 under all-position zero ablation to 0.01 under final-position mean ablation. |
| L0H5 remains influential | Logit difference reductions of 3.82 under zero ablation and 2.65 under mean ablation. |
| Limited evidence for collective head importance | Eight of 100 random ten-head sets produce an effect at least as large as the selected set. |
| Prompt construction introduces grammatical bias | `" United"` is a grammatical continuation after `"the"`; `" Poland"` is not. |

The experiments do not establish L6H6 as a mechanism responsible for the factual error. L0H5 remains a candidate for further investigation.

## Methods

- **Contrastive logit analysis:** Measure the difference between incorrect and factually correct next-token logits.
- **Zero ablation:** Independently suppress each of the 144 attention heads across all token positions.
- **Random-set comparison:** Compare the ten highest-ranked heads against 100 randomly selected sets of equal size.
- **Prompt variation:** Repeat the analysis across paraphrases, article-free constructions and prompts concerning eight additional scientists.
- **Mean ablation:** Replace each head's output at the final token position with its average activation across eight reference prompts.
- **Probability analysis:** Examine absolute token probabilities and prediction rankings alongside contrastive logit differences.

Integrated Gradients was also evaluated but failed its completeness check, with relative errors ranging from 21% to 545%. Its attribution results are therefore excluded from the interpretation.

## Exploratory Analysis

Notebooks 01–03 examine model architecture, attention distributions and hidden-state representations. These analyses are descriptive and do not establish causal relationships.

The final hidden state in Notebook 03 includes the model's final layer normalisation, accounting for its discontinuity relative to preceding layers.

## Reproducibility

```bash
pip install -r requirements.txt
pytest
python experiments/marie_curie/attribution.py
```

The attribution script writes its results to `outputs/results.json`.

## Limitations

- The analysis covers one model and a limited set of biographical prompts.
- The original contrastive comparison confounds factual preference with grammatical compatibility.
- Zero and mean ablation differ in both replacement value and intervention position, preventing direct isolation of either factor.
- Head selection and evaluation use the same primary prompt.
- No activation or path patching is performed to establish a complete causal circuit.

Further work requires grammatically matched prompts, position-matched ablation experiments and targeted investigation of L0H5.

## References

- Sundararajan et al. (2017). *Axiomatic Attribution for Deep Networks.*
- Abnar and Zuidema (2020). *Quantifying Attention Flow in Transformers.*
- Jain and Wallace (2019). *Attention is not Explanation.*
## Candidate-head validation

Run `python experiments/marie_curie/head_validation.py` to compare L0H5 and L6H6 under all-position zero ablation, final-position zero ablation and final-position mean ablation. The script records absolute probabilities, foil rank, top-five predictions and contrastive effects for the original and article-free prompts. Reference prompts match the presence or absence of the final article. Results are written to `outputs/head_validation.json` and are not yet evaluated. This experiment does not establish a causal circuit or factual specificity.
