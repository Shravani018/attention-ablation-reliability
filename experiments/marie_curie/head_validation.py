"""Compare candidate heads under position-matched interventions."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from attribution import replaced_heads, token_id
from followups import encode, mean_head_outputs


@torch.no_grad()
def evaluate(model, tokenizer, context, target, foil, heads, values=None,
             last_only=False):
    """Measure contrastive preference and absolute prediction quality."""
    ids = encode(model, tokenizer, context)
    target_id, foil_id = (token_id(tokenizer, text) for text in (target, foil))
    with replaced_heads(model, heads, values, last_only=last_only):
        logits = model(ids).logits[0, -1].float()
    probabilities = logits.softmax(dim=-1)
    top = probabilities.topk(5)
    return {
        "logit_diff": (logits[target_id] - logits[foil_id]).item(),
        "p_target": probabilities[target_id].item(),
        "p_foil": probabilities[foil_id].item(),
        "foil_rank": int((logits > logits[foil_id]).sum()) + 1,
        "top": [[tokenizer.decode([i]), p] for i, p in
                zip(top.indices.tolist(), top.values.tolist())],
    }


def run(model, tokenizer, config):
    """Evaluate candidate heads on matched and original prompts."""
    settings = config["followups"]
    main = config["attribution"]
    cases = [dict(context=c, target=main["target"], foil=main["foil"])
             for c in main["contexts"]] + settings["article_free"]
    rows = []
    for case in cases:
        context = case["context"]
        suffix = "the" if context.endswith(" the") else ""
        references = [f"The scientist {name} was born in {suffix}".rstrip()
                      for name, _ in settings["people"]]
        values = mean_head_outputs(model, tokenizer, references)
        baseline = evaluate(model, tokenizer, **case, heads=[])
        for head in [(0, 5), (6, 6)]:
            for mode, replacement, last_only in [
                ("zero_all", None, False),
                ("zero_final", None, True),
                ("mean_final", values, True),
            ]:
                result = evaluate(model, tokenizer, **case, heads=[head],
                                  values=replacement, last_only=last_only)
                rows.append({**case, "head": list(head), "mode": mode,
                             "baseline": baseline, "intervention": result,
                             "effect": baseline["logit_diff"] - result["logit_diff"]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--out", type=Path,
                        default=Path("outputs/head_validation.json"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    name = config["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, attn_implementation="eager")
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    model.requires_grad_(False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run(model, tokenizer, config), indent=2),
                        encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
