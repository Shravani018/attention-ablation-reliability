"""Test whether the L6H6 result holds up under stricter conditions."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from attribution import logit_diff, replaced_heads, token_id


def encode(model, tokenizer, text):
    """Tokenize a prompt on the device of the model."""
    device = model.get_input_embeddings().weight.device
    return tokenizer(text, return_tensors="pt")["input_ids"].to(device)


@torch.no_grad()
def predict(model, tokenizer, input_ids, target, foil, heads=()):
    """Summarise the next-token prediction with the given heads zeroed."""
    with replaced_heads(model, heads):
        logits = model(input_ids).logits
    probabilities = logits[0, -1].softmax(dim=-1)
    top = probabilities.topk(5)
    return {
        "logit_diff": logit_diff(logits, target, foil).item(),
        "p_target": probabilities[target].item(),
        "p_foil": probabilities[foil].item(),
        "foil_rank": int((probabilities > probabilities[foil]).sum()) + 1,
        "top": [
            [tokenizer.decode([i]), p]
            for i, p in zip(top.indices.tolist(), top.values.tolist())
        ],
    }


def compare(model, tokenizer, context, target, foil, head):
    """Compare predictions before and after removing one head."""
    input_ids = encode(model, tokenizer, context)
    ids = token_id(tokenizer, target), token_id(tokenizer, foil)
    return {
        "context": context,
        "target": target,
        "foil": foil,
        "full": predict(model, tokenizer, input_ids, *ids),
        "ablated": predict(model, tokenizer, input_ids, *ids, heads=[head]),
    }


@torch.no_grad()
def strongest_wrong_answer(model, tokenizer, context, foil, candidates):
    """Return the candidate, other than the foil, with the highest logit."""
    logits = model(encode(model, tokenizer, context)).logits[0, -1]
    wrong = [text for text in candidates if text != foil]
    return max(wrong, key=lambda text: logits[token_id(tokenizer, text)].item())


def other_people(model, tokenizer, settings):
    """Repeat the single-head test on other birthplaces."""
    head = tuple(settings["head"])
    rows = []
    for name, foil in settings["people"]:
        context = settings["template"].format(name=name)
        target = strongest_wrong_answer(
            model, tokenizer, context, foil, settings["candidates"]
        )
        rows.append(compare(model, tokenizer, context, target, foil, head))
    return rows


@torch.no_grad()
def mean_head_outputs(model, tokenizer, contexts):
    """Average the final-position head outputs of each layer over reference prompts."""
    captured = [[] for _ in range(model.config.num_layers)]

    def make_hook(layer):
        def hook(module, args):
            captured[layer].append(args[0][0, -1].clone())

        return hook

    handles = [
        block.attn.attention.out_proj.register_forward_pre_hook(make_hook(layer))
        for layer, block in enumerate(model.transformer.h)
    ]
    try:
        for context in contexts:
            model(encode(model, tokenizer, context))
    finally:
        for handle in handles:
            handle.remove()
    return [torch.stack(values).mean(dim=0) for values in captured]


@torch.no_grad()
def mean_ablation_effects(model, tokenizer, context, target, foil, references):
    """Return the drop in logit difference when a head takes its reference average.

    Only the final position is replaced, so prompts of any length can be compared.
    """
    input_ids = encode(model, tokenizer, context)
    ids = token_id(tokenizer, target), token_id(tokenizer, foil)
    values = mean_head_outputs(model, tokenizer, references)
    base = logit_diff(model(input_ids).logits, *ids).item()

    def effect(layer, head):
        with replaced_heads(model, [(layer, head)], values, last_only=True):
            return base - logit_diff(model(input_ids).logits, *ids).item()

    return [
        [effect(layer, head) for head in range(model.config.num_heads)]
        for layer in range(model.config.num_layers)
    ]


def run(model, tokenizer, config):
    """Run every follow-up test."""
    settings, main = config["followups"], config["attribution"]
    head = tuple(settings["head"])
    target, foil = main["target"], main["foil"]
    references = [
        settings["template"].format(name=name) for name, _ in settings["people"]
    ]
    return {
        "head": list(head),
        "original_prompts": [
            compare(model, tokenizer, context, target, foil, head)
            for context in main["contexts"]
        ],
        "article_free": [
            compare(
                model, tokenizer, case["context"], case["target"], case["foil"], head
            )
            for case in settings["article_free"]
        ],
        "other_people": other_people(model, tokenizer, settings),
        "mean_ablation": mean_ablation_effects(
            model, tokenizer, main["contexts"][0], target, foil, references
        ),
    }


def main():
    """Load the model, run the follow-ups and write the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out", type=Path, default=Path("outputs/followups.json"))
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    name = config["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, attn_implementation="eager")
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    model.requires_grad_(False)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run(model, tokenizer, config), indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
