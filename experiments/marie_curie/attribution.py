"""Attribute a factual error in GPT-Neo to input tokens and attention heads."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


def token_id(tokenizer, text):
    """Return the id of a string that must map to exactly one token."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{text!r} is not a single token: {ids}")
    return ids[0]


def logit_diff(logits, target, foil):
    """Return target minus foil logit for the token following the context."""
    return logits[:, -1, target] - logits[:, -1, foil]


def integrated_gradients(model, input_ids, target, foil, steps):
    """Compute signed Integrated Gradients per token from a zero-embedding baseline.

    Returns the attributions and the relative completeness error.
    """
    embeddings = model.get_input_embeddings()(input_ids).detach()
    baseline = torch.zeros_like(embeddings)

    # using midpoints of each interval for a tighter approximation
    alphas = (torch.arange(steps, device=embeddings.device) + 0.5) / steps
    points = (alphas[:, None, None] * embeddings).requires_grad_(True)
    output = logit_diff(model(inputs_embeds=points).logits, target, foil).sum()
    gradients = torch.autograd.grad(output, points)[0]
    attributions = (embeddings * gradients.mean(dim=0)).sum(dim=-1)[0]

    with torch.no_grad():
        ends = [
            logit_diff(model(inputs_embeds=x).logits, target, foil).item()
            for x in (embeddings, baseline)
        ]
    expected = ends[0] - ends[1]
    error = abs(attributions.sum().item() - expected) / max(abs(expected), 1e-8)
    return attributions.tolist(), error


def attention_rollout(attentions):
    """Propagate head-averaged attention through all layers (Abnar and Zuidema, 2020)."""
    size = attentions[0].shape[-1]
    identity = torch.eye(size, device=attentions[0].device)
    rollout = identity

    for layer in attentions:
        # adding the identity for accounting for the residual connection
        matrix = layer[0].mean(dim=0) + identity
        matrix = matrix / matrix.sum(dim=-1, keepdim=True)
        rollout = matrix @ rollout

    return rollout[-1].tolist()


@contextmanager
def replaced_heads(model, heads, values=None, last_only=False):
    """Overwrite the outputs of (layer, head) pairs while the context is active.

    Heads are zeroed unless `values` holds one concatenated head-output vector per
    layer. With `last_only`, only the final position changes.
    """
    head_size = model.config.hidden_size // model.config.num_heads
    by_layer = {}
    for layer, head in heads:
        by_layer.setdefault(layer, []).append(head)

    def make_hook(layer, indices):
        def hook(module, args):
            hidden = args[0].clone()
            position = -1 if last_only else slice(None)
            for head in indices:
                part = slice(head * head_size, (head + 1) * head_size)
                new = 0 if values is None else values[layer][part]
                hidden[:, position, part] = new
            return (hidden,)

        return hook

    handles = [
        model.transformer.h[layer].attn.attention.out_proj.register_forward_pre_hook(
            make_hook(layer, indices)
        )
        for layer, indices in by_layer.items()
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def ablated_metric(model, input_ids, target, foil, heads):
    """Return the logit difference with the given (layer, head) outputs set to zero."""
    with replaced_heads(model, heads):
        return logit_diff(model(input_ids).logits, target, foil).item()


def head_effects(model, input_ids, target, foil):
    """Return the drop in logit difference caused by ablating each head alone."""
    base = ablated_metric(model, input_ids, target, foil, [])
    return [
        [
            base - ablated_metric(model, input_ids, target, foil, [(layer, head)])
            for head in range(model.config.num_heads)
        ]
        for layer in range(model.config.num_layers)
    ]


def analyse_case(model, tokenizer, context, settings):
    """Run every attribution method on one context."""
    target = token_id(tokenizer, settings["target"])
    foil = token_id(tokenizer, settings["foil"])
    device = model.get_input_embeddings().weight.device
    input_ids = tokenizer(context, return_tensors="pt")["input_ids"].to(device)

    with torch.no_grad():
        output = model(input_ids, output_attentions=True)
    probabilities = output.logits[0, -1].softmax(dim=-1)
    top = probabilities.topk(5)

    attributions, error = integrated_gradients(
        model, input_ids, target, foil, settings["ig_steps"]
    )
    last_layer = output.attentions[-1][0].mean(dim=0)[-1]

    return {
        "context": context,
        "tokens": [tokenizer.decode([i]) for i in input_ids[0].tolist()],
        "top_predictions": [
            [tokenizer.decode([i]), p]
            for i, p in zip(top.indices.tolist(), top.values.tolist())
        ],
        "logit_diff": logit_diff(output.logits, target, foil).item(),
        "raw_attention": last_layer.tolist(),
        "attention_rollout": attention_rollout(output.attentions),
        "integrated_gradients": attributions,
        "ig_completeness_error": error,
        "head_effects": head_effects(model, input_ids, target, foil),
    }


def top_heads(effects, k):
    """Return the k heads whose ablation lowers the logit difference most."""
    scored = [
        (value, layer, head)
        for layer, row in enumerate(effects)
        for head, value in enumerate(row)
    ]
    return [(layer, head) for _, layer, head in sorted(scored, reverse=True)[:k]]


def joint_ablation(model, tokenizer, case, settings):
    """Compare ablating the top heads of a case with ablating random head sets."""
    target = token_id(tokenizer, settings["target"])
    foil = token_id(tokenizer, settings["foil"])
    device = model.get_input_embeddings().weight.device
    input_ids = tokenizer(case["context"], return_tensors="pt")["input_ids"].to(device)
    heads = top_heads(case["head_effects"], settings["top_k"])

    every_head = [
        (layer, head)
        for layer in range(model.config.num_layers)
        for head in range(model.config.num_heads)
    ]
    generator = torch.Generator().manual_seed(settings["seed"])
    random_values = []
    for _ in range(settings["random_trials"]):
        order = torch.randperm(len(every_head), generator=generator)[: len(heads)]
        sample = [every_head[i] for i in order.tolist()]
        random_values.append(ablated_metric(model, input_ids, target, foil, sample))

    return {
        "heads": heads,
        "top_logit_diff": ablated_metric(model, input_ids, target, foil, heads),
        "random_logit_diffs": random_values,
    }


def run(model, tokenizer, config):
    """Analyse the main context and its paraphrases."""
    settings = config["attribution"]
    cases = [
        analyse_case(model, tokenizer, context, settings)
        for context in settings["contexts"]
    ]
    return {
        "settings": settings,
        "model": config["model"]["name"],
        "cases": cases,
        "ablation": joint_ablation(model, tokenizer, cases[0], settings),
    }


def main():
    """Load the model, run the analysis and write the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out", type=Path, default=Path("outputs/results.json"))
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    torch.manual_seed(config["attribution"]["seed"])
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
