"""Tests on a small random GPT-Neo, so no download is needed."""

import pytest
import torch
from transformers import GPTNeoConfig, GPTNeoForCausalLM

import attribution


class Tokenizer:
    """Map each word to an integer."""

    def encode(self, text, add_special_tokens=False):
        return [sum(map(ord, word)) % 97 for word in text.split()]

    def decode(self, ids):
        return f"t{ids[0]}"

    def __call__(self, text, return_tensors="pt"):
        return {"input_ids": torch.tensor([self.encode(text)])}


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = GPTNeoConfig(
        vocab_size=97,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        attention_types=[[["global", "local"], 1]],
        window_size=8,
        attn_implementation="eager",
    )
    return GPTNeoForCausalLM(config).eval().requires_grad_(False)


@pytest.fixture
def config():
    return {
        "model": {"name": "tiny"},
        "attribution": {
            "contexts": ["a b c d", "e f g"],
            "target": "x",
            "foil": "y",
            "ig_steps": 128,
            "top_k": 2,
            "random_trials": 3,
            "seed": 0,
        },
    }


def test_integrated_gradients_is_complete(model):
    ids = torch.tensor([[1, 2, 3, 4]])
    _, error = attribution.integrated_gradients(model, ids, 5, 6, steps=256)
    assert error < 0.02


def test_rollout_is_a_distribution_over_tokens(model):
    with torch.no_grad():
        output = model(torch.tensor([[1, 2, 3]]), output_attentions=True)
    rollout = attribution.attention_rollout(output.attentions)
    assert sum(rollout) == pytest.approx(1.0, abs=1e-5)


def test_ablation_changes_output_and_removes_hooks(model):
    ids = torch.tensor([[1, 2, 3, 4]])
    base = attribution.ablated_metric(model, ids, 5, 6, [])
    every_head = [(layer, head) for layer in range(2) for head in range(4)]
    assert attribution.ablated_metric(model, ids, 5, 6, every_head) != base
    assert attribution.ablated_metric(model, ids, 5, 6, []) == base


def test_metric_predicts_the_token_after_the_context(model):
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        logits = model(ids).logits
    expected = (logits[0, 2, 5] - logits[0, 2, 6]).item()
    assert attribution.ablated_metric(model, ids, 5, 6, []) == pytest.approx(expected)


def test_multi_token_target_is_rejected():
    with pytest.raises(ValueError):
        attribution.token_id(Tokenizer(), "two words")


def test_end_to_end(model, config):
    results = attribution.run(model, Tokenizer(), config)
    assert len(results["cases"]) == 2
    assert len(results["ablation"]["heads"]) == 2
    assert len(results["ablation"]["random_logit_diffs"]) == 3
