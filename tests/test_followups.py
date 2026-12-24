"""Tests for the follow-up experiments on the small random model."""

import pytest
import torch

import attribution
import followups
from test_attribution import Tokenizer, model  # noqa: F401


def test_patching_a_head_with_its_own_output_changes_nothing(model):
    tokenizer = Tokenizer()
    effects = followups.mean_ablation_effects(
        model, tokenizer, "a b c", "x", "y", ["a b c"]
    )
    assert max(abs(v) for row in effects for v in row) == pytest.approx(0, abs=1e-5)


def test_ablation_is_temporary(model):
    ids = torch.tensor([[1, 2, 3]])
    before = model(ids).logits
    with attribution.replaced_heads(model, [(0, 0)]):
        assert not torch.equal(model(ids).logits, before)
    assert torch.equal(model(ids).logits, before)


def test_run(model):
    config = {
        "attribution": {"contexts": ["a b c"], "target": "x", "foil": "y"},
        "followups": {
            "head": [1, 0],
            "article_free": [{"context": "d e", "target": "x", "foil": "y"}],
            "people": [["f", "y"], ["g", "z"]],
            "template": "born {name}",
            "candidates": ["x", "y", "z"],
        },
    }
    results = followups.run(model, Tokenizer(), config)
    assert len(results["other_people"]) == 2
    assert all(row["target"] != row["foil"] for row in results["other_people"])
    assert len(results["mean_ablation"]) == 2
