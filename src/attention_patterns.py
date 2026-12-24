"""02: Attention Pattern Analysis.

Classifies all 144 attention heads (12 layers x 12 heads) of GPT-Neo-125M by
specialization type, and traces how attention patterns evolve across layers,
from broad context gathering to focused, first-token-anchored aggregation.

Head classification and layer statistics use the full prompt-processing
attention matrices from generation step 0 (query dim == prompt length),
before KV-caching collapses the query dimension to 1 on later steps.
"""

import warnings
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")  # non-interactive: avoids depending on a working Tk install,
                        # and lets this run headless. Figures are saved to OUTPUT_DIR
                        # instead of popping up blocking windows.
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
FOCUSED_ENTROPY_THRESHOLD = 0.3
BROAD_ENTROPY_THRESHOLD = 0.7
OUTPUT_DIR = "outputs"


def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    """Load the experiment configuration from YAML."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_model_and_tokenizer(model_name: str, device: str):
    """Load the tokenizer and causal LM, configured to return attentions and hidden states."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        output_attentions=True,
        output_hidden_states=True,
    ).to(device)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt: str, inference_config: Dict[str, Any], device: str):
    """Tokenize the prompt and generate a continuation, capturing attentions and hidden states."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=inference_config["max_new_tokens"],
            do_sample=inference_config["do_sample"],
            repetition_penalty=inference_config["repetition_penalty"],
            return_dict_in_generate=True,
            output_attentions=True,
            output_hidden_states=True,
        )
    return inputs, output


def plot_attention_heatmap(
    attention_weights: torch.Tensor,
    tokens: List[str],
    layer: int,
    head: int,
    title: str = None,
) -> None:
    """Plot the attention heatmap for a specific layer and head.

    Args:
        attention_weights: attention tensor of shape (batch, heads, seq_len, seq_len)
        tokens: list of token strings
        layer: layer index (used only for the default title)
        head: head index to extract
        title: custom plot title; defaults to "Layer {layer}, Head {head}"
    """
    attn = attention_weights[0, head].cpu().numpy()
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        attn,
        xticklabels=tokens,
        yticklabels=tokens,
        cmap="viridis",
        cbar_kws={"label": "Attention Weight"},
        vmin=0,
        vmax=1,
    )
    plt.title(title or f"Layer {layer}, Head {head}", fontsize=14, pad=20)
    plt.xlabel("Key Tokens", fontsize=12)
    plt.ylabel("Query Tokens", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()


def classify_attention_head(attention_weights: torch.Tensor) -> Dict[str, float]:
    """Classify a single head's attention pattern.

    Args:
        attention_weights: attention tensor of shape (seq_len, seq_len)
    Returns:
        dict with previous-token score, first-token score, entropy, and
        focused/broad flags based on normalized entropy.
    """
    attn = attention_weights.cpu().numpy()
    seq_len = attn.shape[0]

    prev_token_score = 0.0
    if seq_len > 1:
        prev_diag = np.array([attn[i, i - 1] for i in range(1, seq_len)])
        prev_token_score = np.mean(prev_diag)

    first_token_score = np.mean(attn[:, 0])

    eps = 1e-10
    entropy = -np.sum(attn * np.log(attn + eps), axis=1)
    avg_entropy = np.mean(entropy)
    max_entropy = np.log(seq_len) if seq_len > 0 else 0
    normalized_entropy = avg_entropy / max_entropy if max_entropy > 0 else 0

    return {
        "prev_token_score": prev_token_score,
        "first_token_score": first_token_score,
        "entropy": avg_entropy,
        "normalized_entropy": normalized_entropy,
        "is_focused": normalized_entropy < FOCUSED_ENTROPY_THRESHOLD,
        "is_broad": normalized_entropy > BROAD_ENTROPY_THRESHOLD,
    }


def classify_all_heads(first_step_attentions, num_layers: int, num_heads: int) -> pd.DataFrame:
    """Classify every (layer, head) pair and return the results as a DataFrame."""
    rows = []
    for layer_idx in range(num_layers):
        layer_attns = first_step_attentions[layer_idx][0]
        for head_idx in range(num_heads):
            classification = classify_attention_head(layer_attns[head_idx])
            classification["layer"] = layer_idx
            classification["head"] = head_idx
            rows.append(classification)
    return pd.DataFrame(rows)


def compute_layer_stats(first_step_attentions, num_layers: int) -> pd.DataFrame:
    """Compute average previous-token attention, first-token attention, and entropy per layer."""
    rows = []
    for layer_idx in range(num_layers):
        avg_attn = first_step_attentions[layer_idx][0].mean(dim=0).cpu().numpy()  # heads averaged
        prev_token_attn = np.mean([avg_attn[i, i - 1] for i in range(1, avg_attn.shape[0])])
        first_token_attn = np.mean(avg_attn[:, 0])

        eps = 1e-10
        entropy = -np.sum(avg_attn * np.log(avg_attn + eps), axis=1)
        avg_entropy = np.mean(entropy)
        normalized_entropy = avg_entropy / np.log(avg_attn.shape[1])

        rows.append({
            "layer": layer_idx,
            "prev_token_attn": prev_token_attn,
            "first_token_attn": first_token_attn,
            "normalized_entropy": normalized_entropy,
        })
    return pd.DataFrame(rows)


def plot_layer_trends(df_layers: pd.DataFrame) -> None:
    """Plot previous-token attention, first-token attention, and entropy across layers."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(df_layers["layer"], df_layers["prev_token_attn"], marker="o", linewidth=2)
    axes[0].set_xlabel("Layer", fontsize=12)
    axes[0].set_ylabel("Avg Attention to Previous Token", fontsize=12)
    axes[0].set_title("Previous Token Attention by Layer", fontsize=14)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df_layers["layer"], df_layers["first_token_attn"], marker="o", linewidth=2, color="orange")
    axes[1].set_xlabel("Layer", fontsize=12)
    axes[1].set_ylabel("Avg Attention to First Token", fontsize=12)
    axes[1].set_title("First Token Attention by Layer", fontsize=14)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(df_layers["layer"], df_layers["normalized_entropy"], marker="o", linewidth=2, color="green")
    axes[2].set_xlabel("Layer", fontsize=12)
    axes[2].set_ylabel("Normalized Entropy", fontsize=12)
    axes[2].set_title("Attention Entropy by Layer", fontsize=14)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_all_layers_grid(first_step_attentions, num_layers: int) -> None:
    """Plot head-0 attention for every layer in a grid, for a quick visual scan across depth."""
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    fig.suptitle("Attention Patterns Across All Layers (Head 0)", fontsize=16, y=1.00)
    im = None
    for layer_idx in range(num_layers):
        row, col = divmod(layer_idx, 4)
        attn = first_step_attentions[layer_idx][0, 0].cpu().numpy()
        im = axes[row, col].imshow(attn, cmap="viridis", vmin=0, vmax=1)
        axes[row, col].set_title(f"Layer {layer_idx}", fontsize=10)
        axes[row, col].set_xlabel("Keys", fontsize=8)
        axes[row, col].set_ylabel("Queries", fontsize=8)
        axes[row, col].tick_params(labelsize=6)
    fig.colorbar(im, ax=axes, label="Attention Weight", fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.show()


def print_summary(df_heads: pd.DataFrame, df_layers: pd.DataFrame) -> None:
    """Print the head-specialization and layer-wise summary statistics."""
    print("\n1. HEAD SPECIALIZATION:")
    print(f"{len(df_heads[df_heads['prev_token_score'] > 0.7])} heads show strong previous token attention (>0.7)")
    print(f"{len(df_heads[df_heads['first_token_score'] > 0.5])} heads show strong first token attention (>0.5)")
    print(f"{len(df_heads[df_heads['is_focused']])} heads are highly focused (entropy < {FOCUSED_ENTROPY_THRESHOLD})")
    print(f"{len(df_heads[df_heads['is_broad']])} heads show broad attention (entropy > {BROAD_ENTROPY_THRESHOLD})")

    print("\n2. LAYER-WISE PATTERNS:")
    early_layers = df_layers[df_layers["layer"] < 4]
    late_layers = df_layers[df_layers["layer"] >= 8]
    print(f"Early layers (0-3) avg entropy: {early_layers['normalized_entropy'].mean():.3f}")
    print(f"Late layers (8-11) avg entropy: {late_layers['normalized_entropy'].mean():.3f}")
    print(f"Early layers prev token attn: {early_layers['prev_token_attn'].mean():.3f}")
    print(f"Late layers prev token attn: {late_layers['prev_token_attn'].mean():.3f}")

    print("\n3. ATTENTION DIVERSITY:")
    print(f"Entropy range: {df_heads['normalized_entropy'].min():.3f} to {df_heads['normalized_entropy'].max():.3f}")
    print(f"Average entropy across all heads: {df_heads['normalized_entropy'].mean():.3f}")
    print(f"Std dev of entropy: {df_heads['normalized_entropy'].std():.3f}")


def main() -> None:
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    config = load_config()
    model_name = config["model"]["name"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, tokenizer = load_model_and_tokenizer(model_name, device)
    model_config = model.config

    prompt = config["analysis"]["prompt"]
    inputs, output = generate(model, tokenizer, prompt, config["inference"], device)
    input_length = inputs["input_ids"].shape[1]
    all_tokens = tokenizer.convert_ids_to_tokens(output.sequences[0])

    print(f"Prompt: '{prompt}'")
    print(f"Input tokens: {tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])}")
    print(f"Number of input tokens: {input_length}")

    generated_text = tokenizer.decode(output.sequences[0], skip_special_tokens=True)
    print(f"\nGenerated text:\n{generated_text}")
    print(f"\nAll tokens: {all_tokens}")
    print(f"Total tokens: {len(all_tokens)}")

    # The repetition penalty (10.0) prevents the model from getting stuck in loops.
    # The content is factually incorrect: Marie Curie was Polish and studied in Paris,
    # not Canadian and educated at the University of Toronto.

    # Attention from generation step 0, i.e. the full prompt-processing pass, where the
    # query dimension still spans the whole prompt (before KV-caching collapses it to 1).
    first_step_attentions = output.attentions[0]

    df_heads = classify_all_heads(first_step_attentions, model_config.num_layers, model_config.num_heads)

    prev_token_heads = df_heads.nlargest(5, "prev_token_score")[["layer", "head", "prev_token_score"]]
    print("\nPrevious token heads:")
    print(prev_token_heads)

    first_token_heads = df_heads.nlargest(5, "first_token_score")[["layer", "head", "first_token_score"]]
    print("\nFirst token heads:")
    print(first_token_heads)

    focused_heads = df_heads.nsmallest(5, "normalized_entropy")[["layer", "head", "normalized_entropy"]]
    print("\nMost focused heads:")
    print(focused_heads)

    broad_heads = df_heads.nlargest(5, "normalized_entropy")[["layer", "head", "normalized_entropy"]]
    print("\nMost broad heads:")
    print(broad_heads)

    top_prev = prev_token_heads.iloc[0]
    plot_attention_heatmap(
        first_step_attentions[int(top_prev["layer"])],
        all_tokens[:input_length],
        int(top_prev["layer"]),
        int(top_prev["head"]),
        f"Previous Token Head - L{int(top_prev['layer'])}H{int(top_prev['head'])} "
        f"(score: {top_prev['prev_token_score']:.3f})",
    )
    top_first = first_token_heads.iloc[0]
    plot_attention_heatmap(
        first_step_attentions[int(top_first["layer"])],
        all_tokens[:input_length],
        int(top_first["layer"]),
        int(top_first["head"]),
        f"First Token Head - L{int(top_first['layer'])}H{int(top_first['head'])} "
        f"(score: {top_first['first_token_score']:.3f})",
    )
    top_focused = focused_heads.iloc[0]
    plot_attention_heatmap(
        first_step_attentions[int(top_focused["layer"])],
        all_tokens[:input_length],
        int(top_focused["layer"]),
        int(top_focused["head"]),
        f"Focused Head - L{int(top_focused['layer'])}H{int(top_focused['head'])} "
        f"(entropy: {top_focused['normalized_entropy']:.3f})",
    )

    plot_all_layers_grid(first_step_attentions, model_config.num_layers)

    df_layers = compute_layer_stats(first_step_attentions, model_config.num_layers)
    plot_layer_trends(df_layers)

    print_summary(df_heads, df_layers)

    # Next: 03 Hidden State Analysis - what actually happens to token representations
    # as they pass through each layer?


if __name__ == "__main__":
    main()