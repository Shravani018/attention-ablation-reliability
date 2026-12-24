"""03: Hidden State Trajectory Analysis.

Builds on the attention patterns from notebook 02 to analyze how token
representations evolve geometrically (norm, direction, distance) across
GPT-Neo-125M's 13 hidden-state layers (embedding + 12 transformer blocks).
"""

import os
import warnings
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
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


def extract_token_trajectories(hidden_states, step_idx: int = 0) -> torch.Tensor:
    """Stack per-layer hidden states into a single (tokens, layers, hidden_size) tensor.

    Args:
        hidden_states: tuple of length num_steps, each a tuple of length num_layers
            of tensors shaped (batch_size, seq_len, hidden_size)
        step_idx: generation step to analyze (0 = initial prompt pass)
    Returns:
        trajectories of shape (num_tokens, num_layers, hidden_size)
    """
    step_hidden_states = hidden_states[step_idx]
    return torch.stack([layer[0] for layer in step_hidden_states], dim=1)


def compute_trajectory_metrics(trajectories: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Compute geometric properties of representation trajectories, vectorized over tokens.

    Args:
        trajectories: shape (num_tokens, num_layers, hidden_size)
    Returns:
        dict with 'norms' (tokens, layers), 'cos_similarity' and 'distances'
        (tokens, layers - 1), for consecutive-layer transitions.
    """
    norms = torch.norm(trajectories, p=2, dim=2)
    current, nxt = trajectories[:, :-1, :], trajectories[:, 1:, :]
    cos_sim = F.cosine_similarity(current, nxt, dim=2)
    distances = torch.norm(current - nxt, p=2, dim=2)
    return {"norms": norms, "cos_similarity": cos_sim, "distances": distances}


def compute_layer_similarity_matrix(trajectories: torch.Tensor) -> torch.Tensor:
    """Compute pairwise cosine similarity between layers' average representations.

    Args:
        trajectories: shape (num_tokens, num_layers, hidden_size)
    Returns:
        (num_layers, num_layers) cosine similarity matrix
    """
    layer_avg_reps = trajectories.mean(dim=0)          # (num_layers, hidden_size)
    normed = F.normalize(layer_avg_reps, dim=1)
    return normed @ normed.T


def plot_norm_evolution(metrics: Dict[str, torch.Tensor], num_tokens: int, num_layers: int) -> None:
    """Plot per-token norm growth across layers, plus a heatmap over all tokens."""
    token_indices = [0, num_tokens // 2, num_tokens - 1]
    token_labels = ["First token", "Middle token", "Last token"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for idx, label in zip(token_indices, token_labels):
        axes[0].plot(range(num_layers), metrics["norms"][idx].cpu().numpy(),
                     marker="o", linewidth=2, label=label)
    axes[0].set_xlabel("Layer", fontsize=12)
    axes[0].set_ylabel("L2 Norm", fontsize=12)
    axes[0].set_title("Representation Norm Growth Across Layers", fontsize=14, fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    im = axes[1].imshow(metrics["norms"].cpu().numpy(), aspect="auto", cmap="viridis")
    axes[1].set_xlabel("Layer", fontsize=12)
    axes[1].set_ylabel("Token Index", fontsize=12)
    axes[1].set_title("Norm Heatmap: All Tokens Across Layers", fontsize=14, fontweight="bold")
    plt.colorbar(im, ax=axes[1], label="L2 Norm")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/03_Norm_Evolution.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.show()


def plot_cosine_similarity(metrics: Dict[str, torch.Tensor], num_tokens: int, num_layers: int) -> None:
    """Plot per-token and average cosine similarity between consecutive layers."""
    token_indices = [0, num_tokens // 2, num_tokens - 1]
    token_labels = ["First token", "Middle token", "Last token"]
    num_transitions = num_layers - 1

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for idx, label in zip(token_indices, token_labels):
        axes[0].plot(range(num_transitions), metrics["cos_similarity"][idx].cpu().numpy(),
                     marker="o", linewidth=2, label=label)
    axes[0].axhline(y=0.5, color="red", linestyle="--", alpha=0.5, label="Similarity threshold")
    axes[0].set_xlabel("Layer Transition (L -> L+1)", fontsize=12)
    axes[0].set_ylabel("Cosine Similarity", fontsize=12)
    axes[0].set_title("Representation Direction Stability", fontsize=14, fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([-0.1, 1.0])

    avg_cos_sim = metrics["cos_similarity"].mean(dim=0).cpu().numpy()
    std_cos_sim = metrics["cos_similarity"].std(dim=0).cpu().numpy()
    axes[1].plot(range(num_transitions), avg_cos_sim, marker="o", linewidth=2, color="purple")
    axes[1].fill_between(range(num_transitions), avg_cos_sim - std_cos_sim, avg_cos_sim + std_cos_sim,
                          alpha=0.3, color="purple")
    axes[1].axhline(y=0.5, color="red", linestyle="--", alpha=0.5)
    axes[1].set_xlabel("Layer Transition", fontsize=12)
    axes[1].set_ylabel("Average Cosine Similarity", fontsize=12)
    axes[1].set_title("Overall Direction Stability (Mean +/- Std)", fontsize=14, fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/03_Cosine_Similarity.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.show()

    print(f"\nMean cosine similarity across layers: {avg_cos_sim.mean():.3f}")
    print(f"Layers with high stability (>0.8): {(avg_cos_sim > 0.8).sum()} / {num_transitions}")
    print(f"Layers with major direction shifts (<0.5): {(avg_cos_sim < 0.5).sum()} / {num_transitions}")


def plot_layer_distances(metrics: Dict[str, torch.Tensor], num_layers: int) -> None:
    """Plot mean +/- std Euclidean distance between consecutive layers."""
    num_transitions = num_layers - 1
    avg_distance = metrics["distances"].mean(dim=0).cpu().numpy()
    std_distance = metrics["distances"].std(dim=0).cpu().numpy()

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(range(num_transitions), avg_distance, alpha=0.7, color="steelblue",
           yerr=std_distance, capsize=5, label="Mean +/- Std")
    ax.set_xlabel("Layer Transition (L -> L+1)", fontsize=12)
    ax.set_ylabel("Euclidean Distance", fontsize=12)
    ax.set_title("Representation Change Magnitude Between Layers", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/03_Layer_Distances.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.show()

    sorted_layers = np.argsort(avg_distance)[::-1]
    print("\nLayers with largest representation changes:")
    for i, layer in enumerate(sorted_layers[:5]):
        print(f"  {i + 1}. Layer {layer} to {layer + 1}: {avg_distance[layer]:.3f}")


def plot_layer_similarity_matrix(layer_similarity: torch.Tensor, num_layers: int) -> None:
    """Plot the pairwise layer representation similarity matrix as a heatmap."""
    plt.figure(figsize=(10, 8))
    sns.heatmap(layer_similarity.cpu().numpy(), annot=True, fmt=".2f", cmap="coolwarm",
                xticklabels=range(num_layers), yticklabels=range(num_layers), vmin=-1, vmax=1)
    plt.xlabel("Layer", fontsize=12)
    plt.ylabel("Layer", fontsize=12)
    plt.title("Layer Representation Similarity Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/03_Layer_Similarity_Matrix.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.show()


def main() -> None:
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    config = load_config()
    model_name = config["model"]["name"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, tokenizer = load_model_and_tokenizer(model_name, device)

    prompt = config["analysis"]["prompt"]
    inputs, output = generate(model, tokenizer, prompt, config["inference"], device)
    input_length = inputs["input_ids"].shape[1]

    print(f"Prompt: '{prompt}'")
    print(f"Input tokens: {tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])}")
    print(f"Number of input tokens: {input_length}")

    generated_text = tokenizer.decode(output.sequences[0])
    print(f"\nGenerated text:\n{generated_text}")
    print(f"\nGeneration steps: {len(output.hidden_states)}")
    print(f"Layers per step: {len(output.hidden_states[0])}")

    trajectories = extract_token_trajectories(output.hidden_states)
    num_tokens, num_layers, hidden_size = trajectories.shape
    print(f"\nTrajectory shape: {trajectories.shape}")
    print(f"Tracking {num_tokens} tokens x {num_layers} layers x {hidden_size} dimensions")

    metrics = compute_trajectory_metrics(trajectories)
    print("\nMetrics computed:")
    print(f"  Norms shape: {metrics['norms'].shape}")
    print(f"  Cosine similarity shape: {metrics['cos_similarity'].shape}")
    print(f"  Distances shape: {metrics['distances'].shape}")

    plot_norm_evolution(metrics, num_tokens, num_layers)
    # Norm growth: the first token explodes in norm around layer 6, plateaus through
    # layers 6-9, then collapses sharply by layer 12; content tokens grow smoothly and
    # monotonically throughout. This matches notebook 02's first-token-anchor finding.

    plot_cosine_similarity(metrics, num_tokens, num_layers)
    # Direction stability: near-perfect cosine similarity through the middle layers,
    # with sharp shifts only at the 0->1 (embedding) and second-to-last->last (output
    # projection) boundaries.

    plot_layer_distances(metrics, num_layers)
    # Euclidean distance confirms the same three-phase structure: large restructuring
    # at the boundaries, minimal change in the stable middle layers.

    layer_similarity = compute_layer_similarity_matrix(trajectories)
    plot_layer_similarity_matrix(layer_similarity, num_layers)
    # Middle layers form one broad high-similarity block; the embedding layer and the
    # final layer are geometrically distinct from the rest and from each other.

    # Next: 04 Attribution Analysis - notebooks 01-03 revealed WHERE (attention), HOW
    # MUCH (norms), and WHAT STRUCTURE (geometry) the model uses, but not WHY specific
    # outputs emerge. Notebook 04 uses Raw Attention, Attention Rollout, and Integrated
    # Gradients, backed by head ablation, to identify what's actually causally
    # responsible for the hallucinated continuation.


if __name__ == "__main__":
    main()