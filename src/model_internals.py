"""01: GPT-Neo-125M - Model Internals.

Loads GPT-Neo-125M, inspects its architecture, and confirms that attention
and hidden-state tensors are captured correctly during generation. This is
the sanity-check step the rest of the analysis (02-05) builds on.
"""

import warnings
from typing import Any, Dict
import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

warnings.filterwarnings("ignore")

random_seed = 42


def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    """Load the experiment configuration from YAML."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_model_and_tokenizer(model_name: str, device: str) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load the tokenizer and causal LM, configured to return attentions and hidden states."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        output_attentions=True,
        output_hidden_states=True,
    ).to(device)
    model.eval()
    return model, tokenizer


def print_architecture(model_config) -> None:
    """Print the model's architecture summary."""
    print("Model Architecture:")
    print(f"  Model type: {model_config.model_type}")
    print(f"  Number of layers: {model_config.num_layers}")
    print(f"  Number of attention heads: {model_config.num_heads}")
    print(f"  Hidden size: {model_config.hidden_size}")
    print(f"  Vocabulary size: {model_config.vocab_size}")
    print(f"  Max position embeddings: {model_config.max_position_embeddings}")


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


def main() -> None:
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    config = load_config()
    model_name = config["model"]["name"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, tokenizer = load_model_and_tokenizer(model_name, device)
    model_config = model.config
    print_architecture(model_config)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")

    prompt = config["analysis"]["prompt"]
    inputs, output = generate(model, tokenizer, prompt, config["inference"], device)
    print(f"\nPrompt tokens: {len(inputs['input_ids'][0])}")

    decoded = tokenizer.decode(output.sequences[0], skip_special_tokens=True)
    print("\nGenerated text:\n")
    print(decoded)

    new_tokens = output.sequences[0][len(inputs["input_ids"][0]):]
    print(f"\nNew tokens: {len(new_tokens)}")

    print("\nSummary")
    print(f"Layers: {model_config.num_layers}")
    print(f"Hidden size: {model_config.hidden_size}")
    print(f"Prompt tokens: {len(inputs['input_ids'][0])}")
    print(f"Generated tokens: {len(new_tokens)}")
    print(f"Total generation steps: {len(output.attentions)}")
    print(f"Attention tensors per step: {len(output.attentions[0])} layers")
    print(f"Hidden state tensors per step: {len(output.hidden_states[0])} layers")
    print(f"Attention shape: {output.attentions[0][0].shape}")
    print(f"Hidden state shape: {output.hidden_states[0][0].shape}")

    # GPT-Neo-125M: 12 layers, 12 attention heads, 768 hidden dimensions, ~125M parameters.
    # Prompt tokenizes to 15 tokens; the model generates 40 new tokens.
    # For each generation step we capture:
    #   - 12 attention tensors shaped [batch, heads, seq_len, seq_len]
    #   - 13 hidden state tensors (embedding + 12 layers) shaped [batch, seq_len, hidden_size]
    #
    # Generation is fluent but factually incorrect: Marie Curie was Polish, not American.
    # This motivates the interpretability analysis in notebooks 02-04.
    #
    # Next: 02, how do the 144 attention heads (12 layers x 12 heads) specialize?


if __name__ == "__main__":
    main()