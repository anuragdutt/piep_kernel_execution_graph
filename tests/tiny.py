"""Tiny random models of the four types we use, saved like published ones, so that tests run in seconds."""
import torch
from transformers import (AutoModelForCausalLM, LlamaConfig, MistralConfig, MixtralConfig, Qwen3Config)

SIZES = dict(vocab_size=500, hidden_size=128, intermediate_size=256, num_hidden_layers=4, num_attention_heads=8,
             max_position_embeddings=256, tie_word_embeddings=False, rms_norm_eps=1e-5)
CONFIGS = {
    "llama": lambda: LlamaConfig(**SIZES, num_key_value_heads=8),
    "mistral": lambda: MistralConfig(**SIZES, num_key_value_heads=4, sliding_window=None, head_dim=32),
    "mixtral": lambda: MixtralConfig(**SIZES, num_key_value_heads=4, sliding_window=None, num_local_experts=8,
                                     num_experts_per_tok=2),
    "qwen3": lambda: Qwen3Config(**SIZES, num_key_value_heads=4, head_dim=16),
}


def save(kind, folder):
    """Writes the model to `folder` and returns it in FP32 with transformers' plain attention."""
    torch.manual_seed(7)
    model = AutoModelForCausalLM.from_config(CONFIGS[kind](), attn_implementation="eager").float().eval()
    model.config.torch_dtype = torch.float32
    model.save_pretrained(folder)
    return model
