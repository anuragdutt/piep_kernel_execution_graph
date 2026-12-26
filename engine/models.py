"""The paper's models: sizes from config.json, and weights read piece by piece from the Hugging Face cache."""
import glob
import json
import os
from dataclasses import dataclass

import torch
from safetensors import safe_open

DTYPE = torch.float16  # number format of every model, also of those published in BF16

HUB = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")

MODELS = {
    "vicuna-7b": "lmsys/vicuna-7b-v1.3", "vicuna-13b": "lmsys/vicuna-13b-v1.3", "vicuna-33b": "lmsys/vicuna-33b-v1.3",
    "llama-7b": "meta-llama/Llama-2-7b-hf", "llama-13b": "meta-llama/Llama-2-13b-hf",
    "llama-70b": "meta-llama/Llama-2-70b-hf",
    "mistral-8b": "mistralai/Ministral-8B-Instruct-2410", "mistral-24b": "mistralai/Mistral-Small-24B-Instruct-2501",
    "mixtral-8x7b": "mistralai/Mixtral-8x7B-v0.1",
    "qwen-8b": "Qwen/Qwen3-8B", "qwen-14b": "Qwen/Qwen3-14B", "qwen-32b": "Qwen/Qwen3-32B",
}


def snapshot(name):
    """Local folder that holds the model's config and weights. `name` may also be such a folder itself (tests)."""
    if os.path.isdir(name):
        return name
    pattern = os.path.join(HUB, "models--" + MODELS[name].replace("/", "--"), "snapshots", "*", "config.json")
    for config in sorted(glob.glob(pattern)):
        folder = os.path.dirname(config)
        if glob.glob(folder + "/*.safetensors") or glob.glob(folder + "/pytorch_model*.bin"):
            return folder
    raise FileNotFoundError(f"{name}: no weights under {pattern}")


@dataclass
class Config:
    name: str
    family: str
    blocks: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    ffn: int
    vocab: int
    eps: float
    rope_theta: float
    qk_norm: bool
    experts: int = 0  # mixture of experts (Mixtral): number of experts, 0 for a plain MLP
    experts_per_token: int = 0


def load_config(name):
    c = json.load(open(os.path.join(snapshot(name), "config.json")))
    if c["model_type"] not in ("llama", "mistral", "mixtral", "qwen3"):
        raise NotImplementedError(f"{name}: model type {c['model_type']} is not built yet")
    # Anything below would change the computation, so refuse it instead of silently ignoring it.
    assert c["hidden_act"] == "silu" and not c.get("rope_scaling") and not c.get("attention_bias")
    assert not c.get("tie_word_embeddings") and not c.get("use_sliding_window") and c.get("pretraining_tp", 1) == 1
    heads = c["num_attention_heads"]
    return Config(name=name, family=c["model_type"], blocks=c["num_hidden_layers"], hidden=c["hidden_size"], heads=heads,
                  kv_heads=c.get("num_key_value_heads") or heads, head_dim=c.get("head_dim") or c["hidden_size"] // heads,
                  ffn=c["intermediate_size"], vocab=c["vocab_size"], eps=c["rms_norm_eps"],
                  rope_theta=float(c.get("rope_theta") or 10000.0), qk_norm=c["model_type"] == "qwen3",
                  experts=c.get("num_local_experts", 0), experts_per_token=c.get("num_experts_per_tok", 0))


class Weights:
    """Reads single tensors, or one slice of them, without loading whole files. On the "meta" device a tensor has a shape
    but no numbers, and nothing is read."""

    def __init__(self, name, device, dtype):
        self.folder, self.device, self.dtype, self.open_files = snapshot(name), device, dtype, {}
        index = glob.glob(self.folder + "/*.safetensors.index.json") or glob.glob(self.folder + "/*.bin.index.json")
        if index:
            self.file_of = json.load(open(index[0]))["weight_map"]
        else:  # a small model in a single file
            with safe_open(self.folder + "/model.safetensors", "pt") as f:
                self.file_of = {name: "model.safetensors" for name in f.keys()}

    def get(self, name, dim=None, part=(0, 1)):
        """Tensor `name`; with dim, only slice part[0] of part[1] equal slices along that dimension."""
        file = os.path.join(self.folder, self.file_of[name])
        if file not in self.open_files:
            self.open_files[file] = (safe_open(file, "pt") if file.endswith(".safetensors")
                                     else torch.load(file, map_location="cpu", mmap=True, weights_only=True))
        source = self.open_files[file]
        tensor = source.get_slice(name) if file.endswith(".safetensors") else source[name]
        shape = tensor.get_shape() if file.endswith(".safetensors") else tensor.shape
        if torch.device(self.device).type == "meta":
            shape = [n // part[1] if i == dim else n for i, n in enumerate(shape)]
            return torch.empty(shape, device="meta", dtype=self.dtype)
        if dim is None:
            tensor = tensor[:]
        else:
            rank, n = part
            assert shape[dim] % n == 0, f"{name}: {shape[dim]} cannot be split into {n} equal parts"
            size = shape[dim] // n
            where = slice(rank * size, (rank + 1) * size)
            tensor = tensor[where] if dim == 0 else tensor[:, where]
        return tensor.to(self.device, self.dtype)
