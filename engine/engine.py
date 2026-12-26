"""Inference engine: plain PyTorch operations plus torch.distributed, nothing else.

  tp  tensor parallelism: every GPU holds a slice of each attention and MLP block, with one AllReduce after each.
      The embedding, norms and output head are kept whole on every GPU, so there is no other communication.
  pp  pipeline parallelism: every GPU holds consecutive blocks and passes the hidden state on. The last GPU sends the
      new token back to the first.
  dp  data parallelism: every GPU holds the whole model and runs its share of the batch, with one AllGather of the
      generated tokens at the end.

There is no compilation, no batching scheduler, no sampling and no early stopping: prompts have equal length, the next
token is the most likely one, and exactly the requested number of tokens is generated.
"""
import torch
import torch.distributed as dist

from .layers import MLP, AllReduce, Attention, Embedding, Head, KVCache, RMSNorm, Rotary
from .models import DTYPE, Weights, load_config


class Block:
    def __init__(self, norm1, attention, norm2, mlp, reduce):
        self.norm1, self.attention, self.norm2, self.mlp, self.reduce = norm1, attention, norm2, mlp, reduce

    def __call__(self, x, pos, cache):
        y = self.attention(self.norm1(x), pos, cache)
        if self.reduce:
            self.reduce(y)
        x = x + y
        y = self.mlp(self.norm2(x))
        if self.reduce:
            self.reduce(y)
        return x + y


def use_attention_kernel(name):
    """Fix the attention kernel, so that PyTorch cannot choose another one. 'flash' has no FP32 version."""
    torch.backends.cuda.enable_flash_sdp(name == "flash")
    torch.backends.cuda.enable_math_sdp(name == "math")
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)


class Engine:
    def __init__(self, model, mode="tp", rank=0, gpus=1, dtype=None, attention_kernel="flash", max_len=1536, blocks=None):
        """blocks: load only the first few blocks (for quick tests)."""
        assert mode in ("tp", "pp", "dp")
        use_attention_kernel(attention_kernel)
        self.config = c = load_config(model)
        self.model, self.mode, self.rank, self.gpus, self.max_len = model, mode, rank, gpus, max_len
        self.device, self.dtype = torch.device("cuda", rank), dtype or DTYPE
        self.n_blocks = blocks or c.blocks
        part = (rank, gpus) if mode == "tp" else (0, 1)
        split = part[1]
        assert c.heads % split == 0 and c.kv_heads % split == 0 and c.ffn % split == 0
        self.heads, self.kv_heads = c.heads // split, c.kv_heads // split  # on this GPU
        self.first, self.last = 0, self.n_blocks  # blocks on this GPU
        if mode == "pp":
            self.first, self.last = (self.n_blocks * r // gpus for r in (rank, rank + 1))
        self.is_first, self.is_last = self.first == 0, self.last == self.n_blocks
        self.reduce = AllReduce() if mode == "tp" and gpus > 1 else None

        w = Weights(model, self.device, self.dtype)
        self.rotary = Rotary(c.head_dim, c.rope_theta, max_len, self.device, self.dtype)
        self.embedding = Embedding(w.get("model.embed_tokens.weight")) if self.is_first else None
        self.blocks = [self._load_block(w, f"model.layers.{i}.", part) for i in range(self.first, self.last)]
        self.norm = RMSNorm(w.get("model.norm.weight"), c.eps) if self.is_last else None
        self.head = Head(w.get("lm_head.weight")) if self.is_last else None
        del w
        self.caches, self.batch = [], 0

    def _load_block(self, w, p, part):
        c = self.config
        norm = lambda name: RMSNorm(w.get(p + name + ".weight"), c.eps)
        qkv = torch.cat([w.get(p + f"self_attn.{x}_proj.weight", 0, part) for x in "qkv"])
        attention = Attention(qkv, w.get(p + "self_attn.o_proj.weight", 1, part), self.heads, self.kv_heads, c.head_dim,
                              self.rotary, norm("self_attn.q_norm") if c.qk_norm else None,
                              norm("self_attn.k_norm") if c.qk_norm else None)
        gate_up = torch.cat([w.get(p + f"mlp.{x}_proj.weight", 0, part) for x in ("gate", "up")])
        mlp = MLP(gate_up, w.get(p + "mlp.down_proj.weight", 1, part))
        return Block(norm("input_layernorm"), attention, norm("post_attention_layernorm"), mlp, self.reduce)

    def allocate(self, batch):
        """Allocate the KV cache for `batch` sequences on this GPU (in dp: this GPU's share)."""
        if batch != self.batch:
            self.caches = []
            torch.cuda.empty_cache()
            self.caches = [KVCache(batch, self.kv_heads, self.max_len, self.config.head_dim, self.device, self.dtype)
                           for _ in self.blocks]
            self.batch = batch

    def forward(self, tokens, pos):
        """Run `tokens` [batch, length] at position `pos`. Returns the logits of the last position, or None on a GPU
        that does not hold the output head."""
        batch, length = tokens.shape
        if self.is_first:
            x = self.embedding(tokens)
        else:
            x = torch.empty(batch, length, self.config.hidden, device=self.device, dtype=self.dtype)
            dist.recv(x, self.rank - 1)
        for block, cache in zip(self.blocks, self.caches):
            x = block(x, pos, cache)
        if not self.is_last:
            dist.send(x, self.rank + 1)
            return None
        return self.head(self.norm(x[:, -1:]))

    def next_token(self, logits, batch):
        """Most likely next token [batch, 1]. In pp the last GPU sends it to the first, which embeds it."""
        token = logits.argmax(-1) if self.is_last else None
        if self.mode == "pp" and self.gpus > 1:
            if self.is_last:
                dist.send(token, 0)
            else:  # GPUs in the middle never look at the values, only at the shape
                token = torch.empty(batch, 1, dtype=torch.int64, device=self.device)
                if self.is_first:
                    dist.recv(token, self.gpus - 1)
        return token

    @torch.inference_mode()
    def generate(self, prompt, new_tokens):
        """prompt [batch, length] on this GPU. Returns the generated tokens [batch, new_tokens] once the GPU is done;
        in dp, those of all GPUs."""
        batch, pos = prompt.shape
        assert pos + new_tokens - 1 <= self.max_len and batch == self.batch, "call allocate(batch) first"
        tokens = [self.next_token(self.forward(prompt, 0), batch)]
        for _ in range(new_tokens - 1):
            tokens.append(self.next_token(self.forward(tokens[-1], pos), batch))
            pos += 1
        result = torch.cat(tokens, 1)
        if self.mode == "dp" and self.gpus > 1:
            everything = torch.empty(self.gpus * batch, new_tokens, dtype=result.dtype, device=self.device)
            dist.all_gather_into_tensor(everything, result)
            result = everything
        torch.cuda.synchronize()
        return result
