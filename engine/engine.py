"""Inference engine: plain PyTorch operations plus torch.distributed, nothing else.

  tp  tensor parallelism: every GPU holds a slice of each attention and MLP block, with one AllReduce after each.
      The embedding, norms and output head are kept whole on every GPU, so there is no other communication.
  pp  pipeline parallelism: every GPU holds consecutive blocks and passes the hidden state on. The last GPU sends the
      new token back to the first.
  dp  data parallelism: every GPU holds the whole model and runs its share of the batch, with one AllGather of the
      generated tokens at the end.

There is no compilation, no batching scheduler, no sampling and no early stopping: prompts have equal length, the next
token is the most likely one, and exactly the requested number of tokens is generated. PP works on one batch at a time:
one prefill, then one decode step after another, so only one GPU computes at any moment.

Everything the GPU does goes through the module objects of layers.py, plus the two residual additions in Block. The
module measurements call these same objects.
"""
import torch

from .layers import (MLP, AllGather, AllReduce, Attention, Embedding, Head, KVCache, MoE, Receive, ReturnToken, RMSNorm,
                     Rotary, Send)
from .models import DTYPE, Weights, load_config


class Block:
    def __init__(self, norm1, attention, norm2, mlp, reduce):
        self.norm1, self.attention, self.norm2, self.mlp, self.reduce = norm1, attention, norm2, mlp, reduce

    def __call__(self, x, pos, cache):
        y = self.attention(self.norm1(x), pos, cache)
        if self.reduce:
            y = self.reduce(y)
        x = x + y
        y = self.mlp(self.norm2(x))
        if self.reduce:
            y = self.reduce(y)
        return x + y


def use_attention_kernel(name):
    """Fix the attention kernel, so that PyTorch cannot choose another one. 'flash' has no FP32 version."""
    torch.backends.cuda.enable_flash_sdp(name == "flash")
    torch.backends.cuda.enable_math_sdp(name == "math")
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)


class Engine:
    def __init__(self, model, mode="tp", rank=0, gpus=1, dtype=None, attention_kernel="flash", max_len=1536, blocks=None,
                 device=None):
        """blocks: load only the first few blocks (for quick tests). device: "meta" builds it without numbers (graph.py)."""
        assert mode in ("tp", "pp", "dp")
        use_attention_kernel(attention_kernel)
        self.config = c = load_config(model)
        self.model, self.mode, self.rank, self.gpus, self.max_len = model, mode, rank, gpus, max_len
        self.device, self.dtype = torch.device(device or f"cuda:{rank}"), dtype or DTYPE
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
        self.receive = Receive(rank - 1, c.hidden, self.device, self.dtype) if not self.is_first else None
        self.send = Send(rank + 1) if not self.is_last else None
        self.return_token = ReturnToken(rank, gpus) if mode == "pp" and gpus > 1 else None
        self.all_gather = AllGather(gpus) if mode == "dp" and gpus > 1 else None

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
        return Block(norm("input_layernorm"), attention, norm("post_attention_layernorm"),
                     self._load_mlp(w, p, part), self.reduce)

    def _load_mlp(self, w, p, part):
        def mlp(gate, up, down):
            return MLP(torch.cat([w.get(p + name + ".weight", 0, part) for name in (gate, up)]),
                       w.get(p + down + ".weight", 1, part))
        if not self.config.experts:
            return mlp("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
        experts = [mlp(*(f"block_sparse_moe.experts.{i}.{x}" for x in ("w1", "w3", "w2"))) for i in range(self.config.experts)]
        return MoE(w.get(p + "block_sparse_moe.gate.weight"), experts, self.config.experts_per_token)

    def allocate(self, batch):
        """Allocate the KV cache for `batch` sequences on this GPU (in dp: this GPU's share)."""
        if batch != self.batch:
            self.caches = []
            torch.cuda.empty_cache()
            self.caches = [KVCache(batch, self.kv_heads, self.max_len, self.config.head_dim, self.device, self.dtype)
                           for _ in self.blocks]
            self.no_token = torch.zeros(batch, 1, dtype=torch.int64, device=self.device)
            self.batch = batch

    def _hidden(self, tokens, pos):
        """Hidden state of the last position after the final norm, or None on a GPU that passes its result on."""
        batch, length = tokens.shape
        x = self.embedding(tokens) if self.is_first else self.receive(batch, length)
        for block, cache in zip(self.blocks, self.caches):
            x = block(x, pos, cache)
        if self.send:
            return self.send(x)
        return self.norm(x[:, -1:])

    def forward(self, tokens, pos):
        """One pass: run `tokens` [batch, length] at position `pos` and return the next token [batch, 1].
        In PP only the first and the last GPU get the real token; the others need only its shape."""
        x = self._hidden(tokens, pos)
        token = self.head(x) if self.is_last else self.no_token
        return self.return_token(token) if self.return_token else token

    def logits(self, tokens, pos):
        """Like forward, but returns the logits, or None on a GPU without the output head. For checks."""
        x = self._hidden(tokens, pos)
        return self.head.logits(x) if self.is_last else None

    def finish(self, tokens):
        """After the last token: in DP, every GPU gets the tokens of all GPUs."""
        return self.all_gather(tokens) if self.all_gather else tokens

    @torch.inference_mode()
    def prefill(self, prompt):
        """Only the prefill: the first token [batch, 1]."""
        return self.forward(prompt, 0)

    @torch.inference_mode()
    def generate(self, prompt, new_tokens):
        """prompt [batch, length] on this GPU. Returns the generated tokens [batch, new_tokens] once the GPU is done;
        in DP, those of all GPUs."""
        batch, pos = prompt.shape
        assert pos + new_tokens - 1 <= self.max_len and batch == self.batch, "call allocate(batch) first"
        tokens = [self.prefill(prompt)]
        for _ in range(new_tokens - 1):  # decode
            tokens.append(self.forward(tokens[-1], pos))
            pos += 1
        result = self.finish(torch.cat(tokens, 1))
        torch.cuda.synchronize()
        return result
