"""The modules of the decoder, written as plain tensor operations.

Each line below that touches a tensor starts one GPU kernel, unless it is marked "view". Nothing else runs on the GPU,
which is what lets features.py count the FLOPs and bytes of a module and what check_kernels.py lists.
"""
import torch
import torch.distributed as dist
import torch.nn.functional as F


class Embedding:
    def __init__(self, weight):
        self.weight = weight

    def __call__(self, tokens):
        return F.embedding(tokens, self.weight)


class RMSNorm:
    def __init__(self, weight, eps):
        self.weight, self.eps = weight, eps

    def __call__(self, x):
        y = x.float()  # squares overflow in FP16; the published models also do this step in FP32
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * y.to(x.dtype)


class Rotary:
    """Rotary position tables, computed once."""

    def __init__(self, head_dim, theta, max_len, device, dtype):
        inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float().to(device) / head_dim)
        angle = torch.outer(torch.arange(max_len, device=device).float(), inv_freq)
        self.cos = torch.cat((angle.cos(), angle.cos()), -1).to(dtype)
        self.sin = torch.cat((-angle.sin(), angle.sin()), -1).to(dtype)  # sign folded in: no negation at run time
        self.half = head_dim // 2

    def __call__(self, x, pos):
        end = pos + x.shape[-2]
        swapped = torch.cat((x[..., self.half:], x[..., :self.half]), -1)
        return torch.addcmul(x * self.cos[pos:end], swapped, self.sin[pos:end])


class KVCache:
    """Keys and values of one layer: allocated once, written in place."""

    def __init__(self, batch, kv_heads, max_len, head_dim, device, dtype):
        self.k = torch.zeros(batch, kv_heads, max_len, head_dim, device=device, dtype=dtype)
        self.v = torch.zeros_like(self.k)


class Attention:
    """Self-attention up to and including the output projection. The AllReduce that follows in TP is separate."""

    def __init__(self, qkv, out, heads, kv_heads, head_dim, rotary, q_norm=None, k_norm=None):
        self.qkv, self.out, self.rotary, self.q_norm, self.k_norm = qkv, out, rotary, q_norm, k_norm
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim  # on this GPU
        self.repeat = heads // kv_heads

    def __call__(self, x, pos, cache):
        batch, length, _ = x.shape
        end, h, kv, d = pos + length, self.heads, self.kv_heads, self.head_dim
        qkv = F.linear(x, self.qkv)  # one product instead of three; same FLOPs
        qkv = qkv.view(batch, length, h + 2 * kv, d).transpose(1, 2)  # view
        qk, v = qkv[:, :h + kv], qkv[:, h + kv:]  # view
        if self.q_norm:
            qk = torch.cat((self.q_norm(qk[:, :h]), self.k_norm(qk[:, h:])), 1)
        qk = self.rotary(qk, pos)
        q = qk[:, :h]  # view
        cache.k[:, :, pos:end] = qk[:, h:]
        cache.v[:, :, pos:end] = v
        k, v = cache.k[:, :, :end], cache.v[:, :, :end]  # view: only the filled part is read
        if self.repeat == 1:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=length > 1)
            y = y.transpose(1, 2).reshape(batch, length, h * d)  # view
        else:
            # Shared key/value heads: treat each one as its own batch entry and expand it as a view. The usual way
            # (repeat_kv in transformers) copies the whole cache for every new token.
            q = q.reshape(batch * kv, self.repeat, length, d)  # copies q
            k = cache.k.view(batch * kv, 1, -1, d)[:, :, :end].expand(-1, self.repeat, -1, -1)  # view
            v = cache.v.view(batch * kv, 1, -1, d)[:, :, :end].expand(-1, self.repeat, -1, -1)  # view
            y = F.scaled_dot_product_attention(q, k, v, is_causal=length > 1)
            y = y.view(batch, kv, self.repeat, length, d).permute(0, 3, 1, 2, 4).reshape(batch, length, h * d)  # copies
        return F.linear(y, self.out)


class MLP:
    """Feed-forward block. The AllReduce that follows in TP is separate."""

    def __init__(self, gate_up, down):
        self.gate_up, self.down = gate_up, down

    def __call__(self, x):
        gate, up = F.linear(x, self.gate_up).chunk(2, -1)
        return F.linear(F.silu(gate).mul_(up), self.down)


class MoE:
    """Mixture-of-experts MLP (Mixtral): a small matrix product picks two of the eight experts for every token, and each
    expert is an MLP that runs on the tokens that picked it. In TP every GPU holds a slice of every expert, so all GPUs
    make the same choice and one AllReduce follows, as after a plain MLP.

    Same result as in transformers, which loops over the experts and makes Python wait for the GPU at each of them.
    Here Python waits once per call: it has to know how many tokens each expert got.
    """

    def __init__(self, gate, experts, per_token):
        self.gate, self.experts, self.per_token = gate, experts, per_token

    def __call__(self, x):
        batch, length, hidden = x.shape
        x = x.reshape(-1, hidden)  # view
        share, pick = F.linear(x, self.gate).float().softmax(-1).topk(self.per_token, -1)
        share = (share / share.sum(-1, keepdim=True)).to(x.dtype)
        pick = pick.view(-1)  # view
        order = pick.argsort()  # tokens sorted by expert
        counts = pick.bincount(minlength=len(self.experts)).tolist()  # Python waits for the GPU here
        rows = x.index_select(0, order // self.per_token)
        parts = [expert(part) for expert, part in zip(self.experts, rows.split(counts)) if len(part)]
        y = torch.empty_like(rows)
        y[order] = torch.cat(parts)  # back to the order of the tokens
        y = y.view(-1, self.per_token, hidden).mul_(share.unsqueeze(-1)).sum(1)
        return y.view(batch, length, hidden)  # view


class Head:
    """Output head: the most likely next token [batch, 1], from the hidden state of the last position."""

    def __init__(self, weight):
        self.weight = weight

    def logits(self, x):
        return F.linear(x, self.weight)

    def __call__(self, x):
        return self.logits(x).argmax(-1)


# Communication. Each of these is one NCCL call.

class AllReduce:
    """TP: sum over the GPUs, in place. The only communication inside a TP block."""

    def __call__(self, x):
        dist.all_reduce(x)
        return x


class Send:
    """PP: hand the hidden state to the GPU that holds the next blocks."""

    def __init__(self, to):
        self.to = to

    def __call__(self, x):
        dist.send(x, self.to)


class Receive:
    """PP: the other end of Send."""

    def __init__(self, source, hidden, device, dtype):
        self.source, self.hidden, self.device, self.dtype = source, hidden, device, dtype

    def __call__(self, batch, length):
        x = torch.empty(batch, length, self.hidden, device=self.device, dtype=self.dtype)
        dist.recv(x, self.source)
        return x


class ReturnToken:
    """PP: the last GPU sends the new token to the first one, which embeds it. The GPUs in between do nothing."""

    def __init__(self, rank, gpus):
        self.rank, self.last = rank, gpus - 1

    def __call__(self, token):
        if self.rank == self.last:
            dist.send(token, 0)
        elif self.rank == 0:
            token = torch.empty_like(token)
            dist.recv(token, self.last)
        return token


class AllGather:
    """DP: after the last token, every GPU gets the generated tokens of all GPUs."""

    def __init__(self, gpus):
        self.gpus = gpus

    def __call__(self, tokens):
        out = torch.empty(self.gpus * tokens.shape[0], tokens.shape[1], dtype=tokens.dtype, device=tokens.device)
        dist.all_gather_into_tensor(out, tokens)
        return out
