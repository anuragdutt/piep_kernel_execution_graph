"""Features that are calculated instead of measured: FLOPs, bytes read and written, and model structure.

Both counts follow the operations in engine/layers.py, line by line, for one call of a module on one GPU:
  flops   floating-point operations. A matrix product of an (m x k) and a (k x n) matrix is 2*m*k*n.
  bytes   IrEne's definition: size of everything an operation reads plus everything it writes, summed over the operations.
"""
from dataclasses import dataclass


@dataclass
class Work:
    flops: float = 0
    bytes: float = 0
    kernels: int = 0

    def op(self, flops, read, written):
        self.flops, self.bytes, self.kernels = self.flops + flops, self.bytes + read + written, self.kernels + 1
        return self

    def __add__(self, other):
        return Work(self.flops + other.flops, self.bytes + other.bytes, self.kernels + other.kernels)

    def __mul__(self, n):
        return Work(self.flops * n, self.bytes * n, self.kernels * n)


SIZE = 2  # bytes of an FP16 or BF16 number


def linear(rows, inputs, outputs):
    return Work().op(2 * rows * inputs * outputs, (rows * inputs + inputs * outputs) * SIZE, rows * outputs * SIZE)


def embedding(c, batch, length):
    n = batch * length
    return Work().op(0, n * 8 + n * c.hidden * SIZE, n * c.hidden * SIZE)  # token numbers are 8 bytes


def rms_norm(rows, width):
    n = rows * width
    w = Work()
    w.op(0, n * SIZE, n * 4)                       # to FP32
    w.op(n, n * 4, n * 4)                          # square
    w.op(n, n * 4, rows * 4)                       # mean over the last dimension
    w.op(rows, rows * 4, rows * 4)                 # + eps
    w.op(rows, rows * 4, rows * 4)                 # reciprocal square root
    w.op(n, n * 4 + rows * 4, n * 4)               # scale
    w.op(0, n * 4, n * SIZE)                       # back to the model's format
    w.op(n, n * SIZE + width * SIZE, n * SIZE)     # times the weight
    return w


def attention(c, gpus, batch, length, pos):
    """One call that adds `length` tokens at position `pos`; tensor parallel over `gpus`."""
    h, kv, d, end, n = c.heads // gpus, c.kv_heads // gpus, c.head_dim, pos + length, batch * length
    w = linear(n, c.hidden, (h + 2 * kv) * d)
    qk = n * (h + kv) * d
    if c.qk_norm:
        w += rms_norm(n * h, d) + rms_norm(n * kv, d)
        w.op(0, qk * SIZE, qk * SIZE)                       # join q and k again
    w.op(0, qk * SIZE, qk * SIZE)                           # rotary: swap halves
    w.op(qk, (qk + length * d) * SIZE, qk * SIZE)           # rotary: times cos
    w.op(2 * qk, (2 * qk + length * d) * SIZE, qk * SIZE)   # rotary: plus swapped times sin
    for _ in "kv":
        w.op(0, n * kv * d * SIZE, n * kv * d * SIZE)       # write into the cache
    if h != kv:
        w.op(0, n * h * d * SIZE, n * h * d * SIZE)         # copy q
    # Query-key pairs: with several tokens at once, each one only looks at itself and earlier ones.
    pairs = batch * h * (length * pos + length * (length + 1) // 2)
    w.op(4 * pairs * d, (n * h * d + 2 * batch * kv * end * d) * SIZE, n * h * d * SIZE)
    if h != kv:
        w.op(0, n * h * d * SIZE, n * h * d * SIZE)         # copy the result
    return w + linear(n, h * d, c.hidden)


def mlp(c, gpus, batch, length):
    n, f = batch * length, c.ffn // gpus
    w = linear(n, c.hidden, 2 * f)
    w.op(4 * n * f, n * f * SIZE, n * f * SIZE)             # SiLU: x / (1 + exp(-x))
    w.op(n * f, 2 * n * f * SIZE, n * f * SIZE)             # gate times up
    return w + linear(n, f, c.hidden)


def add(c, batch, length):
    n = batch * length * c.hidden
    return Work().op(n, 2 * n * SIZE, n * SIZE)


def all_reduce(c, gpus, batch, length):
    """This GPU's share: it sends and receives 2(N-1)/N of the tensor and adds (N-1)/N of it (ring AllReduce)."""
    n = batch * length * c.hidden
    moved = 2 * (gpus - 1) / gpus * n * SIZE
    return Work((gpus - 1) / gpus * n, 2 * moved, 1)


def head(c, batch):
    return linear(batch, c.hidden, c.vocab)


def argmax(c, batch):
    return Work().op(batch * c.vocab, batch * c.vocab * SIZE, batch * 8)


def step(c, gpus, batch, length, pos, reduce=False):
    """One forward pass of the whole model on one GPU, by module."""
    b = c.blocks
    parts = {"embedding": embedding(c, batch, length),
             "norm": rms_norm(batch * length, c.hidden) * (2 * b) + rms_norm(batch, c.hidden),
             "attention": attention(c, gpus, batch, length, pos) * b, "mlp": mlp(c, gpus, batch, length) * b,
             "add": add(c, batch, length) * (2 * b), "head": head(c, batch) + argmax(c, batch)}
    if reduce and gpus > 1:
        parts["allreduce"] = all_reduce(c, gpus, batch, length) * (2 * b)
    return parts


def structure(c):
    return {"ffn_dim": c.ffn, "transformer_blocks": c.blocks, "hidden_size": c.hidden, "attention_heads": c.heads,
            "kv_heads": c.kv_heads}
