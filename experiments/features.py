"""Features that are calculated instead of measured: FLOPs, bytes read and written, and model structure.

Both counts follow the operations in engine/layers.py, line by line, for one call of a module on one GPU:
  flops   floating-point operations. A matrix product of an (m x k) and a (k x n) matrix is 2*m*k*n.
  bytes   IrEne's definition: size of everything an operation reads plus everything it writes, summed over the operations.
`matmul` is the part of the FLOPs in matrix products; the tests compare it with PyTorch's own counter, which counts
only those. work() gives both for any module of the catalogue, volume() the bytes a message moves (Eq. 2 of the paper).
"""
from dataclasses import dataclass


@dataclass
class Work:
    flops: float = 0
    bytes: float = 0
    matmul: float = 0

    def op(self, flops, read, written, matmul=False):
        self.flops, self.bytes = self.flops + flops, self.bytes + read + written
        self.matmul += flops if matmul else 0
        return self

    def __add__(self, other):
        return Work(self.flops + other.flops, self.bytes + other.bytes, self.matmul + other.matmul)

    def __mul__(self, n):
        return Work(self.flops * n, self.bytes * n, self.matmul * n)


SIZE = 2  # bytes of an FP16 or BF16 number


def linear(rows, inputs, outputs):
    return Work().op(2 * rows * inputs * outputs, (rows * inputs + inputs * outputs) * SIZE, rows * outputs * SIZE, matmul=True)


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
    w.op(4 * pairs * d, (n * h * d + 2 * batch * kv * end * d) * SIZE, n * h * d * SIZE, matmul=True)
    if h != kv:
        w.op(0, n * h * d * SIZE, n * h * d * SIZE)         # copy the result
    return w + linear(n, h * d, c.hidden)


def mlp(c, gpus, batch, length):
    return expert(c, gpus, batch * length)


def expert(c, gpus, n):
    f = c.ffn // gpus
    w = linear(n, c.hidden, 2 * f)
    w.op(4 * n * f, n * f * SIZE, n * f * SIZE)             # SiLU: x / (1 + exp(-x))
    w.op(n * f, 2 * n * f * SIZE, n * f * SIZE)             # gate times up
    return w + linear(n, f, c.hidden)


def moe_mlp(c, gpus, batch, length):
    """Every token goes through `experts_per_token` experts. The FLOPs do not depend on which ones. The bytes count the
    weights of every expert once, which holds unless there are so few tokens that an expert gets none."""
    n, k = batch * length, c.experts_per_token
    rows, h = n * k, c.hidden
    w = linear(n, h, c.experts)
    w.op(0, n * c.experts * SIZE, n * c.experts * 4)                    # to FP32
    w.op(3 * n * c.experts, n * c.experts * 4, n * c.experts * 4)       # softmax
    w.op(0, n * c.experts * 4, rows * (4 + 8))                          # top 2: values and expert numbers
    w.op(rows, rows * 4, n * 4)                                         # their sum
    w.op(rows, rows * 4 + n * 4, rows * 4)                              # divide by it
    w.op(0, rows * 4, rows * SIZE)                                      # to FP16
    w.op(0, rows * 8, rows * 8)                                         # sort the tokens by expert
    w.op(0, rows * 8, c.experts * 8)                                    # count the tokens of each expert
    w.op(rows, rows * 8, rows * 8)                                      # place in the sorted order -> token
    w.op(0, rows * (8 + h * SIZE), rows * h * SIZE)                     # collect the tokens
    w += expert(c, gpus, rows)
    w.bytes += (c.experts - 1) * 3 * h * (c.ffn // gpus) * SIZE         # expert() counted one set of weights
    w.op(0, rows * h * SIZE, rows * h * SIZE)                           # join the experts' outputs
    w.op(0, rows * (8 + h * SIZE), rows * h * SIZE)                     # back to the order of the tokens
    w.op(rows * h, rows * (h + 1) * SIZE, rows * h * SIZE)              # times the share of each expert
    return w.op(rows * h, rows * h * SIZE, n * h * SIZE)                # add the two


def add(c, batch, length):
    n = batch * length * c.hidden
    return Work().op(n, 2 * n * SIZE, n * SIZE)


def head(c, batch):
    return linear(batch, c.hidden, c.vocab).op(batch * c.vocab, batch * c.vocab * SIZE, batch * 8)  # and the largest one


def volume(operation, gpus, message_bytes):
    """V in T = alpha + beta * V: bytes that one GPU sends, one direction only. `message_bytes` is the size of the whole
    tensor (for AllGather: of the gathered result)."""
    return {"allreduce": 2 * (gpus - 1) / gpus, "allgather": (gpus - 1) / gpus, "transfer": 1,
            "token_return": 1}[operation] * message_bytes


def communication(operation, gpus, message_bytes):
    """One GPU's share. Memory bytes: it reads what it sends and writes what it receives. AllReduce also adds."""
    flops = (gpus - 1) / gpus * message_bytes / SIZE if operation == "allreduce" else 0
    both_directions = 1 if operation in ("transfer", "token_return") else 2  # a transfer's GPU only sends or only receives
    return Work(flops, both_directions * volume(operation, gpus, message_bytes))


def work(c, module, split, batch, length, pos):
    """One call on one GPU: `batch` sequences of `length` tokens at position `pos`; `split` is the number of GPUs in
    tensor parallelism and 1 otherwise."""
    return {"embedding": lambda: embedding(c, batch, length), "norm": lambda: rms_norm(batch * length, c.hidden),
            "attention": lambda: attention(c, split, batch, length, pos), "mlp": lambda: mlp(c, split, batch, length),
            "moe_mlp": lambda: moe_mlp(c, split, batch, length), "head": lambda: head(c, batch),
            "add": lambda: add(c, batch, length)}[module]()


def structure(c):
    return {"ffn_dim": c.ffn, "transformer_blocks": c.blocks, "hidden_size": c.hidden, "attention_heads": c.heads,
            "kv_heads": c.kv_heads}
