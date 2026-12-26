"""Energy of a whole run from its modules, Eq. 4: P(m) = sum over the module calls of alpha(c) * P(c), with
alpha(c) = 1 + tanh(W * feat(c) + b) / tau.

W and b are shared by all modules and trained as in IrEne: features standardized and extended with all products of up to
three, Adam with learning rate 0.001, 8 passes over the runs one by one, squared error divided by the measured energy
squared. tau is not learned: IrEne sets it to 10, which keeps every weight between 0.9 and 1.1.
"""
import csv
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from engine.models import load_config
from experiments.measure import REPO
from experiments.settings import FAMILY  # noqa: F401

TAU, EPOCHS, LEARNING_RATE, DEGREE = 10, 8, 1e-3, 3  # IrEne's values
COMMUNICATION = ("allreduce", "transfer", "token_return", "allgather")


@dataclass
class Part:
    """`count` calls of one module, all with the same size. `phase` is that of its predictor."""
    module: str
    phase: str
    count: float
    length: int = 0         # tokens in the KV cache after the call (prefill: the prompt)
    message_bytes: int = 0  # communication only


def catalog():
    """{(model, mode, gpus, phase): [(module, phase of its predictor, calls per pass)]}, without residual additions."""
    out = {}
    with open(REPO / "catalog/modules.csv") as f:
        for r in csv.DictReader(f):
            if r["module"] != "add":
                phase = "decode" if r["predictor"].startswith("norm, decode") else r["phase"]
                out.setdefault((r["model"], r["mode"], int(r["gpus"]), r["phase"]), []).append(
                    (r["module"], phase, int(r["calls_per_pass"])))
    return out


def context_weights(first, last, measured):
    """{measured context: calls} for one call at each context from `first` to `last`. The cost of attention grows
    linearly with the context, so a call between two measured contexts counts partly for each of them."""
    measured = sorted(measured)
    if first < measured[0] or last > measured[-1]:
        raise ValueError(f"contexts {first} to {last} reach beyond the measured ones, {measured}")
    out = dict.fromkeys(measured, 0.0)
    steps = np.arange(first, last + 1)
    for low, high in zip(measured, measured[1:]):
        inside = steps[(steps >= low) & ((steps < high) | ((high == measured[-1]) & (steps == high)))]
        share = (inside - low) / (high - low)
        out[low] += float((1 - share).sum())
        out[high] += float(share.sum())
    if len(measured) == 1:
        out[measured[0]] = float(len(steps))
    return {c: n for c, n in out.items() if n}


def parts_of_run(calls, model, mode, gpus, batch, prompt, new_tokens, contexts):
    """{"prefill": [Part], "decode": [Part], "end": [Part]} of a complete run. `calls`: the catalogue."""
    hidden, decode_steps = load_config(model).hidden, new_tokens - 1
    size = {"allreduce": lambda n: batch * n * hidden * 2, "transfer": lambda n: batch * n * hidden * 2,
            "token_return": lambda n: batch * 8, "allgather": lambda n: batch * new_tokens * 8}
    out = {"prefill": [], "decode": [], "end": []}
    for phase, passes, tokens in (("prefill", 1, prompt), ("decode", decode_steps, 1), ("end", 1, 1)):
        for module, predictor_phase, n in calls.get((model, mode, gpus, phase), []) if passes else []:
            if module in COMMUNICATION:
                out[phase].append(Part(module, phase, n * passes, message_bytes=size[module](tokens)))
            elif phase == "decode" and module == "attention":
                for context, weight in context_weights(prompt + 1, prompt + decode_steps, contexts).items():
                    out[phase].append(Part(module, "decode", n * weight, context))
            else:
                length = prompt if predictor_phase == "prefill" else min(contexts)  # only attention depends on it
                out[phase].append(Part(module, predictor_phase, n * passes, length))
    return out


@dataclass
class Example:
    """A run for Eq. 4: features [parts, features], predicted energy of each part (count x energy per call), measured."""
    features: np.ndarray
    energies: np.ndarray
    measured: float
    name: str = field(default="")


class Composition:
    def __init__(self, tau=TAU, epochs=EPOCHS, learning_rate=LEARNING_RATE, degree=DEGREE, seed=0):
        self.tau, self.epochs, self.learning_rate, self.degree, self.seed = tau, epochs, learning_rate, degree, seed

    def _inputs(self, features):
        return torch.tensor(self.products.transform(self.scaler.transform(features)), dtype=torch.float32)

    def _weights(self, x):
        return 1 + torch.tanh(self.linear(x).squeeze(1)) / self.tau

    def fit(self, examples):
        torch.manual_seed(self.seed)
        every = np.concatenate([e.features for e in examples])
        self.scaler = StandardScaler().fit(every)
        self.products = PolynomialFeatures(self.degree).fit(self.scaler.transform(every[:1]))
        self.linear = torch.nn.Linear(self.products.n_output_features_, 1)
        optimizer = torch.optim.Adam(self.linear.parameters(), lr=self.learning_rate)
        ready = [(self._inputs(e.features), torch.tensor(e.energies / e.measured, dtype=torch.float32)) for e in examples]
        for _ in range(self.epochs):
            for x, share in ready:  # share: predicted energy of each part / measured energy of the run
                optimizer.zero_grad()
                ((self._weights(x) * share).sum() - 1).square().backward()
                optimizer.step()
        return self

    @torch.no_grad()
    def weights(self, features):
        return self._weights(self._inputs(features)).numpy().astype(float)

    def predict(self, example):
        return float((self.weights(example.features) * example.energies).sum())
