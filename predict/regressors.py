"""Energy of one call of a compute module from its features: a decision tree as in the paper, or a small neural network.

Both are tuned by 3-fold cross-validation inside the validation set, with whole settings kept together, and then trained
on the training set. The network is only used where its validation error is lower than the tree's. `scale` says whether
the energy itself or its logarithm is learned; with the logarithm, equal percentages count the same for small and large
energies.
"""
from itertools import product

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .data import mape

FOLDS = 3


class Tree:
    kind = "tree"

    def __init__(self, depth, leaf, scale, seed):
        self.options = dict(depth=depth, leaf=leaf, scale=scale)
        self.model = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=seed)

    def fit(self, x, y):
        self.model.fit(x, np.log(y) if self.options["scale"] == "log" else y)
        return self

    def predict(self, x):
        y = self.model.predict(x)
        return np.exp(y) if self.options["scale"] == "log" else y


class Network:
    kind = "network"

    def __init__(self, hidden, epochs, learning_rate, scale, seed):
        self.options = dict(hidden=list(hidden), epochs=epochs, learning_rate=learning_rate, scale=scale)
        self.seed = seed

    def fit(self, x, y):
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)  # so small that more threads only get in each other's way
        self.scaler = StandardScaler().fit(x)
        y = np.log(y) if self.options["scale"] == "log" else np.asarray(y, float)
        self.mean, self.std = y.mean(), y.std() or 1.0
        x, y = self._inputs(x), torch.tensor((y - self.mean) / self.std, dtype=torch.float32)
        self.limits = y.min().item() - 1, y.max().item() + 1  # far outside its data a network can answer anything
        sizes, layers = [x.shape[1], *self.options["hidden"]], []
        for a, b in zip(sizes, sizes[1:]):
            layers += [torch.nn.Linear(a, b), torch.nn.ReLU()]
        self.model = torch.nn.Sequential(*layers, torch.nn.Linear(sizes[-1], 1))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.options["learning_rate"])
        for _ in range(self.options["epochs"]):
            for batch in torch.randperm(len(x)).split(64):
                optimizer.zero_grad()
                torch.nn.functional.mse_loss(self.model(x[batch]).squeeze(1), y[batch]).backward()
                optimizer.step()
        return self

    def _inputs(self, x):
        return torch.tensor(self.scaler.transform(x), dtype=torch.float32)

    @torch.no_grad()
    def predict(self, x):
        y = self.model(self._inputs(x)).squeeze(1).numpy()
        y = np.clip(y, *self.limits).astype(float) * self.std + self.mean
        return np.exp(y) if self.options["scale"] == "log" else y


def cross_validated(make, x, y, idle, groups):
    """Mean error over the folds, always of the total energy: `idle` is the idle energy of every sample if y is the
    energy above idle, and 0 if y is the total. The same mistake is a smaller percentage of the total."""
    errors = []
    for train, test in GroupKFold(min(FOLDS, len(set(groups)))).split(x, y, groups):
        errors.append(mape(make().fit(x[train], y[train]).predict(x[test]) + idle[test], y[test] + idle[test]))
    return float(np.mean(errors))


def candidates(depths, leaves, hidden_sizes, epochs, learning_rate, scales, seed):
    """[(kind, function that makes an untrained model)] for every combination that is tried."""
    out = [("tree", lambda d=d, l=l, s=s: Tree(d, l, s, seed)) for d, l, s in product(depths, leaves, scales)]
    return out + [("network", lambda h=h, s=s: Network(h, epochs, learning_rate, s, seed)) for h, s in product(hidden_sizes, scales)]


def tune(tries, x, y, idle, groups, all_positive=True):
    """(function that makes the best model, log of everything that was tried with its validation error). Energy above
    idle can be 0 or less for a tiny module; its logarithm does not exist, so with all_positive=False "log" is left out."""
    tries = [t for t in tries if all_positive or t[1]().options["scale"] != "log"]
    if not tries:
        return None, []
    log = [dict(kind=kind, **make().options, validation_mape=cross_validated(make, x, y, idle, groups)) for kind, make in tries]
    best = min(range(len(log)), key=lambda i: (log[i]["validation_mape"], log[i]["kind"] != "tree"))
    return tries[best][1], log
