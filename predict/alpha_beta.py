"""Communication energy: T = alpha + beta * V (Eq. 1), energy = average power x T.

alpha and beta are fitted for every operation, GPU count and phase, on single timed transfers. The fit minimizes the
relative error, because over 99 % of the transfers in a run are small and an ordinary fit would follow the large ones.
In prefill a message takes milliseconds, so alpha (some 10 us) cannot be told from the noise there; beta decides alone.
The time that GPUs wait for each other in real runs is not part of a timed transfer; its mean is added to alpha, as the
paper counts it, and also kept on its own.
"""
import numpy as np
from scipy.optimize import nnls

from experiments.features import volume

KEY = ["operation", "gpus", "phase"]


def fit(volumes, seconds):
    """(alpha, beta), both at least 0, with the smallest squared relative error."""
    v, t = np.asarray(volumes, float), np.asarray(seconds, float)
    unit = v.max()  # so that both columns have a similar size
    (alpha, beta), _ = nnls(np.stack([1 / t, v / unit / t], 1), np.ones(len(t)))
    return float(alpha), float(beta / unit)


def shortest(transfers):
    """Seconds of every transfer: the time on the GPU that arrived last and so waited for nobody."""
    return transfers.filter(regex=r"^gpu\d_us$").min(axis=1) / 1e6


def calibrate(transfers, powers, waiting):
    """transfers: transfers.csv. powers: samples of kind "communication" with module, num_gpus, phase, wall_power_w and
    idle_empty_w. waiting: inside.csv, whose rows are means over `events` communications. Returns {(operation, gpus, phase): numbers}."""
    out = {}
    for key, rows in transfers.assign(seconds=shortest(transfers)).groupby(KEY):
        operation, gpus, phase = key
        alpha, beta = fit([volume(operation, gpus, s) for s in rows["message_bytes"]], rows["seconds"])
        p = powers[(powers["module"] == operation) & (powers["num_gpus"] == gpus) & (powers["phase"] == phase)]
        w = waiting[(waiting["operation"] == operation) & (waiting["gpus"] == gpus) & (waiting["phase"] == phase)]
        out[key] = dict(alpha_s=alpha, beta_s_per_byte=beta, bandwidth_bytes_per_s=1 / beta if beta else float("inf"),
                        waiting_s=float(np.average(w["waiting_us"], weights=w["events"])) / 1e6 if len(w) else 0.0,
                        power_w=float(p["wall_power_w"].mean()), idle_w=float(p["idle_empty_w"].mean()))
    return out


def seconds(c, operation, gpus, message_bytes):
    return c["alpha_s"] + c["waiting_s"] + c["beta_s_per_byte"] * volume(operation, gpus, message_bytes)


def energy(c, operation, gpus, message_bytes, target="total"):
    power = c["power_w"] - (c["idle_w"] if target == "above_idle" else 0)
    return power * seconds(c, operation, gpus, message_bytes)
