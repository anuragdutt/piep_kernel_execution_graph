#!/usr/bin/env python3
"""Write the list of modules, the real message sizes and the module graphs of all models. Needs no GPU.

    python -m experiments.make_catalog --out .

catalog/modules.csv        one row per module, for every model, parallelism, GPU count and phase
catalog/message_sizes.csv  every message size that occurs in the whole-model runs, and where
graphs/<model>_<mode><gpus>_<phase>.csv   every module call of one pass in order, with what it depends on
graphs/README.md           drawings of one TP, PP and DP pass

Shapes are written with B (total batch) and L (prompt length). They are read off the engine by tracing it with numbers
that occur nowhere else (a batch of 7 per GPU and a prompt of 11 tokens) and putting the letters back.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from engine.graph import COMMUNICATION, module_graph
from engine.models import MODELS, load_config

from .settings import BATCHES, FAMILY, GPUS, MODES, NEW_TOKENS, PROMPTS

BATCH, LENGTH, CONTEXT = 7, 11, 13
SIZE = {"allreduce": 2, "transfer": 2, "token_return": 8, "allgather": 8}  # bytes per number: FP16, or token numbers


def letters(shape, mode, gpus):
    share = f"B/{gpus}" if mode == "dp" else "B"
    names = {BATCH: share, LENGTH: "L", BATCH * gpus: "B" if mode == "dp" else None}
    return "[" + ", ".join(names.get(n) or str(n) for n in shape) + "]"


def positions(numbers):
    """1, 5, 9, 13 -> '1 to 13 in steps of 4'; several such runs are joined with ';'."""
    out, i = [], 0
    while i < len(numbers):
        j = i + 1
        while j + 1 < len(numbers) and numbers[j + 1] - numbers[j] == numbers[i + 1] - numbers[i]:
            j += 1
        if j < len(numbers) and j - i >= 2:
            out.append(f"{numbers[i]} to {numbers[j]} in steps of {numbers[i + 1] - numbers[i]}")
            i = j + 1
        else:
            out.append(str(numbers[i]))
            i += 1
    return "; ".join(out)


def graph_of(model, mode, gpus, phase):
    batch = BATCH * gpus if mode == "dp" else BATCH
    length = {"prefill": LENGTH, "decode": 1, "end": LENGTH}[phase]
    return module_graph(model, mode, gpus, phase, batch, length, CONTEXT if phase == "decode" else 0)


def module_rows(model, mode, gpus, phase, nodes):
    groups = {}
    for position, n in enumerate(nodes, 1):
        weights = "; ".join(f"{name} {list(shape)}" for name, shape in n.weights)
        # In PP the same module runs on one GPU after the other: one row, with the GPUs it runs on.
        key = (n.module, letters(n.input, mode, gpus), letters(n.output, mode, gpus), weights)
        groups.setdefault(key, []).append((position, n.gpu))
    for (module, given, out, weights), calls in groups.items():
        where = list(dict.fromkeys(gpu for _, gpu in calls))
        yield dict(model=model, family=FAMILY[model], mode=mode, gpus=gpus, phase=phase, module=module,
                   predictor=("none: residual addition" if module == "add"
                              else "norm, decode (same size)" if phase == "prefill" and module == "norm" and "L" not in given
                              else f"{module}, {phase}"),
                   calls_per_pass=len(calls), runs_on="all GPUs at once" if where == ["all"] else "GPU " + ", then ".join(where),
                   input=given.replace("L", "N") if phase == "end" else given,
                   output=out.replace("L", "N") if phase == "end" else out, weights_on_one_gpu=weights,
                   positions=positions([p for p, _ in calls]))


def one_model(model):
    rows, graphs = [], {}
    for mode in MODES:
        for gpus in GPUS:
            for phase in ("prefill", "decode") + (("end",) if mode == "dp" else ()):
                nodes = graph_of(model, mode, gpus, phase)
                rows += module_rows(model, mode, gpus, phase, nodes)
                graphs[f"{model}_{mode}{gpus}_{phase}"] = [
                    dict(position=i, node=n.name, module=n.module, gpu=n.gpu, needs=" ".join(n.inputs),
                         input=letters(n.input, mode, gpus), output=letters(n.output, mode, gpus))
                    for i, n in enumerate(nodes, 1)]
    return rows, graphs


def message_sizes():
    """Bytes of the tensor that is reduced, sent or gathered (all of it, also in AllGather), for every real setting."""
    found = {}
    for model in MODELS:
        hidden = load_config(model).hidden
        for batch in BATCHES:
            for new in NEW_TOKENS:
                found.setdefault(("allgather", "end", batch * new * SIZE["allgather"]), set()).add(model)
            for operation in ("allreduce", "transfer"):
                found.setdefault((operation, "decode", batch * hidden * SIZE[operation]), set()).add(model)
                for prompt in PROMPTS:
                    found.setdefault((operation, "prefill", batch * prompt * hidden * SIZE[operation]), set()).add(model)
            for phase in ("prefill", "decode"):
                found.setdefault(("token_return", phase, batch * SIZE["token_return"]), set()).add(model)
    order = {name: i for i, name in enumerate(COMMUNICATION)}
    for (operation, phase, size), models in sorted(found.items(), key=lambda x: (order[x[0][0]], x[0][1], x[0][2])):
        yield dict(operation=operation, phase=phase, message_bytes=size,
                   models="all" if len(models) == len(MODELS) else " ".join(m for m in MODELS if m in models))


COLORS = {"allreduce": "#f6c177", "transfer": "#f6c177", "token_return": "#f6c177", "allgather": "#f6c177", "add": "#e0e0e0"}


def drawing(nodes, title):
    """Mermaid drawing of a pass, which GitHub shows as a picture."""
    ids = {n.name: f"n{i}" for i, n in enumerate(nodes)}
    lines = [f"### {title}", "```mermaid", "flowchart LR"]
    for n in nodes:
        lines.append(f'  {ids[n.name]}["{n.module}<br/>GPU {n.gpu}"]' if n.gpu != "all" else f'  {ids[n.name]}["{n.module}"]')
        lines += [f"  {ids[i]} --> {ids[n.name]}" for i in n.inputs]
        if n.module in COLORS:
            lines.append(f"  style {ids[n.name]} fill:{COLORS[n.module]},color:#000")
    return "\n".join(lines + ["```", ""])


def readme():
    parts = ["# Module graphs", "",
             "One file per model, parallelism, GPU count and phase: every module call of one pass in execution order, and",
             "the calls it needs. Traced from the engine with `torch.fx` by `experiments/make_catalog.py`; do not edit by hand.",
             "", "The drawings show one block per GPU; the real models repeat the block 32 to 80 times. Orange is communication,",
             "grey the residual additions, which are listed but get no predictor. Prefill and decode have the same graph and",
             "differ in tensor sizes.", ""]
    for mode, gpus, blocks, title in (("tp", 2, 1, "TP: every GPU does this at the same time"),
                                      ("pp", 2, 2, "PP on 2 GPUs: one after the other")):
        parts.append(drawing(module_graph("vicuna-7b", mode, gpus, "decode", 8, 1, 512, blocks), title))
    dp = module_graph("vicuna-7b", "dp", 2, "decode", 8, 1, 512, 1)
    parts.append(drawing(dp, "DP: every GPU does this for its share of the batch"))
    parts.append(drawing(module_graph("vicuna-7b", "dp", 2, "end", 8, 512, 0, 1), "DP: once, after the last token"))
    return "\n".join(parts)


def write_csv(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="folder that gets catalog/ and graphs/")
    parser.add_argument("--processes", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.processes) as pool:
        results = list(pool.map(one_model, MODELS))
    print("modules.csv:", write_csv(args.out / "catalog/modules.csv", (r for rows, _ in results for r in rows)), "rows")
    print("message_sizes.csv:", write_csv(args.out / "catalog/message_sizes.csv", message_sizes()), "rows")
    graphs = {name: rows for _, g in results for name, rows in g.items()}
    for name, rows in graphs.items():
        write_csv(args.out / "graphs" / f"{name}.csv", rows)
    (args.out / "graphs/README.md").write_text(readme())
    print("graphs:", len(graphs), "files")


if __name__ == "__main__":
    main()
