# PIE-P

Energy measurement and prediction for multi-GPU LLM inference: a rebuild, from scratch, of the code for the PIE-P paper.
`docs/README.md` lists the papers it follows.

A model is split into **modules** that run one after another: embedding, norm, attention, MLP, output head, and the
communication between GPUs (AllReduce in TP, transfers in PP, AllGather in DP). Every module gets its own predictor for
**prefill** and for **decode**, and Eq. 4 of the paper adds them up to the energy of a whole run.

| Folder | Contents |
|---|---|
| `launchers/` | **Start here.** They run everything else and log every run |
| `engine/` | Inference engine: plain PyTorch operations and `torch.distributed`, in TP, PP and DP; the module graph |
| `experiments/` | Measuring programs, module catalogue and dataset builder |
| `predict/` | Decision trees, neural networks, the alpha-beta model, Eq. 4 |
| `power_measurement/` | Power loggers |
| `tests/` | Tests of every part |
| `catalog/`, `graphs/` | List of modules, message sizes, and the module graph of every model |
| `data/` | Raw measurements, one folder per run. `data/README.md` says which are used |
| `logs/` | One file for every run, and `runs.csv` with one row per run, failed and stopped ones included |
| `docs/` | Papers, and the plan: `plan_method.md` (what is built, with every agreed value) and `plan_phases.md` (in what order) |
| `piep_archive/` | Earlier kernel profiling code, with its own README. Not used here |

## Environment

```bash
conda env create -f environment.yml
conda activate piep-rebuild
```

## Power measurement

Whole-server power comes from two Watts Up Pro meters, one on each of guppy's power supply cables, one reading per second.
**Server power is the sum of both:** above roughly 900 W the supplies share the load, and one meter alone shows half of it.
Both meters must be connected to guppy by USB. The loggers use every `/dev/ttyUSB*` port, add the readings, and refuse to
start unless they find two. Your user must be in the `dialout` group. Only one program can read the meters at a time, so
choose one logger per run. Both write a new dated file in `data/`.

**`wattsup_logger` (C++): whole-server power only, lowest overhead.** Use it for ground-truth energy.

```bash
g++ -O2 -std=c++17 -o power_measurement/wattsup_logger power_measurement/wattsup_logger.cpp
power_measurement/wattsup_logger --duration 60 --label idle      # without --duration: until Ctrl-C
```

**`power_logger.py` (Python): whole-server power plus GPU, CPU and memory readings.** Use it when those are needed too.

```bash
python power_measurement/power_logger.py --duration 60
python power_measurement/power_logger.py --label tp2 --idle-before 30 -- python run.py    # idle power, then a command
```

Cost of each logger on guppy (EPYC 7543, 4x RTX A6000):

| Logger | CPU time per second | Wake-ups per second |
|---|---|---|
| `wattsup_logger` | 0.07 ms | 1 |
| `power_logger.py` | 17 ms | 31 |

The columns are described at the top of each source file. CPU package energy comes from the processor's own counter through
`perf` (`cpu_energy.py`); that needs no root as long as `/proc/sys/kernel/perf_event_paranoid` is 0.

## Launchers

Run them from the repository folder. Everything that can change is an argument, `--help` lists them, and a value nobody has
agreed on has no default. Every run is logged in `logs/`, with the command to repeat it.

```bash
python -m launchers.spot_tests unit                                          # all tests, with tiny random models
python -m launchers.spot_tests weights --models all --blocks 4 --full-gpus 4 # all 12 models against transformers
python -m launchers.spot_tests measure --model vicuna-7b                     # a few samples with every measuring program
python -m launchers.spot_tests clocks --rounds 5 --seconds 20                # what tracking the GPU clocks costs
python -m launchers.spot_tests content --rounds 3 --seconds 6                # AllReduce power on zeros and on real numbers
python -m launchers.catalog                                                  # rebuild catalog/ and graphs/
python -m launchers.collect --help                                           # the full data collection; --dry-run shows the plan
python -m launchers.predictors --help                                        # datasets, check of the sums, training and testing
```

The meters cover the whole server, so nothing else may run on it during a measurement. The measuring programs refuse to
start while a GPU is in use, and a sample is rejected if another program appears on a GPU. The dataset builder only
accepts runs of committed code.

## Engine

The engine runs only the operations written in `engine/layers.py`, in FP16, with greedy decoding and one batch at a time.
The KV cache is allocated once and written in place. Transformers is used to check its outputs, not to run it. NCCL runs
with its defaults, except that AllReduce is fixed to a ring (`NCCL_ALGO=Ring`), because Eq. 2 holds only for a ring.
PyTorch reserves GPU memory with `expandable_segments`, so that settings that nearly fill a GPU still run.
