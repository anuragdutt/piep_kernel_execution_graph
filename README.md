# PIE-P

Energy measurement and prediction for multi-GPU LLM inference. This is a rebuild of the code for the paper in
`docs/PIE-P_arXiv_2512.12801.pdf` ([arXiv 2512.12801](https://arxiv.org/abs/2512.12801)).

| Folder | Contents |
|---|---|
| `docs/` | The paper |
| `engine/` | Inference engine: plain PyTorch operations and `torch.distributed` (tensor, pipeline and data parallelism) |
| `experiments/` | Programs that measure energy and features, and build the datasets |
| `power_measurement/` | Power loggers |
| `data/` | Raw measurements, one folder per run (not in git) |
| `datasets/` | Datasets built from `data/` |
| `piep_archive/` | Earlier kernel profiling and replay code, with its own README. Run its commands from inside `piep_archive/`. |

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

## Engine

The engine runs only the operations written in `engine/layers.py`. Transformers is used to check its outputs, not to run it.

```bash
python -m engine.check_outputs --model vicuna-7b     # same outputs as transformers on 1, 2 and 4 GPUs?
python -m engine.check_kernels --model vicuna-7b     # every GPU kernel each module starts
```

## Experiments

Run them from the repository folder, one at a time: the meter covers the whole server, so nothing else may run on it. Each
program refuses to start while a GPU is in use, and writes a new folder in `data/`. Commit code changes first, because the
dataset builder only accepts runs of committed code.

```bash
python -m experiments.compare_engines --model vicuna-7b                 # our engine against transformers' generate()
python -m experiments.run_model --model vicuna-7b --mode tp --gpus 2    # whole-model energy
python -m experiments.run_modules --model vicuna-7b --gpus 2            # energy and resource use of each module
python -m experiments.run_allreduce --model vicuna-7b --gpus 2          # AllReduce waiting and transfer times
python -m experiments.build_dataset                                     # datasets/ from every finished run
python -m experiments.run_all --models vicuna-7b --gpus 2               # all of the above except the comparison
```
