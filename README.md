# PIE-P

Energy measurement and prediction for multi-GPU LLM inference. This is a rebuild of the code for the paper in
`docs/PIE-P_arXiv_2512.12801.pdf` ([arXiv 2512.12801](https://arxiv.org/abs/2512.12801)).

| Folder | Contents |
|---|---|
| `docs/` | The paper |
| `power_measurement/` | Power loggers |
| `data/` | CSV files written by the loggers (not in git) |
| `piep_archive/` | Earlier kernel profiling and replay code, with its own README. Run its commands from inside `piep_archive/`. |

## Environment

```bash
conda env create -f environment.yml
conda activate piep-rebuild
```

## Power measurement

Whole-server power comes from a Watts Up Pro on `/dev/ttyUSB0`, one reading per second. Your user must be in the `dialout`
group. Only one program can read the meter at a time, so choose one logger per run. Both write a new dated file in `data/`.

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

The columns are described at the top of each source file.
