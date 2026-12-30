# Two phases: build the code first, then collect the data

This goes with `plan_method.md`. That file says what we build and with which values. This one says in what order, and what must be true before moving on.

## How everything is run
- **Python only:** no `.sh` files. The one exception is the C++ Watts Up logger you asked for earlier, which the Python code starts itself.
- **Programs:** each one does one job, and everything that can change is a command-line argument: model, parallelism, GPUs, batch sizes, lengths, samples, sample length, warm-up rule, output folder.
- **Launchers:** Python files in `launchers/`: one for the spot tests, one for data collection, one for building the datasets and one for the predictors. They call the programs, pass the arguments on, log every run and continue after an interruption.
- **I run only the launchers,** so you can repeat anything I ran with the same one-line command, which is also in the log.
- **Defaults:** only values you have agreed to. Any other value is a required argument, so a program refuses to start instead of guessing.

## Phase 1: build. Code and small spot tests only
No dataset is recorded in this phase. A spot test takes seconds to about a minute and only shows that something works. Its measurements are never used as data.

1. **Logging:** `logs/` with one file per run and `logs/runs.csv`, so everything after this is logged. Raw data and logs go into git.
2. **Engine:** all 12 models in FP16 with random-token prompts, in TP, PP and DP on 2 and 4 GPUs. Spot test: same outputs as transformers, and no number overflow.
3. **Module list and graph:** `catalog/modules.csv` and `graphs/`, with prefill and decode as separate entries. Spot test: running the modules one by one gives the same result as the full pass.
4. **Measuring programs:** warm-up, 5 to 6 s module samples, communication at the real message sizes, full runs and prefill-only runs. Spot test: a few samples of each on Vicuna-7B.
5. **Clock tracking:** test how finely clocks can be read and how much extra power that costs. I show you the numbers and we fix the interval.
6. **Dataset builder:** `static_features.csv`, `runtime_features.csv`, `energy.csv` and `rejected.csv`. Spot test: build them from the samples of step 4, then delete them.
7. **Predictors:** decision trees, neural network, α-β model and Eq. 4. Spot test: they recover known values from made-up data that never leaves the tests.

**Phase 1 is finished when:** every test passes, all code and tests are pushed, and you have a short report with the test results, the module list and the graphs.

## Phase 2: full data collection, after warm-up
**Started on 26 December 2026 with TP.** The TP results are shown to the first author before PP and DP start.

1. **Before it starts:** both meters found, GPUs free, idle power measured, warm-up finished (wall power changes by less than 1% between 30 s stretches).
2. **Vicuna-7B with TP first:** modules, communication and whole-model runs. I check that the modules add up to the whole run. If they are more than 10% off, I stop and tell you, because Eq. 4 can't correct more than that.
3. **Then the other 11 models with TP, then PP, then DP.** Settings that don't fit in memory are skipped and listed.
4. **While it runs:** it waits if someone else uses a GPU, repeats rejected samples, and continues where it left off after an interruption. Data and logs are pushed after each model.
5. **No code changes:** the measuring code stays fixed during phase 2. If a bug forces a change, I tell you which data has to be measured again.

**Changes during phase 2**
- **27 December, memory setting (agreed):** PyTorch's `expandable_segments` is on from here on. Before, the largest settings of Vicuna-7B ended with "out of memory", because the free memory was in pieces that were too small. It changes how GPU memory is reserved, not what the GPUs compute. Finished settings were measured again to check that (`data/memory_check`); the limit was a difference of 0.5% in energy.
  - **Result, above the limit:** against pass 1, three of four settings differ by 0.51 to 0.64%. The old setting measured on the same day (`data/memory_check_old_setting`) also differs from pass 1, by 0.55 to 0.78%. The two settings measured on the same day agree within 0.1% in three cases; the batch-64 prefill differs by 1.0% at the wall, but by 0.1% in time and 0.3% in GPU energy (the latter in the other direction). So energy drifts by up to about 0.8% from day to day, and 0.5% was too tight. Whether to go on is the user's decision.
- **27 December, module inputs:** the inputs of one module stayed on the GPU while those of the next were collected, which also led to "out of memory". They are now freed first. If not even one block's inputs fit next to the pass, they wait on the CPU during it. The measured samples are not affected.
- **27 December, a GPU that fails** now ends the run at once with its error. Before, it hung in PyTorch's clean-up (the freeze of 26 December, 19:00 UTC, looked like this).
- **27 December, check of the meter readings:** each reading is now compared with the GPUs' and the CPU's power in the same second, not with their mean over the run. The old check rejected 114 good whole runs on 4 GPUs, because a prefill draws less than the run's average. Nothing had to be measured again.
- **27 December, first look at the 10% check** (Vicuna-7B TP, settings complete after pass 1, `results/sums`): all 8 whole runs on 2 GPUs are within 10%, but only 2 of 12 on 4 GPUs (-15.5 to +13.5%). Prefill is 6 to 9% too low everywhere. The other models wait until this is settled.
- **27 December, Vicuna-7B TP complete:** all samples are there after pass 2. 10% check with all settings: 15 of 16 whole runs on 2 GPUs are within 10%, but only 2 of 16 on 4 GPUs (-20.4 to +13.5%).
- **27 December, AllReduce test** (`data/allreduce_test`, `results/allreduce`): one real decode step at a context of 1,024, with and without its AllReduces, 30 samples each. The modules measured alone come within -8.4 to +1.4% of the step without AllReduces. The AllReduces do not: on 4 GPUs the sum used 7.0 J per step at batch 8, where they really add 2.0 J, and 11.1 J at batch 64, where they add 20.8 J. At batch 8 most of the AllReduce's duration is waiting that the step has anyway. At batch 32 and 64 the server draws about 1,650 W with or without AllReduces, not the roughly 770 W of an AllReduce repeated alone. With the energy measured inside the step, all 32 decode steps are within 9% of the whole runs.
  - **Decided 29 December:** in decode, the energy of the AllReduces is that of a real step with them minus the same step without them. 30 samples of each, spread over 3 program starts, at the test's context of 1,024 (`experiments/run_steps.py`, `datasets/steps.csv`). Both kinds are always measured in the same start. Outliers are judged within a start, because the speed differs between starts. Prefill keeps the old way: duration inside real runs times the power of the AllReduce repeated alone. The time model stays α-β.
  - **Open, before the predictors are trained on TP:** how the predictor gets this energy from the α-β time. One average power per phase does not fit, see the numbers above. `predict/train.py` still uses the power of the AllReduce repeated alone.
- **27 December, size of the KV cache:** decode attention is about 11% slower when the cache is allocated for 1,536 tokens (442 us) than for 1,024 (392 us) or 2,048 (397 us; batch 16, 2 GPUs, context 1,024). Whole runs of 512+1,024 and 1,024+512 tokens use 1,536, the modules were measured with 2,048. **Decided 29 December:** whole runs of 1,536 tokens use a cache of 2,048. Runs of 512+512 tokens keep 1,024. The old mixed runs stay in `data/`, but no longer count and are measured again. Large batches of the bigger models may no longer fit; those are listed.
  - **Open:** the prefill-only runs use a cache that just holds the prompt and one token (513 or 1,025). A short check without warm-up (30 December, batch 64, 4 GPUs) gave about 6% more energy for a prompt of 512 and about 4% less for 1,024 with a cache of 2,048, as in a real run.
- **27 December, speed differs between starts:** the step at batch 16 on 4 GPUs took 21.3 ms in the AllReduce test, but 17.8 ms in two other starts and 18.2 ms in whole runs. The cause is not known.
- **30 December, `datasets/inside.csv`** now holds the means of every profiled round instead of every single communication, because it would have become too large for GitHub. The averages are the same, and the raw files keep everything.
- **27 December, waiting times:** the profiler's clocks of different GPUs drift apart by up to several hundred microseconds within a round (in one round 12 ms), so the split of the AllReduce duration into waiting and transfer was wrong. The durations themselves, which the 10% check uses, are right. The split now uses only durations. The old `inside.csv` files are left out and must be measured again. **PP still compares two GPUs' clocks and must be corrected before PP is collected.**
- **30 December, 10% check with the two changes of 29 December** (Vicuna-7B TP, `results/sums`): all 32 whole runs are within 10%, on 2 GPUs -2.7 to +2.2% (before: 15 of 16), on 4 GPUs -9.3 to +3.7% (before: 2 of 16). Decode alone is within -9.3 to +6.8%, prefill within -9.1 to +5.8%. The largest errors are at batch 8 on 4 GPUs (-6.4 to -9.3%), where the modules measured alone miss about 9% of the step without AllReduces.
- **30 December, two speeds at batch 16 on 4 GPUs:** the step with AllReduces took 17.7 ms in one program start and 21.3 ms in the other two, where the AllReduces cost 2.4 J and 4.5 J per step. The step without them took 15.2 to 15.4 ms in all three. So the difference is in the AllReduces. The cause is still not known; the mean of the three starts is used.
- **30 December, outliers in decode steps:** judging them within a start leaves out 37 of 490 samples. With all samples kept, the AllReduce energy per step changes by at most 0.05 J.
- **30 December, lost profiler records:** one 4-GPU start of `run_steps.py` ended because the profiler lost 2 or 3 of 31,104 kernel records. These times are only for understanding the results, so this no longer ends the program. The collection was stopped between two steps and resumed, so that every setting still has 3 program starts.

**Phase 2 is finished when:** every setting has its samples or a listed reason why not. Training the predictors on the real data comes after that.

## Time (from the spot tests of 26 December; larger models estimated)
With the suggestions below, everything takes about 34 days of measuring:

| | Modules, communication, prefill runs | Full runs | Together |
|---|---|---|---|
| TP | 5.4 days | 4.5 days | about 10 days |
| PP | 5.4 days | 11.3 days | about 17 days |
| DP | 4.3 days | 2.9 days | about 7 days |

- The estimate was within 10% of the measured spot runs of Vicuna-7B. The other models are not measured yet.
- `python -m launchers.collect ... --dry-run` lists the settings and samples of every model.
- Five models don't run in DP, because every GPU needs a full copy: Vicuna-33B, Llama-70B, Mistral-24B, Mixtral and Qwen-32B. Llama-70B and Mixtral need 4 GPUs in TP and PP.
- guppy is shared, so the lab has to know about the measurements.

## Values for phase 2 (all agreed on 26 December 2026)
1. **Kernel overlap feature:** dropped for now.
2. **Prompt and output lengths:** all four combinations of 512 and 1,024.
3. **One whole-model sample:** one full run, repeated if it takes less than 5 s.
4. **Decode attention:** contexts of 512, 1,024 and 2,048.
5. **Warm-up:** before every setting.
6. **Message sizes:** 1,000 timed transfers plus 30 energy samples per size.
7. **Outliers:** more than 3 robust standard deviations from the median of the same setting.
8. **Split:** 60% to train, 10% to tune, 30% to test.
9. **TP, PP and DP:** separate predictors, with 1,000 samples each per module, phase and family.
10. **These two plans:** in `docs/` of the repository.
11. **GPU clocks:** read every 0.5 s.
12. **Idle power:** 30 s before each program. **Decided 27 December:** idle means the empty server with its GPUs asleep.
13. **Longest warm-up:** gives up after 10 minutes and notes it in the data.
14. **Waiting times inside real runs:** per setting 20 prefills, 320 decode steps, and 3 full runs for DP.
15. **Replacing rejected samples:** everything is gone over twice.
16. **Tuning, to start with:** tree depth 4, 8, 12 or unlimited; 1, 5 or 20 samples per leaf; network with 2 layers of 64, 200 passes over the data, learning rate 0.001; random seed 0.

## Choices made while building (agreed on 26 December 2026)
- **Last norm in prefill** uses the decode norm's predictor, because it also handles a single token.
- **Decode attention between two measured contexts** is interpolated in a straight line.
- **Module inputs** come from a real pass of the model. If memory is short, only some evenly spaced blocks are used.
- **PP samples:** the GPUs take turns, and the others wait for data as in a real run.
- **Rejected samples:** more than one meter reading missing, any reading below what the GPUs and the CPU use, or someone else's program on a GPU.
- **Eq. 4:** W and b are trained separately for TP, PP and DP.
- **Energy scale:** the tuning tries the energy and its logarithm. Network outputs can't go far beyond the training range.
- **AllReduce samples** send real numbers, because zeros draw up to 3% less power.
- **Transfer times** come from the GPU profiler, both alone and inside real runs.
