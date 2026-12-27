# Split all 12 models into modules and predict prefill and decode energy separately

**Goal:** each model becomes an ordered list of modules. Every module gets its own predictor for prefill and for decode, and Eq. 4 of the paper adds them up to the whole model. All data is new, from our own PyTorch engine on guppy: no vLLM, no archive data.

## What counts as a module
- **Compute:** embedding, norm, self-attention, MLP, output head. A TP block runs norm, attention, AllReduce, norm, MLP, AllReduce, in that order.
- **Communication:** AllReduce in TP, point-to-point transfer in PP, and AllGather in DP (the paper uses AllGather there, not point-to-point).
- **Prefill and decode (our addition):** prefill runs the whole prompt at once. Decode runs one token, and its attention cost grows with the context. DP's AllGather runs once after the last token, so it gets its own entry.

## Step 1: engine and module list
- **Engine:** 11 models are written and 3 fully checked (Vicuna-7B, Qwen3-8B, Ministral-8B). I check the other 8 and add the twelfth, Mixtral.
- **List:** `catalog/modules.csv`, one row per unique module: model, parallelism, GPUs, phase, tensor sizes, calls per pass, position in the order. Residual additions are listed but get no predictor, because the paper has none for them.
- **Check:** running the listed modules one by one must give the same logits as the full pass, and the full pass must match transformers.

## Step 2: module graph, as in section IV-A
- **Graph:** traced with `torch.fx`, one node per module in execution order, edges for data dependencies, saved in `graphs/`.
- **Lowest level:** the module. There is no kernel execution graph in this phase, and no kernels are listed or modelled.

## Step 3: measurements
- **Same modules everywhere:** a profiled module is the very same code object the whole-model run calls, with the same tensor sizes, FP16, attention kernel and NCCL settings.
- **Compute modules:** warm-up, then samples of 5 to 6 s, each about 1,000 runs of the module, or as many as fill that time. The meter gives only 5 or 6 readings per sample, so samples of one setting run back to back at steady power. Prefill at 128, 256, 512 and 1,024 prompt tokens; decode attention at the context lengths in Q11.
- **Communication:** every message size that occurs in the models (Q15), for each operation on 2 and 4 GPUs, with NCCL fixed to ring AllReduce.
- **Whole model:** full runs plus prefill-only runs. Decode is the difference, so each phase has its own measured total.

## Step 4: separate CSV files, joined by a sample ID
- **`static_features.csv`:** known before running: model structure, batch, sequence length, GPUs, FLOPs, memory bytes, bytes transferred.
- **`runtime_features.csv`:** measured: utilization, clocks, execution time, GPU energy, effective bandwidth (no kernel overlap: see Q1).
- **`energy.csv`:** measured wall energy, kept apart so the target can't slip in as a feature.

## Step 5: predictors
- **Compute:** one decision tree per module and phase, trained per model family as in the paper. I also try a small neural network, and use it only where it beats the tree on validation data.
- **Communication:** the α-β model times average power, not a tree, fitted per operation, GPU count and phase. V counts one direction. Waiting is part of α and also stored separately.
- **Whole model:** Eq. 4 with learned weights, reported for prefill, decode and both together.
- **Testing:** the paper's 70/30 split, 3-fold cross-validation, leave-one-variant-out and leave-one-family-out. Repeats of one setting stay on the same side of the split, or the error would look too low.

## Test cases, in `tests/`, committed with the code they test
- **Modules:** attention, MLP, Mixtral's MLP, norm, embedding and head must each give the same output as the same part of transformers, for prefill and decode.
- **Same modules:** a test compares the kernels each module starts when profiled alone and inside a whole-model run, and fails if they differ.
- **Splitting:** TP, PP and DP on 2 and 4 GPUs must match 1 GPU. Prefill followed by decode must match running the whole text at once, which checks the KV cache.
- **Communication:** AllReduce, point-to-point and AllGather must return the right values, move the bytes Eq. 2 predicts, and use a ring according to NCCL's own log.
- **Graph and features:** the graph's module order must match the order in which the engine really runs the modules, and FLOPs must match PyTorch's own counter.
- **Meters:** simulated faults: a silent, unplugged or missing meter, and corrupted data.
- **Predictors:** on made-up data with known α, β, power, W and b, the fits must recover those values. This data stays inside the tests and never enters a dataset.
- **Leaks:** no setting may be in both training and test data, and wall energy may never be a feature. With shuffled energies the error must become large; if it stays low, something leaks.
- **Real check:** predicted and measured energy compared on real runs that no predictor has seen, for each module, each phase and the whole model.

## Logs, in `logs/` on guppy
- **One file per run:** command, commit, settings, start and end time, GPU state, every measured window, warnings and full error text. Test runs are logged too.
- **`logs/runs.csv`:** one row per run with its result, including failed and stopped runs, so you can see everything I ran. Logs and raw data are committed too.

## Order
Two phases, described in `plan_phases.md`.

## Decisions
- **"Mistral 48B" (decided):** it is Mixtral 8x7B, and we support it like the other 11. Its mixture-of-experts MLP gets its own module entry and predictors, because which experts run depends on the input.
- **Samples (decided):** 1,000 samples per regressor, meaning one module, one phase and one model family, spread evenly over its models, GPU counts, batches and lengths. That is about 1.5 hours per regressor and about 3 days for all of them; 1,000 for every single setting would take over 4 months.
- **Prompt lengths (decided):** prefill is measured at 128, 256, 512 and 1,024 tokens, so its predictors can learn the effect of prompt length. Measuring time is not a limit.
- **τ in Eq. 4 (from IrEne):** τ is not learned. IrEne fixes it at 10 (appendix A.4, and `tanh_scalar` in its code); W and b are what it learns. We do the same: features scaled to mean 0 and deviation 1, one shared W and b for all modules, and squared error divided by the measured energy squared. With τ = 10 each weight stays between 0.9 and 1.1, so Eq. 4 can correct the sum of the modules by at most 10%. If the measured gap is larger, I show you before changing τ.
- **CPU memory clock (done):** all 8 modules are DDR4 running at 3,200 MT/s, which is a clock of 1,600 MHz. It goes into `experiments/machine.json` as a fixed value. It is the same in every row on guppy, so it can't help the predictors there.
- **GitHub (decided):** everything is pushed, including the papers, and each finished step is pushed at once.

## All values (every one decided by 26 December 2026)
**For steps 1 and 2**
- **Q1. Kernel execution graph (decided):** none in this phase; the module is the lowest level. **Decided 26 December:** the feature "intra-module kernel overlap" in Table I is dropped for now, because it needs kernel timings.
- **Q2. Precision (decided):** FP16 for all 12 models. Mistral, Mixtral and Qwen are published in BF16, which holds larger numbers, so FP16 could overflow in them. The tests check every module's output for that, and if a model overflows I show you before measuring it.
- **Q3. Attention (decided):** whatever the whole-model run uses is what gets profiled. Our engine's model runs use PyTorch's fused attention kernel, so the attention module is profiled with that same kernel.
- **Q4. Mixtral (decided):** only TP, PP and DP for now, no expert parallelism. In TP every expert is sliced across all GPUs, so Mixtral keeps the same two AllReduces per block. Choosing the experts stays inside its MLP module, so there is no separate router module to profile. Expert parallelism with a router module comes later.
- **Q5. PP (decided):** one batch at a time for now: one prefill, then one decode step after another, with no micro-batches. Our engine already works this way. Only one GPU computes at any moment, so the waiting GPUs' power is part of the measured energy.
- **Q6. Batch size in DP (decided):** the total over all GPUs, so each GPU gets half of it with 2 GPUs and a quarter with 4. Totals of 8, 16, 32 and 64 mean 2 to 32 per GPU, so the DP modules are also profiled at those smaller sizes.
- **Q7. GPU counts (decided):** 2 and 4 only, for a quick turnaround. The unsplit modules of PP and DP are profiled inside their 2- and 4-GPU setups.

**For step 3**
- **Q8. Prompts (decided):** random tokens for now, the same ones in every run. Mixtral's choice of experts depends on the tokens, so its module runs and whole-model runs use the same prompts, and its results hold for random text only.
- **Q9. Prompt length of whole-model runs (decided):** 512 and 1,024 tokens. Outputs stay 512 and 1,024, as in the paper. **Decided 26 December:** all four combinations of prompt and output.
- **Q10. Whole-model samples (decided):** at least 30 per setting, for full runs and for prefill-only runs. **Decided 26 December:** one sample is one full run from prompt to last token (repeated if that takes less than 5 s), and prefill is repeated to fill 5 to 6 s.
- **Q11. Context lengths for decode attention (decided):** 512 and 1,024 tokens. **Decided 26 December:** 2,048 is added as a third length, because a 1,024-token prompt with 1,024 output tokens reaches it and a decision tree can't predict beyond the lengths it was trained on.
- **Q12. End of warm-up (decided):** when average wall power changes by less than 1% from one 30 s stretch to the next. **Decided 26 December:** before every setting, because each one draws different power and the fans have to settle again. A warm-up gives up after 10 minutes, and that is noted in the data.
- **Q13. GPU clocks (decided):** automatic, and tracked so that every sample gets its average frequency, for each GPU's core and memory clock. **Decided 26 December:** read every 0.5 s. The driver's own clock history doesn't exist on the A6000. Reading the clocks cost 2.5 to 4 W of 1,009 W (uncertainty 2 to 3 W), whether every 1, 0.5 or 0.2 s.
- **Q14. NCCL transfers between GPUs (decided):** NCCL's default. The one NCCL setting we change is `NCCL_ALGO=Ring`, because Eq. 2 holds only for a ring. It is the same in module runs and whole-model runs.
- **Q15. Message sizes (decided):** only sizes that really occur in the whole-model runs, worked out from every model's config, batch size and prompt length, each profiled 1,000 times. By my count, before leaving out settings that don't fit in memory:
  - **TP AllReduce:** 29 sizes: 13 for decode (64 KiB to 1 MiB) and 16 for prefill (32 MiB to 1 GiB).
  - **PP transfers:** the same 29, plus 4 tiny ones (64 to 512 bytes) that send the new token back to the first GPU.
  - **DP AllGather:** 5 sizes, 32 to 512 KiB.
  - **Decided 26 December:** 1,000 timed transfers per size for α and β, plus 30 energy samples per size for the average power.
- **Q16. Reading utilization and memory use (decided; clocks: see Q13):** once per second, and every sample lasts 5 to 6 s, so each average comes from 5 or 6 readings.
- **Outliers (decided):** they are removed before the predictors are trained or tested, as a general rule. **Decided 26 December:** an outlier is a sample whose energy per run is more than 3 robust standard deviations (from the median absolute deviation) away from the median of its own setting. The rule is fixed before any training and never looks at prediction errors. Removed samples stay in the raw data and are listed in `rejected.csv`, and I report how many were removed and the error with and without them.
- **Q17. Energy to predict (decided):** whichever is easier. I train both versions, on total energy and on energy above idle, and keep the one with the lower validation error. For the second one, idle energy (power of the empty server with its GPUs asleep, times the run's duration; decided 27 December) is added back at the end. Both are judged on total wall energy, because the same mistake looks smaller in percent when idle is included. `energy.csv` stores both.
- **Q18. "1,000 samples per regressor" (decided):** per module, phase and model family.

**For step 5**
- **Q19. Decision tree depth and leaf size (decided):** a small validation set is kept apart, and depth and leaf size are chosen by 3-fold cross-validation on it. The test data is never used for tuning. **Decided 26 December:** 10% of the data, taken from the paper's 70% training part, so 60% trains, 10% tunes and 30% tests.
- **Q20. Neural network size (decided):** start with two hidden layers and adjust the number of layers and their width as needed, using only the validation set. Every size I try is logged with its validation error.
- **Q21. 70/30 split (decided):** all samples of one setting stay on the same side, in training, validation or test. The split is made by setting, not by sample.
- **Q22. Training W and b (decided):** IrEne's settings: Adam, learning rate 0.001, 8 passes over the data, with its polynomial features. If the results are bad, I show you and we change them together.
