# Papers this code follows

| File | Paper | SHA-256 starts with | Read |
|---|---|---|---|
| `pap488s2.pdf` | "Energy Prediction for Parallelized LLM Inference", 12 pages, PDF made 2026-10-09. **The current version: follow this one.** | `0995da51d2f97930` | all pages, 2026-12-25 |
| `alpha-beta_Thakur_2005_MPICH_collectives.pdf` | Thakur, Rabenseifner, Gropp, "Optimization of Collective Communication Operations in MPICH", IJHPCA 19(1), 2005 | `6df2d9582ea1b9e3` | sections 3, 4.1 and 5.3 (cost model, ring AllGather, ring AllReduce), 2026-12-25 |
| `IrEne_ACL_2021.pdf` | Cao, Lal, Trivedi, Balasubramanian, Balasubramanian, "IrEne: Interpretable Energy Prediction for Transformers", ACL 2021. Reference [13] of the submission. | `a369c42fd660014d` | all pages, 2026-12-25, and `lib/non_ml_level.py` in github.com/StonyBrookNLP/irene |
| `PIE-P_arXiv_2512.12801.pdf` | arXiv version 1, December 2025. Its communication model (sampling the waiting time) is replaced by the alpha-beta model. | | all pages, 2026-12-25 |

The submission cites the alpha-beta model as [38], Hockney and Jesshope, *Parallel Computers 2*, 1988. That is a book and
no free legal copy was found, so **it has not been read**. Thakur et al. is not cited by the submission. It is here because
it uses the same model, credits Hockney for it, and gives the cost of ring AllReduce.

**tau in Eq. 4** comes from IrEne's equation 3. It is not learned: "In our experiments tau in equation 3 is fixed value of
10" (appendix A.4; `tanh_scalar` in the code). W and b are learned. With tau = 10 every weight stays between 0.9 and 1.1.
