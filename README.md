# Decoding Experiments on Quasi-Dyadic and Bivariate-Bicycle qLDPC Codes

Code and notebooks for my numerical experiments on belief-propagation (BP) decoding of quantum LDPC codes. I reproduced the quasi-dyadic code family from Baldelli et al. (`arXiv:2609.24201v2`), then compared `C_Gross` (`[[144, 12, 12]]`, check weight `6`) with `C_QD4` (`[[256, 130, 8]]`, check weight `16`) to trace why fixed-depth BP fails on each code.

My earlier `BPGD` and `d = 5` Stim circuit-level experiments are in [Belief-Propagation-with-Guided-Decimation-BPGD-for-Quantum-LDPC-and-Circuit-Level-Decoding](https://github.com/Ashesh27/Belief-Propagation-with-Guided-Decimation-BPGD-for-Quantum-LDPC-and-Circuit-Level-Decoding).

## Notebooks and code

- `01_qd_qldpc_reproduction.ipynb`: Constructs `C_QD1` to `C_QD4`, `C_BB1`, `C_BB2`, and `C_GB` from `arXiv:2609.24201v2`, checks Table I parameters and meta-checks, verifies tree-graph `BP4` marginals against brute force (`max_err <= 1.221e-15`), and runs code-capacity and single-round phenomenological (`p = 1e-2`) benchmarks.
- `02_dc33_failure_taxonomy_study.ipynb`: Paired depolarizing and pure-$Z$ experiments comparing `C_Gross` and `C_QD4`, reading precomputed results in `cache_failure_study/` from `qec_diagnostics.py` and `run_failure_study.py`.

## Main findings

In `01_qd_qldpc_reproduction.ipynb`, the affine-Frobenius construction matched the Table I rank deficiencies (`30, 9, 160, 33`) and 4-cycle counts (`1,568, 512, 28,800, 4,608`). With tuned initial priors, flooding `BP4` reproduced the qualitative code ordering in Fig. 1 and the `p = 1e-2` readout floor in Fig. 2.

In `02_dc33_failure_taxonomy_study.ipynb` (`Exp A`), on sparse `C_Gross` (`eps = 0.06`, `10,000` shots), `73` of `79` flooding `BP4` failures did not converge, and degenerate stabilizer recoveries were common (up to `776 / 10,000` shots across decoders). Dense `C_QD4` showed `0` degenerate recoveries in `4,000` shots. At `eps = 0.03`, layered updates dropped non-convergence from `35` to `11` while total errors moved from `64` to `53` because stalled shots shifted into wrong cosets (`14` to `31`). After an `8`-lane jitter ensemble reduced errors to `39 / 4,000`, `16` of the `39` remaining errors had true-channel negative log-likelihood at or below the planted error, so pattern likelihood could not distinguish them from the ground truth. Independent binary `BP-OSD` (`343 / 4,000`) and `Relay-BP` (`431 / 4,000`) failed more often here, mixing decoupled `X/Z` decoding with different decoder rules and hyperparameter defaults.

In `Exp B`, running `8` exact automorphisms in parallel under flooding `BP4` returned identical outputs across every lane (`0 / 4,000` differed on `C_QD4`, and `1 / 10,000` on `C_Gross` from floating-point rounding). Natural layered sweeps also kept `0 / 4,000` difference on `C_QD4` because dyadic translations permute checks strictly within `16`-row blocks whose checks share no variables. Striding check order across blocks cut `C_QD4` errors (`27 / 4,000` vs `53 / 4,000`, `p_holm = 1.02e-5`), tying plain prior jitter (`p_holm = 0.053` at `0.03`, `1.00` at `0.05`).

In `Exp C` (pure-$Z$), a simplified `Delta = 3` binary parity-splitting heuristic solved `83` of `737` equal-likelihood wrong-coset shots across six operating points, while causing `196` regressions because no unconstrained nominal lane was kept. Unlike this heuristic, `arXiv:2605.06547` uses overcomplete matrices and degeneracy-aware scoring. With a larger sequential iteration budget, `Relay_Default` beat fixed-depth `BP2` on `C_Gross` (`103` vs `149` at `p_Z = 0.04`) while trailing sum-product `BP2` on `C_QD4` under untuned `gamma0 = 0.1` defaults.

In `Exp D` (pure-$Z$ `C_Gross`), training `392` Normalized Min-Sum parameters (`8` heads, `25` iterations, `train_seed = 101`) beat initialization (`p_holm <= 1.1e-7`) and equal-work `BP2(200)` at `p_Z >= 0.04`, and tied sum-product `BP2` at depth `25` on `12,000` held-out shots (`27` vs `36`, `158` vs `170`, `569` vs `570`; `p_holm = 0.16` to `1.00`).

## Limits

These are code-capacity runs (`01` also tests `p = 1e-2` readout errors), counting BP iterations rather than circuit-level detector error models or hardware cycle latency. `Exp D` still needs multi-seed, bitwise BCE, and quaternary `BP4` controls, and `Relay-BP` parameters were not tuned on degree-16 `C_QD4`.

## Running locally

Cached CSVs let both notebooks plot and render tables in seconds:

```bash
pip install numpy scipy numba matplotlib torch ldpc relay-bp jupyter
python run_failure_study.py   # optional (~40 min CPU to recompute Exp A-D from scratch)
```

I designed the experiments and checks, used AI coding tools for parts of the Python and Numba code, and ran and verified all controls locally.

## References

1. A. Baldelli et al., "High-Rate Quasi-Dyadic Quantum LDPC Codes," [arXiv:2609.24201v2](https://arxiv.org/abs/2609.24201) (2026).
2. S. Bravyi et al., *Nature* **627**, 778-782 (2024).
3. H. Yao et al., [arXiv:2312.10950](https://arxiv.org/abs/2312.10950) (2024).
4. S. Koutsioumpas et al., [arXiv:2503.01738](https://arxiv.org/abs/2503.01738) (2025).
5. T. Müller et al., [arXiv:2506.01779](https://arxiv.org/abs/2506.01779) (2025).
6. L. Wursthorn et al., [arXiv:2605.06547](https://arxiv.org/abs/2605.06547) (2026).
