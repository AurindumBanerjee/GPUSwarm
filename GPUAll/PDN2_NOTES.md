# PDN 2 (28-port PCB): conditioning and the GPU verification limit

Evidence labels: **[measured 2026-12-03]** = re-measured on the server with CPU numpy on the data the study used (script not kept in the repo; numbers below are its output);
**[log]** = printed by `run_gpuall.py` in `GPUAll/run_gpuall.out`; **[assumption]** = carried over from earlier work, not re-measured in this pass.

## Accuracy limit
`run_gpuall.py` checks every GPU arm against AllCPU's CPU numpy before a PDN's study (max relative deviation over 6 random placements, all bands).
The limit is **1e-8 for PDN 1, 3 and 4** and **1e-6 for PDN 2** (`VERIFY_TOL` in `run_gpuall.py`).

Verification deviations **[log]** (5 GHz grid, Murata library): PDN 1 3.6e-15 / 4.3e-15 / 4.3e-15, PDN 3 2.6e-15 / 2.1e-15 / 2.1e-15, PDN 4 2.5e-14 / 1.7e-14 / 1.7e-14 (`gpu_numpy` / `woodbury_batch` / `fast`); PDN 2 2.2e-7 / 1.6e-7 / 1.6e-7.
The 1e-6 limit is ~5x above the PDN 2 deviation measured at verification. The product cond x machine epsilon for the worst frequency (1.29e11 x 2.2e-16 = 2.9e-5) is an upper-bound estimate, not a measured error.

Audit of the finished study **[measured 2026-12-03]**: all 432 stored PDN 2 placements re-scored with CPU numpy.
* Ranked-band cost differs from the stored value by at most 4.0e-8 (relative); the largest difference in any band is 1.1e-5.
* The success flag is unchanged for all 432 (0 differ); the stored cost closest to its threshold is 2.4e-6 away (relative), larger than the 4e-8 error.
* So the 1e-6 limit (random placements) is not a bound for optimised placements in the non-ranked bands. Why they are less accurate is a **[assumption]**: they may sit near resonances where Y is worse conditioned; not tested.
* Paired with `gpu_numpy`, 17 of 32 runs are trajectory-identical; in the 15 others the best-so-far curves first differ at index 1-3.

## Conditioning of the bare Y **[measured 2026-12-03]** (per frequency, numpy SVD; the study's grid)
| | PDN 1 | PDN 2 | PDN 3 | PDN 4 |
|---|---|---|---|---|
| frequencies x ports | 1391 x 21 | 2828 x 28 | 2938 x 73 | 2938 x 79 |
| median cond(Y) | 3.8e2 | 2.6e6 | 1.1e3 | 1.9e7 |
| worst cond(Y) | 1.0e3 | 1.3e11 (index 2360) | 2.8e4 | 1.0e9 |
| fraction of frequencies with cond > 1e8 | 0 | 19.8 % | 0 | 40.5 % |
| entry range of abs(Y) (S) | 5.6e-8 .. 1.7e3 | 6.8e-9 .. 7.5e8 | 3.9e-12 .. 1.2e4 | 2.3e-21 .. 5.0e3 |

Important: **PDN 4 is also ill-conditioned by this measure, yet its GPU/CPU deviation is ~1e-14**, so cond(Y) alone does not explain PDN 2's ~1e-7 deviation. The explanation below is therefore a hypothesis about structure, not a proven cause.

## What is special about PDN 2 **[measured 2026-12-03]**
* **Ports 17 and 21 (0-based) behave as one electrical node.** Median over frequency: abs(Y17,17) = abs(Y21,21) = abs(Y17,21) = 2.39e6 S (the other 26 ports: 16 to 170 S). The effective impedance between them, abs(Z17,17 + Z21,21 - 2 Z17,21), is 4.2e-7 ohm (median over frequency); every other port pair has a median of at least 9.3e-3 ohm (median over pairs 0.18 ohm). Both ports are decap pads (the pad list contains 17 and 21).
* Diagonal scaling of Y lowers the median cond from 2.6e6 to 1.7e5 (about 15x).
* Resonant frequencies: cond > 1e10 occurs at 39 frequency indices, all between 1961 and 2718 (worst at 2360).

## Not established
* The physical reason the board model has two ports 0.4 micro-ohm apart (needs the board's port map).
* That the 17/21 pair (or the resonances) is what limits CPU/GPU agreement: **[hypothesis]**, not isolated by an experiment.
* Earlier-session statements not re-measured here **[assumption]**: that the Murata library is not the cause; that the matrix has one singular value of ~4.8e6 against 2e2 .. 0.5 for the rest; that the near-null direction at the resonances is spread over about a dozen ports; that the earlier pure-Python vs numpy difference of 1.2e-5 on this PDN has the same cause.
* Possible remedy, not applied (it changes the problem): merge ports 17 and 21 into one before optimisation.

## Related
* The cost model's out-of-memory failure was unrelated: it uses synthetic matrices (F=3000, B=200, k=40 corner of its grid), fixed in commit "Skip cost-model cells that do not fit in GPU memory".
