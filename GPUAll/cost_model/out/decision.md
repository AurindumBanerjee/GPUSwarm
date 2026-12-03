# Predictive cost model

measured on cpu, gpu; grid N=[11, 21, 41, 79, 121] k=[1, 2, 5, 10, 20, 40] F=[500, 1500, 3000] B=[50, 200] n_obs=[1, 5]

Model: t_eval = c0/B + c1*flops + c2*bytes per (device, method), NNLS with relative weighting.

Measurement cells skipped (too large for the GPU's free memory; the model extrapolates there):

- gpu woodbury N=41 k=40 F=1500 B=200 n_obs=1: needs ~35.8 GiB, 22.5 GiB free
- gpu woodbury N=41 k=40 F=3000 B=50 n_obs=1: needs ~17.9 GiB, 22.1 GiB free
- gpu woodbury N=41 k=40 F=3000 B=200 n_obs=1: needs ~71.5 GiB, 22.1 GiB free
- gpu woodbury N=79 k=40 F=1500 B=200 n_obs=1: needs ~35.8 GiB, 22.3 GiB free
- gpu woodbury N=79 k=40 F=1500 B=200 n_obs=5: needs ~35.8 GiB, 22.3 GiB free
- gpu woodbury N=79 k=20 F=3000 B=200 n_obs=1: needs ~17.9 GiB, 21.8 GiB free
- gpu woodbury N=79 k=40 F=3000 B=50 n_obs=1: needs ~17.9 GiB, 20.7 GiB free
- gpu woodbury N=79 k=40 F=3000 B=200 n_obs=1: needs ~71.5 GiB, 20.7 GiB free
- gpu woodbury N=79 k=20 F=3000 B=200 n_obs=5: needs ~17.9 GiB, 21.8 GiB free
- gpu woodbury N=79 k=40 F=3000 B=50 n_obs=5: needs ~17.9 GiB, 20.7 GiB free
- gpu woodbury N=79 k=40 F=3000 B=200 n_obs=5: needs ~71.5 GiB, 20.7 GiB free
- gpu woodbury N=121 k=40 F=1500 B=200 n_obs=1: needs ~35.8 GiB, 21.8 GiB free
- gpu woodbury N=121 k=40 F=1500 B=200 n_obs=5: needs ~35.8 GiB, 21.8 GiB free
- gpu woodbury N=121 k=20 F=3000 B=200 n_obs=1: needs ~17.9 GiB, 21.1 GiB free
- gpu woodbury N=121 k=40 F=3000 B=50 n_obs=1: needs ~17.9 GiB, 18.5 GiB free
- gpu woodbury N=121 k=40 F=3000 B=200 n_obs=1: needs ~71.5 GiB, 18.5 GiB free
- gpu woodbury N=121 k=20 F=3000 B=200 n_obs=5: needs ~17.9 GiB, 21.1 GiB free
- gpu woodbury N=121 k=40 F=3000 B=50 n_obs=5: needs ~17.9 GiB, 18.5 GiB free
- gpu woodbury N=121 k=40 F=3000 B=200 n_obs=5: needs ~71.5 GiB, 18.5 GiB free

## Leave-one-N-out validation (relative error of the predicted time per evaluation)

| device | method   | count | 50%   | 90%   | max   |
|--------|----------|-------|-------|-------|-------|
| cpu    | numpy    | 153   | 0.437 | 0.84  | 0.973 |
| cpu    | solve    | 153   | 0.109 | 0.247 | 0.352 |
| cpu    | woodbury | 306   | 0.119 | 0.296 | 0.536 |
| gpu    | numpy    | 153   | 0.099 | 0.301 | 0.556 |
| gpu    | solve    | 153   | 0.11  | 0.276 | 0.317 |
| gpu    | woodbury | 287   | 0.198 | 0.387 | 0.698 |

## Decision rule: fastest method per PDN, device and k (swarm 50; numpy/solve are per placement)

- **pdn1 / cpu**: k=1-15: woodbury, k=16-20: solve; woodbury loses to solve from k=16; predicted speed-up woodbury vs numpy at k=10: 3.9x
- **pdn1 / gpu**: k=1-20: woodbury; woodbury fastest for every k <= 40; predicted speed-up woodbury vs numpy at k=10: 17.9x
- **pdn2 / cpu**: k=1-20: woodbury, k=21-27: solve; woodbury loses to solve from k=21; predicted speed-up woodbury vs numpy at k=10: 7.5x
- **pdn2 / gpu**: k=1-27: woodbury; woodbury fastest for every k <= 40; predicted speed-up woodbury vs numpy at k=10: 31.5x
- **pdn3 / cpu**: k=1-40: woodbury; woodbury fastest for every k <= 40; predicted speed-up woodbury vs numpy at k=10: 50.8x
- **pdn3 / gpu**: k=1-40: woodbury; woodbury fastest for every k <= 40; predicted speed-up woodbury vs numpy at k=10: 142.5x
- **pdn4 / cpu**: k=1-40: woodbury; woodbury fastest for every k <= 40; predicted speed-up woodbury vs numpy at k=10: 100.8x
- **pdn4 / gpu**: k=1-40: woodbury; woodbury fastest for every k <= 40; predicted speed-up woodbury vs numpy at k=10: 334.1x
