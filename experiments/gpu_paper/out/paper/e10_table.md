e10: early stopping (patience; no target), AllCPU PSO, mean wall time per run (all runs) and speed-up over cpu_solve (runs with the same evaluation count as cpu_solve)

           speedup_vs_cpu_solve                                   wall_mean_s                                 
arm                   cpu_solve     fast gpu_numpy woodbury_batch   cpu_solve    fast gpu_numpy woodbury_batch
pdn  swarm                                                                                                    
pdn1 50x15                  1.0   91.161     5.522         43.639     231.866   2.543    41.988          5.313
pdn2 50x15                  1.0  217.806     6.698         96.374     536.903   2.465    80.160          5.571
pdn3 50x15                  1.0  786.418     4.700        352.045    5208.128   6.623  1108.154         14.794
pdn4 50x15                  1.0  261.324     4.512        122.755   12140.578  39.349  2516.568         83.278
