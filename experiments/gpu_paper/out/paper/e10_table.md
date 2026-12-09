e10: early stopping (patience; no target), AllCPU PSO, mean wall time per run (all runs) and speed-up over cpu_solve (runs with the same evaluation count as cpu_solve)

           speedup_vs_cpu_clean                                             speedup_vs_cpu_solve                                             wall_mean_s                                            
arm                   cpu_clean cpu_solve     fast gpu_numpy woodbury_batch            cpu_clean cpu_solve     fast gpu_numpy woodbury_batch   cpu_clean  cpu_solve    fast gpu_numpy woodbury_batch
pdn  swarm                                                                                                                                                                                          
pdn1 50x15                  1.0     0.655   59.750     3.619         28.603                1.526       1.0   91.161     5.522         43.639     151.974    231.866   2.543    41.988          5.313
pdn2 50x15                  1.0     0.688  149.892     4.609         66.324                1.453       1.0  217.806     6.698         96.374     369.492    536.903   2.465    80.160          5.571
pdn3 50x15                  1.0     0.817  642.279     3.838        287.520                1.224       1.0  786.418     4.700        352.045    4253.553   5208.128   6.623  1108.154         14.794
pdn4 50x15                  1.0     0.878  231.082     3.990        108.549                1.139       1.0  261.324     4.512        122.755   10661.548  12140.578  39.349  2516.568         83.278
