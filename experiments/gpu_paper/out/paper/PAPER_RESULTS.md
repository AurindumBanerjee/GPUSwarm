# Paper results collected 2026-12-07 23:11:55

- e0_baselines_summary.csv: from out/e0_baselines/summary.csv
- e0_baselines.png: from out/e0_baselines/speedup.png
- e6_throughput.csv: from out/e6_cpu_throughput/throughput.csv
- e6_throughput.png: from out/e6_cpu_throughput/throughput.png
- e7_fused_pso_summary.csv: from out/e7_fused_pso/summary.csv
- e7_identity.csv: from out/e7_fused_pso/identity.csv
- e8_ttt_table.csv: from out/e8_time_to_target/ttt_table.csv
- e8_ttt_table.md: from out/e8_time_to_target/ttt_table.md
- e8_ttt_identity.csv: from out/e8_time_to_target/ttt_identity.csv
- e8_ttt_clean_estimate.csv: from out/e8_time_to_target/ttt_clean_estimate.csv
- e8_ttt_per_run.csv: from out/e8_time_to_target/ttt_per_run.csv
- e7b_fused_screen_summary.csv: from out/e7b_fused_screen/summary.csv
- e7b_identity.csv: from out/e7b_fused_screen/identity.csv
- e0_pdn2_check.csv: from out/e0_baselines/pdn2_check.csv

## e0 seconds per evaluation (median over k)
      cpu_numpy_s  cpu_solve_s  cpu_pure_python_s  gpu_numpy_s  gpu_numpy_batch_s  gpu_gauss_jordan_s
pdn                                                                                                  
pdn1     0.023655     0.011631         317.265284     0.002920           0.002080            0.003189
pdn2     0.079557     0.040246        7738.356892     0.011027           0.007595            0.014561
pdn3     0.842286     0.398308        8392.067703     0.085339           0.083223            0.240316
pdn4     1.018577     0.453479        8543.733112     0.088861           0.086787            0.301262

## e0 speed-ups (median over k)
      x_gpu_numpy_vs_cpu_numpy  x_gpu_numpy_batch_vs_cpu_numpy  x_gpu_gauss_jordan_vs_cpu_pure_python  x_cpu_numpy_vs_cpu_pure_python  x_gpu_numpy_batch_vs_cpu_pure_python  x_cpu_solve_vs_cpu_pure_python  x_gpu_numpy_vs_cpu_solve  x_gpu_numpy_batch_vs_cpu_solve
pdn                                                                                                                                                                                                                                                                  
pdn1                      8.09                           11.38                               99374.42                        13341.35                             152230.69                        27369.38                      4.01                            5.58
pdn2                      7.19                           10.46                              531524.69                        97056.28                            1022411.47                       192643.47                      3.64                            5.29
pdn3                      9.86                           10.12                               34901.27                         9963.44                             100786.59                        21076.20                      4.66                            4.79
pdn4                     11.46                           11.74                               28352.02                         8304.20                              98451.03                        18767.93                      5.10                            5.22

## e6 evaluations / s
pdn                                      pdn1     pdn2     pdn3     pdn4
device method          workers batch                                    
cpu    numpy           1.0     NaN       41.9     11.5      1.3      1.0
                       2.0     NaN       72.5     22.1      2.5      2.0
                       4.0     NaN      128.5     40.7      4.6      3.6
                       8.0     NaN      208.3     67.1      7.3      5.8
                       16.0    NaN      373.0    112.9     12.7     10.3
                       32.0    NaN      750.4    242.2     26.8     21.5
       solve           1.0     NaN      105.5     25.8      3.0      2.7
                       2.0     NaN      187.5     48.2      5.8      5.2
                       4.0     NaN      325.3     88.9     10.8      9.7
                       8.0     NaN      541.4    141.9     17.1     16.0
                       16.0    NaN      791.2    215.3     23.6     22.3
                       32.0    NaN     1784.0    486.6     57.2     52.1
gpu    gpu_fused       NaN     1.0     2694.0   3506.5   2863.8   3638.0
                               50.0   41641.1  27203.7  17784.5  28892.4
                               200.0  57370.5  33014.6  19563.6  32984.2
       gpu_fused_prune NaN     1.0     2894.3   3678.2   2937.0   3727.3
                               50.0   42293.7  27447.0  17778.9  29160.9
                               200.0  57699.4  33101.0  19613.6  33067.6
       gpu_numpy       NaN     1.0      299.1    108.4     11.3     11.0
       gpu_woodbury    NaN     1.0     1265.0    389.3    278.7    264.5
                               50.0   13136.5   5336.7   3769.1   4659.0
                               200.0  14468.2   6798.4   4822.4   6585.9

## e7 ms per evaluation and speed-up vs torch
evaluator     fused  fused_prune   torch
pdn  swarm                              
pdn1 100x40  0.0194       0.0191  0.0282
     50x15   0.0478       0.0509  0.1079
pdn2 100x40  0.0294       0.0293  0.1056
     50x15   0.1551       0.1540  0.6681
pdn3 100x40  0.5334       0.5328  2.1732
     50x15   0.7609       0.7557  2.9673
pdn4 100x40  0.0129       0.0127  0.0476
     50x15   0.0260       0.0257  0.0912
                  speedup_vs_torch  pruned_frac  success
pdn  evaluator                                          
pdn1 fused                   1.652        0.799    0.958
     fused_prune             1.658        0.799    0.958
     torch                   1.000        0.799    0.958
pdn2 fused                   3.741        0.802    0.875
     fused_prune             3.759        0.802    0.875
     torch                   1.000        0.802    0.875
pdn3 fused                   4.012        0.814    0.458
     fused_prune             4.026        0.814    0.458
     torch                   1.000        0.814    0.458
pdn4 fused                   3.622        0.481    1.000
     fused_prune             3.662        0.481    1.000
     torch                   1.000        0.481    1.000

## e7b two-pass screening: ms per evaluation (total wall / total evaluations), speed-ups, screened fraction
evaluator   fused  fused_screen   torch  screen_vs_fused  screen_vs_torch  screened_frac
pdn                                                                                     
pdn1       0.0286        0.0352  0.0598           0.8116           1.7003         0.7990
pdn2       0.0729        0.0586  0.3141           1.2450           5.3643         0.8005
pdn3       0.8082        0.3193  3.5724           2.5312          11.1879         0.8108
pdn4       0.0174        0.0254  0.0608           0.6882           2.3966         0.4686

## e8 time per run (s, mean of 4), clean CPU vs GPUAll arms (paper uses measured_clean_s; measured_loaded_s is capped/shared)
            measured_clean_s  measured_loaded_s  estimate_s  gpu_numpy_s  woodbury_batch_s  fast_s  x_gpu_numpy  x_woodbury_batch    x_fast  gpu_successes  identical_clean
pdn  level                                                                                                                                                                 
pdn1 T1               83.506             94.684      62.277       13.646             0.327   0.354        6.119           255.030   236.114              4                4
     T2               56.541             61.768      44.276        9.310             0.186   0.247        6.073           303.668   229.228              4                4
     T3               34.428             35.773      26.617        5.591             0.120   0.139        6.158           287.842   247.498              4                4
pdn2 T1             1009.581           1151.423     809.547      175.775            22.292   8.180        5.744            45.289   123.423              0                3
     T2              655.808            768.733     507.488      106.999             5.807   2.683        6.129           112.933   244.429              4                3
     T3              593.521            646.853     425.362       88.084             4.582   2.109        6.738           129.538   281.377              4                3
     T4              444.240            500.941     331.606       66.440             2.094   1.121        6.686           212.101   396.361              4                0
pdn3 T1             5073.995           1813.409    5080.776     1096.028            14.859   6.316        4.629           341.466   803.378              0                4
     T2             5079.715           1807.380    5080.776     1094.279            14.807   6.295        4.642           343.072   806.989              0                4
     T3             3241.216           1697.746    2860.274      615.904             3.909   1.928        5.263           829.109  1681.487              3                4
pdn4 T1             1484.274           1391.318    1362.249      283.600             0.306   0.283        5.234          4851.887  5246.150              4                4
     T2              276.506            293.700     238.954       51.932             0.044   0.047        5.324          6299.784  5879.926              4                4
     T3               54.861             61.031      47.110        9.644             0.008   0.011        5.689          6495.556  5184.940              4                4
