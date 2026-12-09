# Paper results collected 2026-12-09 01:11:12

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
- e10_table.csv: from out/e10_patience/table.csv
- e10_table.md: from out/e10_patience/table.md
- e10_identity.csv: from out/e10_patience/identity.csv
- e10_per_run.csv: from out/e10_patience/per_run.csv
- e10b_summary.csv: from out/e10b_fused_patience/summary.csv
- e10b_identity.csv: from out/e10b_fused_patience/identity.csv
- e10_vs_e9.csv: from out/e10_patience/e9_vs_e10.csv
- e10_trace_pdn4_run3.json: from out/e10_trace/pdn4_run3.json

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

## Target levels PDN 3 / 4, band B5G (PDN 3 in ratio units)
 pdn band level  threshold  unit     floor       bare    g
pdn3  B5G    T1   1.125584 ratio  1.000000   2.255844 0.10
pdn3  B5G    T2   1.313961 ratio  1.000000   2.255844 0.25
pdn3  B5G    T3   1.627922 ratio  1.000000   2.255844 0.50
pdn4  B5G    T1  25.382033   ohm 12.417845 142.059724 0.10
pdn4  B5G    T2  44.828315   ohm 12.417845 142.059724 0.25
pdn4  B5G    T3  77.238785   ohm 12.417845 142.059724 0.50

## e9 50x15 run to plateau: stop count and best value per patience rule
 pdn swarm patience  seeds  stop_caps_median  stop_caps_min  stop_caps_max  best_median   best_min   best_max  time_median_s
pdn1 50x15       12     10              20.0             20             20     0.043492   0.040612   0.045539         2.9815
pdn1 50x15        6     10              18.5             17             20     0.043492   0.040612   0.045539         2.6370
pdn1 50x15     none     10              20.0             20             20     0.043492   0.040612   0.045539         2.9815
pdn2 50x15       12     10              27.0             18             27   120.517022 118.979031 123.128138        10.3735
pdn2 50x15        6     10              14.5              8             27   122.218686 118.979031 144.678619         2.0640
pdn2 50x15     none     10              27.0             27             27   120.517022 116.985125 123.128138        10.5230
pdn3 50x15       12     10              24.0             18             46     1.463148   1.321142   1.628149         9.8010
pdn3 50x15        6     10              14.0             10             32     1.493391   1.321150   1.661932         2.6470
pdn3 50x15     none     10              68.0             68             68     1.439394   1.321140   1.463171       201.0865
pdn4 50x15       12     10              60.0             46             78    10.636893   9.668590  13.120576       163.3575
pdn4 50x15        6     10              40.0             29             76    11.478227   9.668590  13.122917        50.6780
pdn4 50x15     none     10              78.0             78             78    10.465477   9.305369  11.727289       335.5820

## e9 50x15 target levels reached when every capacitor count is visited
 pdn swarm level  threshold patience  seeds  reached  fraction  caps_median  caps_min  caps_max
pdn1 50x15    T1   0.045000     none     10        9       0.9          8.0       6.0       9.0
pdn1 50x15    T2   0.050000     none     10       10       1.0          6.0       5.0       7.0
pdn1 50x15    T3   0.060000     none     10       10       1.0          4.0       3.0       5.0
pdn2 50x15    T1 120.000000     none     10        4       0.4         12.5       9.0      22.0
pdn2 50x15    T2 125.000000     none     10       10       1.0         13.5       5.0      23.0
pdn2 50x15    T3 130.000000     none     10       10       1.0         11.5       5.0      23.0
pdn2 50x15    T4 140.000000     none     10       10       1.0          7.5       4.0      18.0
pdn3 50x15    T1   1.125584     none     10        0       0.0          NaN       NaN       NaN
pdn3 50x15    T2   1.313961     none     10        0       0.0          NaN       NaN       NaN
pdn3 50x15    T3   1.627922     none     10       10       1.0          7.5       4.0      20.0
pdn4 50x15    T1  25.382033     none     10       10       1.0          4.0       3.0       8.0
pdn4 50x15    T2  44.828315     none     10       10       1.0          1.5       1.0       2.0
pdn4 50x15    T3  77.238785     none     10       10       1.0          1.0       1.0       1.0

## e9 50x15 seeds below their reference level
 pdn swarm  run unit  reference       best  below_pct  first_caps_below  best_caps                                     reference_source
pdn2 50x15    8  ohm 117.180000 116.985125   0.166304                25         26 lowest peak reached in earlier long runs (PSO_PCB28)
pdn4 50x15    1  ohm  12.417845  10.483328  15.578521                15         57      median of 3 untargeted searches (spread 14.5 %)
pdn4 50x15    2  ohm  12.417845  11.727289   5.560998                74         78      median of 3 untargeted searches (spread 14.5 %)
pdn4 50x15    3  ohm  12.417845  10.461130  15.757286                30         50      median of 3 untargeted searches (spread 14.5 %)
pdn4 50x15    4  ohm  12.417845  10.469824  15.687274                33         72      median of 3 untargeted searches (spread 14.5 %)
pdn4 50x15    5  ohm  12.417845   9.337803  24.803355                44         78      median of 3 untargeted searches (spread 14.5 %)
pdn4 50x15    6  ohm  12.417845   9.872102  20.500680                11         72      median of 3 untargeted searches (spread 14.5 %)
pdn4 50x15    7  ohm  12.417845   9.945120  19.912672                19         64      median of 3 untargeted searches (spread 14.5 %)
pdn4 50x15    8  ohm  12.417845  10.646207  14.266873                19         67      median of 3 untargeted searches (spread 14.5 %)
pdn4 50x15    9  ohm  12.417845   9.305369  25.064542                20         74      median of 3 untargeted searches (spread 14.5 %)
pdn4 50x15   10  ohm  12.417845  10.627580  14.416877                51         70      median of 3 untargeted searches (spread 14.5 %)

## e9 200x40 run to plateau: stop count and best value per patience rule
 pdn  swarm patience  seeds  stop_caps_median  stop_caps_min  stop_caps_max  best_median   best_min   best_max  time_median_s
pdn1 200x40       12     10              20.0             20             20     0.040549   0.039838   0.040790        21.8660
pdn1 200x40        6     10              18.0             17             20     0.040549   0.039838   0.040790        17.0360
pdn1 200x40     none     10              20.0             20             20     0.040549   0.039838   0.040790        21.8660
pdn2 200x40       12     10              27.0             23             27   117.188823 115.473255 117.708027        76.7545
pdn2 200x40        6     10              17.5             11             25   117.628533 115.473255 119.214318        24.9145
pdn2 200x40     none     10              27.0             27             27   117.085857 115.473255 117.708027        78.0385
pdn3 200x40       12     10              32.0             20             50     1.249104   1.059360   1.315488       179.9025
pdn3 200x40        6     10              16.0             10             28     1.306829   1.243144   1.372237        26.0710
pdn3 200x40     none     10              68.0             68             68     1.242564   1.058998   1.315419      1624.1570
pdn4 200x40       12     10              71.0             49             78     7.550008   6.249665   9.037230      2059.3330
pdn4 200x40        6     10              47.0             37             76     8.324761   6.503665  10.161963       697.7455
pdn4 200x40     none     10              78.0             78             78     7.550008   6.249665   9.037230      2648.3360

## e9 200x40 target levels reached when every capacitor count is visited
 pdn  swarm level  threshold patience  seeds  reached  fraction  caps_median  caps_min  caps_max
pdn1 200x40    T1   0.045000     none     10       10       1.0          6.5       6.0       7.0
pdn1 200x40    T2   0.050000     none     10       10       1.0          5.0       4.0       5.0
pdn1 200x40    T3   0.060000     none     10       10       1.0          3.0       3.0       3.0
pdn2 200x40    T1 120.000000     none     10       10       1.0          7.0       4.0      13.0
pdn2 200x40    T2 125.000000     none     10       10       1.0          6.0       3.0      10.0
pdn2 200x40    T3 130.000000     none     10       10       1.0          6.0       3.0      10.0
pdn2 200x40    T4 140.000000     none     10       10       1.0          4.0       3.0       6.0
pdn3 200x40    T1   1.125584     none     10        3       0.3         26.0      26.0      29.0
pdn3 200x40    T2   1.313961     none     10        9       0.9          9.0       4.0      33.0
pdn3 200x40    T3   1.627922     none     10       10       1.0          3.0       2.0       6.0
pdn4 200x40    T1  25.382033     none     10       10       1.0          2.0       2.0       3.0
pdn4 200x40    T2  44.828315     none     10       10       1.0          1.0       1.0       1.0
pdn4 200x40    T3  77.238785     none     10       10       1.0          1.0       1.0       1.0

## e9 200x40 seeds below their reference level
 pdn  swarm  run unit  reference       best  below_pct  first_caps_below  best_caps                                     reference_source
pdn1 200x40    1  ohm   0.040500   0.039838   1.635708                 9         14   lowest peak reached in earlier studies (PSO_REF21)
pdn1 200x40    2  ohm   0.040500   0.040020   1.185320                10         13   lowest peak reached in earlier studies (PSO_REF21)
pdn1 200x40    5  ohm   0.040500   0.040248   0.622790                10         15   lowest peak reached in earlier studies (PSO_REF21)
pdn1 200x40    6  ohm   0.040500   0.039932   1.401307                10         13   lowest peak reached in earlier studies (PSO_REF21)
pdn1 200x40    9  ohm   0.040500   0.040433   0.164922                14         14   lowest peak reached in earlier studies (PSO_REF21)
pdn2 200x40    2  ohm 117.180000 116.900460   0.238556                13         18 lowest peak reached in earlier long runs (PSO_PCB28)
pdn2 200x40    3  ohm 117.180000 116.212400   0.825738                23         26 lowest peak reached in earlier long runs (PSO_PCB28)
pdn2 200x40    7  ohm 117.180000 115.473255   1.456516                14         21 lowest peak reached in earlier long runs (PSO_PCB28)
pdn2 200x40    8  ohm 117.180000 117.128082   0.044306                26         27 lowest peak reached in earlier long runs (PSO_PCB28)
pdn2 200x40    9  ohm 117.180000 117.043632   0.116374                19         27 lowest peak reached in earlier long runs (PSO_PCB28)
pdn2 200x40   10  ohm 117.180000 117.024235   0.132928                22         27 lowest peak reached in earlier long runs (PSO_PCB28)
pdn4 200x40    1  ohm  12.417845   9.037230  27.223843                16         78      median of 3 untargeted searches (spread 14.5 %)
pdn4 200x40    2  ohm  12.417845   6.503665  47.626462                 7         70      median of 3 untargeted searches (spread 14.5 %)
pdn4 200x40    3  ohm  12.417845   7.712121  37.894856                 6         61      median of 3 untargeted searches (spread 14.5 %)
pdn4 200x40    4  ohm  12.417845   8.640426  30.419278                13         60      median of 3 untargeted searches (spread 14.5 %)
pdn4 200x40    5  ohm  12.417845   8.106708  34.717276                 7         64      median of 3 untargeted searches (spread 14.5 %)
pdn4 200x40    6  ohm  12.417845   6.774682  45.443983                 5         53      median of 3 untargeted searches (spread 14.5 %)
pdn4 200x40    7  ohm  12.417845   8.144748  34.410937                 7         66      median of 3 untargeted searches (spread 14.5 %)
pdn4 200x40    8  ohm  12.417845   6.864299  44.722299                 8         54      median of 3 untargeted searches (spread 14.5 %)
pdn4 200x40    9  ohm  12.417845   6.249665  49.671904                 5         63      median of 3 untargeted searches (spread 14.5 %)
pdn4 200x40   10  ohm  12.417845   7.387895  40.505824                12         57      median of 3 untargeted searches (spread 14.5 %)

## e10 early stopping (no target), AllCPU PSO: per PDN and arm (check the runs column before comparing means)
 pdn swarm            arm  runs  wall_mean_s  wall_min_s  wall_max_s   evals  stop_caps  best_caps  best_mean  best_min  stagnated  paired_runs  speedup_vs_cpu_solve  paired_runs_clean  speedup_vs_cpu_clean
pdn1 50x15      cpu_clean     4     151.9737    136.0485    161.4319 14062.5      18.75      16.00     0.0423    0.0406        0.5            4                1.5257                  4                1.0000
pdn1 50x15      cpu_solve     4     231.8659    127.0590    281.6780 14062.5      18.75      16.00     0.0423    0.0406        0.5            4                1.0000                  4                0.6554
pdn1 50x15           fast     4       2.5435      1.9304      3.0044 14062.5      18.75      16.00     0.0423    0.0406        0.5            4               91.1605                  4               59.7501
pdn1 50x15      gpu_numpy     4      41.9883     37.8171     44.9913 14062.5      18.75      16.00     0.0423    0.0406        0.5            4                5.5222                  4                3.6194
pdn1 50x15 woodbury_batch     4       5.3133      3.8580      6.3774 14062.5      18.75      16.00     0.0423    0.0406        0.5            4               43.6388                  4               28.6025
pdn2 50x15      cpu_clean     4     369.4917    242.2800    722.9484  9187.5      12.25      10.50   138.7559  123.1282        1.0            4                1.4531                  4                1.0000
pdn2 50x15      cpu_solve     4     536.9026    365.0110   1012.5402  9187.5      12.25      10.50   138.7559  123.1282        1.0            4                1.0000                  4                0.6882
pdn2 50x15           fast     4       2.4650      0.4950      8.1912  9187.5      12.25      10.50   138.7559  123.1282        1.0            4              217.8064                  4              149.8925
pdn2 50x15      gpu_numpy     4      80.1600     50.2942    161.4106  9187.5      12.25      10.50   138.7559  123.1282        1.0            4                6.6979                  4                4.6094
pdn2 50x15 woodbury_batch     4       5.5710      0.6254     20.0534  9187.5      12.25      10.50   138.7559  123.1282        1.0            4               96.3741                  4               66.3238
pdn3 50x15      cpu_clean     4    4253.5525   2461.6751   7877.5943 12750.0      17.00      17.00     1.5282    1.4620        1.0            4                1.2244                  4                1.0000
pdn3 50x15      cpu_solve     4    5208.1278   3249.5485   9393.1662 12750.0      17.00      17.00     1.5282    1.4620        1.0            4                1.0000                  4                0.8167
pdn3 50x15           fast     4       6.6226      1.2296     20.6927 12750.0      17.00      17.00     1.5282    1.4620        1.0            4              786.4182                  4              642.2790
pdn3 50x15      gpu_numpy     4    1108.1536    651.2109   2089.3670 12750.0      17.00      17.00     1.5282    1.4620        1.0            4                4.6998                  4                3.8384
pdn3 50x15 woodbury_batch     4      14.7939      2.2010     47.8245 12750.0      17.00      17.00     1.5282    1.4620        1.0            4              352.0450                  4              287.5202
pdn4 50x15      cpu_clean     4   10661.5481  10386.9624  11097.0857 29437.5      39.25      38.75    12.3094   11.4613        1.0            4                1.1387                  4                1.0000
pdn4 50x15      cpu_solve     4   12140.5776  11777.7366  12380.9833 29437.5      39.25      38.75    12.3094   11.4613        1.0            4                1.0000                  4                0.8782
pdn4 50x15           fast     4      39.3495     17.7969     49.6254 27562.5      36.75      36.75    12.3268   11.4613        1.0            3              261.3239                  3              231.0817
pdn4 50x15      gpu_numpy     4    2516.5685   1981.3245   2740.6397 27562.5      36.75      36.75    12.3268   11.4613        1.0            3                4.5122                  3                3.9900
pdn4 50x15 woodbury_batch     4      83.2779     35.9248    105.0668 27562.5      36.75      36.75    12.3268   11.4613        1.0            3              122.7546                  3              108.5486

## e10b GPU-resident PSO (c1 = c2 = 2.0) under early stopping: ms per evaluation, speed-ups, screened fraction
evaluator   fused  fused_screen   torch  fused_vs_torch  screen_vs_fused  screened_frac
pdn                                                                                    
pdn1       0.1023        0.0880  0.4066          3.9750           1.1618         0.7593
pdn2       0.1708        0.1306  0.8076          4.7288           1.3078         0.7512
pdn3       0.2071        0.1428  0.9020          4.3558           1.4505         0.7540
pdn4       1.5230        0.8582  5.6863          3.7335           1.7747         0.7307
