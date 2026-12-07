Mean wall time per run (s; = time to target for successful runs)

cpu_solve_clean = MEASURED on the idle server, one thread per physical core, no time cap (clean rerun; load average (1 min) in logs/load_during_clean.log: mean 10.9, max 29.1, 386 one-minute samples (whole monitor log); other-user GPU processes seen: max 1). Use this for the paper.
cpu_solve_loaded = first run on the shared server, 1800 s cap (**shared, load average (1 min) in logs/load_during_run.log: mean 4.7, max 42.4, 594 one-minute samples (whole monitor log); other-user GPU processes seen: max 2**; cores in logs/e8_context.txt); kept for the record, capped runs are lower bounds.
cpu_solve_clean_est = GPUAll gpu_numpy evaluation count x clean CPU cost per evaluation from e0 (out/e0_baselines/summary.csv); per-run values in ttt_clean_estimate.csv.

arm         cpu_solve_clean  cpu_solve_clean_est  cpu_solve_loaded   fast  gpu_numpy  resident_fused  resident_fused_prune  resident_fused_screen  resident_torch  woodbury_batch
pdn  level                                                                                                                                                                       
pdn1 T1              83.506               62.277            94.684  0.354     13.646           0.657                 0.566                  0.630           1.943           0.327
     T2              56.541               44.276            61.768  0.247      9.310           0.141                 0.139                  0.232           0.204           0.186
     T3              34.428               26.617            35.773  0.139      5.591           0.073                 0.127                  0.123           0.089           0.120
pdn2 T1            1009.581              809.547          1151.423  8.180    175.775           4.219                 4.156                  2.603          18.799          22.292
     T2             655.808              507.488           768.733  2.683    106.999           2.707                 2.706                  1.770          12.246           5.807
     T3             593.521              425.362           646.853  2.109     88.084           0.659                 0.658                  0.644           2.614           4.582
     T4             444.240              331.606           500.941  1.121     66.440           0.419                 0.417                  0.459           1.419           2.094
pdn3 T1            5073.995             5080.776          1813.409  6.316   1096.028          28.933                28.567                 15.050         112.522          14.859
     T2            5079.715             5080.776          1807.380  6.295   1094.279          28.624                28.522                 15.050         110.734          14.807
     T3            3241.216             2860.274          1697.746  1.928    615.904           4.860                 4.861                  2.981          19.491           3.909
pdn4 T1            1484.274             1362.249          1391.318  0.283    283.600           0.046                 0.045                  0.074           0.167           0.306
     T2             276.506              238.954           293.700  0.047     51.932           0.016                 0.016                  0.025           0.057           0.044
     T3              54.861               47.110            61.031  0.011      9.644           0.002                 0.002                  0.005           0.008           0.008
