Mean wall time per run (s; = time to target for successful runs)

cpu_solve = MEASURED on the shared server (**shared, load average (1 min) in logs/load_during_run.log: mean 6.9, max 42.4, 406 one-minute samples (whole monitor log, not only the e8 window); other-user GPU processes seen: max 2**; cores listed in logs/e8_context.txt).
cpu_solve_clean_est = GPUAll gpu_numpy evaluation count x clean CPU cost per evaluation from e0 (out/e0_baselines/summary.csv; see ttt_clean_estimate.csv for per-run values and the measured/clean load factor). Use the clean estimate for the paper.

arm         cpu_solve  cpu_solve_clean_est   fast  gpu_numpy  resident_fused  resident_fused_prune  resident_torch  woodbury_batch
pdn  level                                                                                                                        
pdn1 T1        94.684               62.277  0.354     13.646           0.657                 0.566           1.943           0.327
     T2        61.768               44.276  0.247      9.310           0.141                 0.139           0.204           0.186
     T3        35.773               26.617  0.139      5.591           0.073                 0.127           0.089           0.120
pdn2 T1      1151.423              809.547  8.180    175.775           4.219                 4.156          18.799          22.292
     T2       768.733              507.488  2.683    106.999           2.707                 2.706          12.246           5.807
     T3       646.853              425.362  2.109     88.084           0.659                 0.658           2.614           4.582
     T4       500.941              331.606  1.121     66.440           0.419                 0.417           1.419           2.094
pdn3 T1      1813.409             5080.776  6.316   1096.028          28.933                28.567         112.522          14.859
     T2      1807.380             5080.776  6.295   1094.279          28.624                28.522         110.734          14.807
     T3      1697.746             2860.274  1.928    615.904           4.860                 4.861          19.491           3.909
pdn4 T1      1391.318             1362.249  0.283    283.600           0.046                 0.045           0.167           0.306
     T2       293.700              238.954  0.047     51.932           0.016                 0.016           0.057           0.044
     T3        61.031               47.110  0.011      9.644           0.002                 0.002           0.008           0.008
