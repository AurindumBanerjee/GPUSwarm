# e11_visual — PSO swarm animation

1. Record (server, GPU):
   PYTHONUTF8=1 $PY experiments/gpu_paper/e11_visual/record_swarm.py --pdn pdn1 --swarm 50x15 --run 1
   (optional target mode: add --target T2). Writes out/e11_visual/<pdn>_<swarm>_run<k>_<mode>.pkl
2. Render (needs ffmpeg; Pillow fallback for gif):
   python experiments/gpu_paper/e11_visual/render_swarm.py out/e11_visual/<file>.pkl --fps 12
   Writes .mp4 (1920x1080) and .gif (960 wide) next to the pkl.
Panels: impedance curves (bare, particles, global best), per-iteration particle costs with stage boundaries, ports used by the global best.
