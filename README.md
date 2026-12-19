# NeDO on an RTX 5090: benchmark, penetration audit and Cycles studio renders

Hands-on benchmark of [NeDO (`zhojyu/nedo`)](https://github.com/zhojyu/nedo), a 113,574-parameter neural deformable cloth solver, on an NVIDIA GeForce RTX 5090 (32 GB). The runs use the official checkpoint `checkpoints/2026-12-05.pt` (452 KB) and the official multi-layer garment examples. Everything here was measured on one machine: RTX 5090, Intel Core i9-14900K, 63.7 GB RAM, driver 617.42, Windows with WSL2 Ubuntu 26.04, `torch 2.14.1+cu130` (needed for Blackwell `sm_120`), NVIDIA Warp 1.18.0, Python 3.14. The studio frames were rendered with Blender 5.2.3 LTS, Cycles on OptiX.

![NeDO RTX 5090 Cycles Preview](assets/frames_grid.jpg)

## Results

Steady-state timing, taken from `infer.py`'s `metrics.jsonl` between the first check (step 60) and the last check, so startup is excluded. One 30 fps output frame is 10 substeps at `dt = 1/300 s`. Peak VRAM is whole-GPU memory sampled with `nvidia-smi`; the GPU idles at 491 MiB, and that is included. "Inside body" is an independent check: every cloth vertex is tested against the body mesh with a Warp winding-number query on every 5th saved frame.

| Run | Layers | Cloth verts | Solver setting | ms/frame | FPS | x real time | Peak VRAM | Avg. cloth verts inside body |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `two-layers` (stairs) | 2 | 23,059 | 5 iters | 15.60 | 64.1 | 2.14 | 1,616 MiB (1.58 GB) | 0.0005% |
| `ballet` | 2 | 20,832 | 5 iters | 17.89 | 55.9 | 1.86 | 1,588 MiB (1.55 GB) | 0.012% |
| `breakdancing` | 3 | 14,024 | 15 iters + deformable body | 42.82 | 23.4 | 0.78 | 3,196 MiB (3.12 GB) | 0.015% |
| `basketball` | 3 | 20,969 | 20 iters + deformable body | 59.92 | 16.7 | 0.56 | 2,664 MiB (2.60 GB) | 0.004% |
| `breakdancing`, 5 iters | 3 | 14,024 | 5 iters + deformable body | 118.84 | 8.4 | 0.28 | 4,634 MiB (4.53 GB) | 2.791% |
| `breakdancing`, deformable body off | 3 | 14,024 | 15 iters, rigid body | 35.69 | 28.0 | 0.93 | 1,692 MiB (1.65 GB) | 0.742% |

Full per-run data is in [`results/results.json`](results/results.json), [`results/bench_summary.json`](results/bench_summary.json) and [`results/mesh_audit.json`](results/mesh_audit.json).

## What stood out

1. **Blackwell needs the CUDA 13 build of PyTorch.** The repository's `environment.yml` pins `torch==2.14.1+cu126`, and that build has no kernels for `sm_120`, so the RTX 5090 could not run it. Installing `torch==2.14.1` from the `cu130` index fixed it. The distro Python 3.14 also lacked `Python.h`, which Triton needs to build its driver module; uv's managed Python 3.14 ships the headers.
2. **Two-layer outfits run faster than real time, three-layer high-speed outfits do not.** Stairs and ballet (5 iterations) reach 64.1 and 55.9 fps. Breakdance (15 iterations) and basketball (20 iterations), both with the deformable body, reach 23.4 and 16.7 fps.
3. **On the breakdance, dropping from 15 to 5 iterations made it 2.78x slower, not faster.** It went from 42.8 to 118.8 ms/frame (8.4 fps), and peak VRAM rose from 3.12 to 4.53 GB. The cloth breaks apart at saved frame 547 (18.2 s), measured as the first frame whose mean per-vertex distance from the 15-iteration rollout passes 50 mm. Up to 76.4% of edges stretch past 4x their rest length. This is specific to this scene; the two-layer scenes run fine at 5 iterations. The cause was not profiled separately.
4. **Turning off the deformable body on the breakdance trades speed for penetration.** It is about 17% faster (35.7 vs 42.8 ms/frame) and uses less VRAM (1.65 vs 3.12 GB), but the average share of cloth vertices inside the body rises about 50x, from 0.015% to 0.742%.

NeDO's own `body_max_depth_mm` metric reports 0.0 for the deformable-body runs, which is why the penetration numbers above come from the separate winding-number audit. No Blender Cloth or XPBD baseline was run; the comparisons are NeDO settings on the same scene.

## Repository layout

```
scripts/run_benchmark.py            runs the six rollouts, samples VRAM, computes steady-state timing
scripts/audit_penetration_warp.py   Warp GPU winding-number cloth-inside-body audit
scripts/render_studio_cycles.py     Blender 5.2 Cycles OptiX studio render of rollout.npz
results/                            measured results from the RTX 5090 run
assets/frames_grid.jpg              contact sheet of the Cycles renders
```

## Reproduce

```bash
git clone https://github.com/zhojyu/nedo.git
# Download nedo-examples.zip (link in the NeDO README) and unpack it next to nedo/:
#   workspace/
#   ├── nedo/
#   └── nedo-examples/

uv venv --python 3.14 nedo-venv
source nedo-venv/bin/activate
uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install numpy==2.5.3 scipy==1.18.1 PyYAML==6.0.3 trimesh==5.1.1 smplx==0.1.28 \
  "warp-lang @ https://github.com/NVIDIA/warp/releases/download/v1.18.0/warp_lang-1.18.0%2Bcu12-py3-none-manylinux_2_28_x86_64.whl"

python -c "import torch; print(torch.__version__, torch.cuda.get_arch_list())"   # should list sm_120
```

On a GPU older than Blackwell the pinned `cu126` build from `environment.yml` works as well.

### 1. Benchmark

```bash
python scripts/run_benchmark.py \
    --nedo-dir ./nedo --examples-dir ./nedo-examples --out-dir outputs/bench
```

Each run writes `outputs/bench/<run>/rollout.npz`, `metrics.jsonl` and `run_meta.json`. The summary goes to `outputs/bench/bench_summary.json`. Use `--runs breakdancing breakdancing_iter5` to run a subset.

### 2. Penetration audit

```bash
python scripts/audit_penetration_warp.py --bench-dir outputs/bench \
    --runs two-layers ballet breakdancing basketball breakdancing_rigid \
    --out outputs/mesh_audit.json

python scripts/audit_penetration_warp.py --bench-dir outputs/bench \
    --runs breakdancing_iter5 --reference breakdancing \
    --out outputs/iter5_audit.json
```

### 3. Studio renders

```bash
blender -b -P scripts/render_studio_cycles.py -- \
    --rollout outputs/bench/breakdancing/rollout.npz \
    --out-dir renders/breakdancing --start 523 --end 732

blender -b -P scripts/render_studio_cycles.py -- \
    --rollout outputs/bench/ballet/rollout.npz \
    --out-dir renders/ballet --start 65 --end 244

blender -b -P scripts/render_studio_cycles.py -- \
    --rollout outputs/bench/breakdancing/rollout.npz \
    --compare outputs/bench/breakdancing_iter5/rollout.npz \
    --out-dir renders/split --start 530 --end 739

ffmpeg -framerate 30 -i renders/breakdancing/frame_%04d.png \
    -c:v libx264 -pix_fmt yuv420p -crf 16 -movflags +faststart breakdancing.mp4
```

The frame ranges above are the ones used for the 20 s video behind the contact sheet: breakdance (3 layers), ballet (2 layers), then the 15 vs 5 iteration split. The renderer sets up a dark studio with three-point lighting, a dark satin mannequin, one sheen fabric material per garment layer, 96 samples, OptiX denoising and AgX. Lighting power, camera distance and colours are parameters or constants near the top of the script, so expect to tune them for your own shots. Text overlays were added afterwards and are not part of the script.

## Credits

- [NeDO (`zhojyu/nedo`)](https://github.com/zhojyu/nedo), Apache License 2.0, by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin and Anka He Chen. The solver, checkpoint and scene configs belong to that project.
- The official `nedo-examples` dataset, linked from the NeDO README. Its meshes and the checkpoints are not redistributed here; download them from the original sources.

## License

The scripts and results in this repository are released under the [MIT License](LICENSE).
