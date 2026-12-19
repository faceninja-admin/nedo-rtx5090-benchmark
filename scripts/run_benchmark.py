#!/usr/bin/env python3
"""Benchmark harness for NeDO (https://github.com/zhojyu/nedo) inference rollouts.

Runs the official ``infer.py`` on the multi-layer garment examples, samples
whole-GPU memory with ``nvidia-smi`` while each run is in flight, and derives
steady-state timing from the ``metrics.jsonl`` that ``infer.py`` writes.

Timing convention
-----------------
``infer.py`` logs one metrics row every ``check_stride`` solver steps (60 by
default) and saves one output frame every ``save_stride`` steps (10 by
default). At the default ``dt = 1/300 s`` one saved 30 fps frame is 10
substeps. Steady-state cost is measured between the first logged check
(step 60) and the last one, so process startup, Warp kernel compilation and
final saving are excluded::

    ms_per_substep = (seconds_last - seconds_first) / (step_last - step_first) * 1000
    ms_per_frame   = ms_per_substep * save_stride

Runs
----
======================  ===========  ==========================================
name                    scene        change versus the official scene config
======================  ===========  ==========================================
two-layers              two-layers   none (5 iterations, rigid body)
ballet                  ballet       none (5 iterations, rigid body)
breakdancing            breakdancing none (15 iterations, deformable body)
basketball              basketball   none (20 iterations, deformable body)
breakdancing_iter5      breakdancing solver.iterations set to 5
breakdancing_rigid      breakdancing deformable body disabled
======================  ===========  ==========================================

Example
-------
::

    python scripts/run_benchmark.py \
        --nedo-dir ../nedo --examples-dir ../nedo-examples --out-dir outputs/bench
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import yaml

RUNS = {
    "two-layers": {"scene": "two-layers"},
    "ballet": {"scene": "ballet"},
    "breakdancing": {"scene": "breakdancing"},
    "basketball": {"scene": "basketball"},
    "breakdancing_iter5": {"scene": "breakdancing", "iterations": 5},
    "breakdancing_rigid": {"scene": "breakdancing", "deformable_body": False},
}
DEFAULT_ORDER = list(RUNS)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nedo-dir", type=Path, required=True, help="Checkout of zhojyu/nedo")
    p.add_argument("--examples-dir", type=Path, default=None,
                   help="Unpacked nedo-examples dataset (default: <nedo-dir>/../nedo-examples)")
    p.add_argument("--out-dir", type=Path, required=True, help="Where run outputs and summaries are written")
    p.add_argument("--weights", type=Path, default=None,
                   help="Checkpoint (default: <nedo-dir>/checkpoints/2026-12-05.pt)")
    p.add_argument("--python", default=sys.executable, help="Python interpreter that has NeDO's dependencies")
    p.add_argument("--runs", nargs="+", choices=DEFAULT_ORDER, default=DEFAULT_ORDER,
                   help="Subset of runs to execute (default: all six)")
    p.add_argument("--vram-interval", type=float, default=0.2, help="Seconds between nvidia-smi samples")
    p.add_argument("--substeps-per-frame", type=int, default=10,
                   help="Solver substeps per saved 30 fps frame (official save_stride is 10)")
    p.add_argument("--skip-existing", action="store_true", help="Reuse runs whose rollout.npz already exists")
    return p.parse_args()


class VramSampler(threading.Thread):
    """Polls whole-GPU memory usage (MiB) in the background."""

    def __init__(self, interval: float):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak = 0
        self.samples = 0
        self._stop_event = threading.Event()

    @staticmethod
    def read() -> int | None:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=True,
            ).stdout
            return int(out.strip().splitlines()[0])
        except Exception:
            return None

    def run(self) -> None:
        while not self._stop_event.is_set():
            v = self.read()
            if v is not None:
                self.peak = max(self.peak, v)
                self.samples += 1
            self._stop_event.wait(self.interval)

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=5)


def write_plan(nedo_dir: Path, examples_dir: Path, scene: str, run_dir: Path, overrides: dict) -> Path:
    """Copy the official scene YAML and point ``sequence`` at the examples dataset."""
    src = nedo_dir / "examples" / "configs" / f"{scene}.yaml"
    plan = yaml.safe_load(src.read_text()) or {}
    if "sequence" in plan:
        plan["sequence"] = str((examples_dir / scene).resolve())
    if "base_config" in plan:
        plan["base_config"] = str((src.parent / plan["base_config"]).resolve())
    if "iterations" in overrides:
        plan.setdefault("solver", {})["iterations"] = overrides["iterations"]
    dst = run_dir / "plan.yaml"
    dst.write_text(yaml.safe_dump(plan, sort_keys=False))
    return dst


def read_metrics(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def steady_timing(rows: list[dict], substeps_per_frame: int) -> dict:
    if len(rows) < 2:
        return {}
    first, last = rows[0], rows[-1]
    d_steps = last["step"] - first["step"]
    d_sec = last["seconds"] - first["seconds"]
    if d_steps <= 0 or d_sec <= 0:
        return {}
    ms_sub = d_sec / d_steps * 1000.0
    ms_frame = ms_sub * substeps_per_frame
    fps = 1000.0 / ms_frame
    return {
        "steady_ms_per_substep": round(ms_sub, 3),
        "steady_ms_per_30fps_frame": round(ms_frame, 3),
        "steady_30fps_fps": round(fps, 2),
        "steady_realtime_factor": round(fps / 30.0, 3),
    }


def summarize_rollout(npz_path: Path) -> dict:
    if not npz_path.exists():
        return {}
    with np.load(npz_path, allow_pickle=False) as z:
        info = {"npz_shapes": {k: list(z[k].shape) for k in z.files}}
        if "component_id" in z.files:
            ids, counts = np.unique(z["component_id"], return_counts=True)
            info["garment_layers"] = {str(int(i)): int(c) for i, c in zip(ids, counts)}
    return info


def run_one(name: str, args: argparse.Namespace, nedo_dir: Path, examples_dir: Path, weights: Path) -> dict:
    spec = RUNS[name]
    run_dir = args.out_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    plan_path = write_plan(nedo_dir, examples_dir, spec["scene"], run_dir, spec)

    cmd = [args.python, "infer.py", "--config", str(plan_path.resolve()),
           "--weights", str(weights), "--output", str(run_dir.resolve())]
    if spec.get("deformable_body") is False:
        cmd.append("--no-deformable-body")

    meta_path = run_dir / "run_meta.json"
    if args.skip_existing and (run_dir / "rollout.npz").exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
    else:
        metrics = run_dir / "metrics.jsonl"
        if metrics.exists():
            metrics.unlink()  # infer.py appends to this file
        sampler = VramSampler(args.vram_interval)
        sampler.start()
        t0 = time.monotonic()
        with (run_dir / "infer_stdout.log").open("w") as log:
            proc = subprocess.run(cmd, cwd=nedo_dir, stdout=log, stderr=subprocess.STDOUT)
        wall = time.monotonic() - t0
        sampler.stop()
        meta = {"exit_code": proc.returncode, "wall_seconds": round(wall, 3),
                "peak_vram_mib": sampler.peak or None, "command": " ".join(cmd)}
        meta_path.write_text(json.dumps(meta, indent=2))

    rows = read_metrics(run_dir / "metrics.jsonl")
    summary = dict(meta)
    summary["metrics_rows"] = len(rows)
    summary.update(steady_timing(rows, args.substeps_per_frame))
    if rows:
        summary["metrics_first"] = rows[0]
        summary["metrics_last"] = rows[-1]
        summary["max_bad_edge_fraction"] = max(r.get("bad_edge_fraction", 0.0) for r in rows)
        summary["max_edge_ratio"] = max(r.get("edge_max", 0.0) for r in rows)
        depths = [r["body_max_depth_mm"] for r in rows if "body_max_depth_mm" in r]
        if depths:
            summary["nedo_metric_max_body_depth_mm"] = max(depths)
    summary.update(summarize_rollout(run_dir / "rollout.npz"))
    return summary


def environment_info() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version()}
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
    except Exception:
        pass
    try:
        import warp
        info["warp"] = warp.__version__
    except Exception:
        pass
    try:
        info["driver"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=True).stdout.strip()
    except Exception:
        pass
    return info


def main() -> None:
    args = parse_args()
    nedo_dir = args.nedo_dir.resolve()
    examples_dir = (args.examples_dir or nedo_dir.parent / "nedo-examples").resolve()
    weights = (args.weights or nedo_dir / "checkpoints" / "2026-12-05.pt").resolve()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for required in (nedo_dir / "infer.py", examples_dir, weights):
        if not required.exists():
            sys.exit(f"missing: {required}")

    report = {"environment": environment_info(), "idle_whole_gpu_vram_mib": VramSampler.read(), "runs": {}}
    for name in args.runs:
        print(f"[{name}] running", flush=True)
        report["runs"][name] = run_one(name, args, nedo_dir, examples_dir, weights)
        r = report["runs"][name]
        print(f"[{name}] exit={r.get('exit_code')} {r.get('steady_ms_per_30fps_frame')} ms/frame "
              f"{r.get('steady_30fps_fps')} fps peak={r.get('peak_vram_mib')} MiB", flush=True)
        (args.out_dir / "bench_summary.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out_dir / 'bench_summary.json'}")


if __name__ == "__main__":
    main()
