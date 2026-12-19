#!/usr/bin/env python3
"""Independent cloth-inside-body audit for NeDO rollouts (NVIDIA Warp, GPU).

NeDO's own ``body_max_depth_mm`` metric reports 0.0 for the deformable-body
runs, so penetration is checked separately here on the saved meshes.

For every ``--stride``-th saved frame of a ``rollout.npz`` written by
``infer.py``, each cloth vertex is tested against the body mesh of the same
frame with Warp's signed winding-number query
(``wp.mesh_query_point_sign_winding_number``). A vertex counts as inside the
body when the query succeeds and the returned sign is negative. Its depth is
the distance to the closest point on the body surface.

Reported per run:
  * average and maximum share of cloth vertices inside the body (%)
  * maximum and mean inside depth (mm)
  * the worst sampled frame
  * optionally, the first saved frame at which this rollout diverges from a
    reference rollout (mean per-vertex distance above ``--diverge-mm``)

Example
-------
::

    python scripts/audit_penetration_warp.py --bench-dir outputs/bench \
        --runs two-layers ballet breakdancing basketball breakdancing_rigid \
        --out results/mesh_audit.json

    python scripts/audit_penetration_warp.py --bench-dir outputs/bench \
        --runs breakdancing_iter5 --reference breakdancing --out results/iter5_audit.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

DEFAULT_RUNS = ["two-layers", "ballet", "breakdancing", "basketball", "breakdancing_rigid", "breakdancing_iter5"]


@wp.kernel
def signed_distance_kernel(
    mesh_id: wp.uint64,
    points: wp.array(dtype=wp.vec3),
    max_dist: float,
    accuracy: float,
    inside: wp.array(dtype=wp.int32),
    depth: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    q = wp.mesh_query_point_sign_winding_number(mesh_id, points[i], max_dist, accuracy)
    if q.result and q.sign < 0.0:
        cp = wp.mesh_eval_position(mesh_id, q.face, q.u, q.v)
        inside[i] = 1
        depth[i] = wp.length(points[i] - cp)
    else:
        inside[i] = 0
        depth[i] = 0.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench-dir", type=Path, required=True,
                   help="Directory with one subfolder per run, each containing rollout.npz")
    p.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="Run subfolder names to audit")
    p.add_argument("--reference", default=None,
                   help="Run used as divergence reference (compared frame by frame with each audited run)")
    p.add_argument("--diverge-mm", type=float, default=50.0,
                   help="Mean per-vertex distance from the reference that counts as divergence")
    p.add_argument("--stride", type=int, default=5, help="Audit every N-th saved frame")
    p.add_argument("--max-dist", type=float, default=10.0, help="Maximum query distance in scene units (meters)")
    p.add_argument("--accuracy", type=float, default=2.0, help="Winding-number accuracy passed to Warp")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, default=Path("mesh_audit.json"))
    return p.parse_args()


def load_rollout(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def audit_frame(cloth: np.ndarray, body: np.ndarray, body_faces: np.ndarray, args, device):
    mesh = wp.Mesh(
        points=wp.array(np.ascontiguousarray(body, dtype=np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(np.ascontiguousarray(body_faces, dtype=np.int32).reshape(-1), dtype=wp.int32, device=device),
    )
    n = cloth.shape[0]
    pts = wp.array(np.ascontiguousarray(cloth, dtype=np.float32), dtype=wp.vec3, device=device)
    inside = wp.zeros(n, dtype=wp.int32, device=device)
    depth = wp.zeros(n, dtype=wp.float32, device=device)
    wp.launch(signed_distance_kernel, dim=n,
              inputs=[mesh.id, pts, float(args.max_dist), float(args.accuracy)],
              outputs=[inside, depth], device=device)
    wp.synchronize_device(device)
    return inside.numpy().astype(bool), depth.numpy()


def most_dynamic_window(body: np.ndarray, window: int = 180):
    """Start index of the saved-frame window with the largest body motion."""
    if body.shape[0] <= window:
        return 0 if body.shape[0] else None
    step = np.linalg.norm(np.diff(body, axis=0), axis=-1).mean(axis=1)
    csum = np.concatenate([[0.0], np.cumsum(step)])
    scores = csum[window:] - csum[:-window]
    return int(np.argmax(scores))


def audit_run(name: str, bench_dir: Path, reference, args, device) -> dict:
    data = load_rollout(bench_dir / name / "rollout.npz")
    cloth_all, body_all = data["positions"], data["body_positions"]
    body_faces = data["body_faces"]
    frames = cloth_all.shape[0]
    sampled = list(range(0, frames, args.stride))

    pct, max_depth, inside_depths = [], [], []
    for f in sampled:
        inside, depth = audit_frame(cloth_all[f], body_all[f], body_faces, args, device)
        pct.append(100.0 * inside.mean())
        max_depth.append(float(depth.max()) * 1000.0 if inside.any() else 0.0)
        if inside.any():
            inside_depths.append(depth[inside])

    pct = np.asarray(pct)
    comp = data.get("component_id")
    layers = int(len(np.unique(comp))) if comp is not None else None

    result = {
        "frames": int(frames),
        "cloth_verts": int(cloth_all.shape[1]),
        "cloth_tris": int(data["faces"].shape[0]),
        "body_verts": int(body_all.shape[1]),
        "body_tris": int(body_faces.shape[0]),
        "layers": layers,
        "sampled_frames": len(sampled),
        "avg_pct_cloth_verts_inside_body": round(float(pct.mean()), 4),
        "max_pct_cloth_verts_inside_body": round(float(pct.max()), 4),
        "max_winding_depth_mm": round(float(max(max_depth)), 3),
        "mean_winding_depth_mm_when_inside": round(float(np.concatenate(inside_depths).mean()) * 1000.0, 3) if inside_depths else 0.0,
        "worst_frame": int(sampled[int(np.argmax(pct))]),
        "most_dynamic_180f_start": most_dynamic_window(body_all),
        "diverge_frame_vs_reference": None,
    }

    if reference is not None and reference["positions"].shape == cloth_all.shape:
        mean_dist_mm = np.linalg.norm(cloth_all - reference["positions"], axis=-1).mean(axis=1) * 1000.0
        hits = np.nonzero(mean_dist_mm > args.diverge_mm)[0]
        result["diverge_frame_vs_reference"] = int(hits[0]) if hits.size else None
    return result


def main() -> None:
    args = parse_args()
    wp.init()
    device = wp.get_device(args.device)
    reference = load_rollout(args.bench_dir / args.reference / "rollout.npz") if args.reference else None

    out = {}
    for name in args.runs:
        ref = reference if (reference is not None and name != args.reference) else None
        out[name] = audit_run(name, args.bench_dir, ref, args, device)
        r = out[name]
        print(f"{name}: avg inside {r['avg_pct_cloth_verts_inside_body']}% "
              f"max {r['max_pct_cloth_verts_inside_body']}% max depth {r['max_winding_depth_mm']} mm", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
