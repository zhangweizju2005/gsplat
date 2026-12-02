"""Reproduce GARDEN_EXPERIMENTS §1 row 13 (25.685 dB) and the CameraOpt arms.

Goal
----
Row 13 of ``docs/GARDEN_EXPERIMENTS.zh.md`` is **COLMAP poses + Scal3R-depth
DGI initialisation** -- it predates ``parse_feedforward``, so "reproduce it
through the feedforward parser" is not a well-posed proposition. This script
rebuilds the construction the doc actually used, on this machine's data:

1. **Poses are the reference and are used as-is.** COLMAP (SfM) provides them;
   ``Sim3.apply_to_reference_poses`` returns the input and *raises* if the
   transform's target is not colmap, so applying the Scal3R->COLMAP similarity
   to the poses (the double transform behind the 12.29 dB arm) cannot be written
   by accident.
2. **Scal3R depth is multiplied by ``sim.s``** -- it travels from the Scal3R
   gauge into the COLMAP gauge with the geometry. This is the step
   ``parse_feedforward`` cannot express for a mixed-gauge bundle, and the reason
   every number produced by routing "Scal3R depth + COLMAP poses" through that
   parser is invalid (the DGI cloud ends up ``sim.s``-fold too close to the
   cameras: measured kNN spacing 1.257e-3 where this construction gives
   1.554e-3, a 5.5x compression).
3. **DGI unprojects with the depth grid's own intrinsics** (518x322), never the
   render intrinsics.
4. **The render K is the COLMAP intrinsic rescaled** from the model grid
   (5187x3361) to the decode grid. It is never the depth K.
5. **means_lr is stated as ``means_per_spacing``** -- kNN spacings per step --
   because the absolute value is a length and does not transfer across scenes.
6. **Normalisation is ``derive_scale(extent)``**, scale-only, matching doc §0
   (``s_norm = 1/trajectory_span = 0.080348``); ``scene_scale`` is then the
   depth p99 of the normalised cloud (doc: 1.0654). This is *not* what the
   current ``aerial`` profile does (``depth_p99`` gauge), which is one of the
   two reasons the profile cannot reproduce this arm.

Arms
----
``doc13``          COLMAP poses, decay_means=False  (doc §6 row 13 exactly)
``doc13_decay``    COLMAP poses, decay_means=True   (external team's 25.216 arm)
``s3r_pose``       Scal3R poses, no pose optimisation (CameraOpt baseline)
``s3r_pose_opt``   Scal3R poses + CameraOptModule   (the open question)

Depth supervision is OFF in every arm (doc §0: pure RGB).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surfel.config import build_config
from surfel.data import read_colmap_model, read_depth, resolve_image_dir
from surfel.data.dataset import read_rgb
from surfel.data.dgi import DgiConfig, build_dgi_cloud
from surfel.data.gauge import (
    Sim3,
    apply_gauge,
    camera_extent,
    check_pose_point_consistency,
    depth_quantiles,
    derive_scale,
    derive_scene_scale,
    estimate_sim3,
    sim3_residual,
    trajectory_span,
)
from surfel.data.scal3r import read_scal3r
from surfel.data.scene import Camera, Scene, scene_subset
from surfel.train import Trainer

GARDEN = os.environ.get(
    "GARDEN_DATA", "/media/aic/workspace1/Datasets/mipnerf360/garden")
SCAL3R = os.environ.get("GARDEN_SCAL3R", "/tmp/garden_full/ff/scal3r")

# Native resolution of this dataset copy: only images_4 exists and it decodes
# to 1297x840, so that IS the largest available original size.
RES_W, RES_H = 1297, 840
TARGET_FOOTPRINT_PX = 1.5          # one depth sample per ~1.5 render pixels
MAX_INIT_POINTS = 1_500_000        # doc §0: DGI 1.50M
TEST_EVERY = 8                     # doc §0: 161 train / 24 val

# doc-recorded constants, printed next to the measured ones so a mismatch is
# visible instead of silently absorbed.
DOC = {"s_norm": 0.080348, "scene_scale": 1.0654, "spacing": 1.4318e-3,
       "sim_s": 5.130892, "residual": 0.0030, "f_depth": 379.918}


def build_scene(pose_source: str = "colmap",
                target_footprint_px: float = TARGET_FOOTPRINT_PX):
    """Mixed-gauge scene: Scal3R depth, reference poses, extent normalisation."""
    model = read_colmap_model(GARDEN)
    image_dir, _ = resolve_image_dir(GARDEN, ["images", "rgb", "images_2", "images_4"])
    scal3r = read_scal3r(SCAL3R, image_dir=str(image_dir))

    cmap = {im.name: im for im in model.sorted_images()}
    sidx = {n: i for i, n in enumerate(scal3r.names)}
    common = sorted(set(cmap) & set(sidx))
    if len(common) != len(cmap):
        raise SystemExit(f"only {len(common)}/{len(cmap)} frames matched by name")

    # Sim(3): Scal3R camera centres -> COLMAP camera centres.
    sim = estimate_sim3(
        np.stack([scal3r.cam_to_worlds[sidx[n]][:3, 3] for n in common]),
        np.stack([cmap[n].camera_center for n in common]),
        source="scal3r", target="colmap",
    )
    src_c = np.stack([scal3r.cam_to_worlds[sidx[n]][:3, 3] for n in common])
    ref_c = np.stack([cmap[n].camera_center for n in common])
    rms, _ = sim3_residual(src_c, ref_c, sim)
    span = trajectory_span(ref_c)
    residual = rms / span

    cams, depths, depth_Ks, c2ws, images = [], [], [], [], []
    for name in common:
        cm_cam = model.cameras[cmap[name].camera_id]
        # Rule 4: render K from the COLMAP model grid, rescaled to decode size.
        K = np.array(cm_cam.K, copy=True)
        K[0, :] *= RES_W / cm_cam.width
        K[1, :] *= RES_H / cm_cam.height
        if pose_source == "colmap":
            # Rule 1: reference poses pass through unchanged (guarded helper).
            c2w = sim.apply_to_reference_poses(cmap[name].cam_to_world[None])[0]
            # Rule 2: Scal3R depth follows the gauge into COLMAP units.
            depth = read_depth(scal3r.depth_paths[sidx[name]]) * sim.s
        elif pose_source == "scal3r":
            # Same gauge throughout: Scal3R poses with Scal3R depth.
            c2w = scal3r.cam_to_worlds[sidx[name]]
            depth = read_depth(scal3r.depth_paths[sidx[name]])
        else:
            raise SystemExit(f"unknown pose_source {pose_source!r}")
        cams.append(Camera(
            name=name, image_path=image_dir / name, K=K, width=RES_W,
            height=RES_H, cam_to_world=np.asarray(c2w, dtype=np.float64),
            depth_K=scal3r.Ks[sidx[name]], depth_hw=scal3r.depth_hw,
            depth_path=scal3r.depth_paths[sidx[name]], index=len(cams),
        ))
        depths.append(depth)
        depth_Ks.append(scal3r.Ks[sidx[name]])
        c2ws.append(np.asarray(c2w, dtype=np.float64))
        images.append(read_rgb(image_dir / name))
    c2ws = np.stack(c2ws)

    # Rule 3 lives inside build_dgi_cloud (per-frame depth-grid intrinsics).
    f_depth = float(np.mean([depth_Ks[0][0, 0], depth_Ks[0][1, 1]]))
    f_render = float(np.mean([cams[0].K[0, 0], cams[0].K[1, 1]]))
    stride = max(1, int(round(target_footprint_px * f_depth / f_render)))
    points, point_rgb = build_dgi_cloud(
        depths, depth_Ks, c2ws, images,
        cfg=DgiConfig(stride=stride), max_points=MAX_INIT_POINTS,
    )

    scene = Scene(cameras=cams, points=points, point_rgb=point_rgb)
    # Rule 6: scale-only similarity from the *poses actually used*.
    s_norm, _ = derive_scale(c2ws[:, :3, 3], None, "extent")
    c2ws_n, points_n, _, _ = apply_gauge(
        cam_to_worlds=c2ws, points=points,
        sim3=Sim3(np.eye(3), s_norm, np.zeros(3)),
        apply_to_depth=False, source="normalize",
    )
    for cam, c2w_n in zip(scene.cameras, c2ws_n):
        cam.cam_to_world = c2w_n
    scene.points = points_n
    q = depth_quantiles(c2ws_n, points_n)
    scene.camera_extent = camera_extent(c2ws_n)
    scene.scene_scale, ss_source = derive_scene_scale(q, scene.camera_extent)
    scene.depth_p01, scene.depth_p50, scene.depth_p99 = q["p01"], q["p50"], q["p99"]

    from surfel.model.splats import knn_mean_distance_rms
    spacing = float(knn_mean_distance_rms(
        torch.as_tensor(scene.points, dtype=torch.float32)).median())

    meta = {
        "pose_source": pose_source, "frames": len(common),
        "sim_s": float(sim.s), "sim_residual": float(residual),
        "stride": stride, "points": int(points_n.shape[0]),
        "s_norm": float(s_norm), "scene_scale": float(scene.scene_scale),
        "scene_scale_source": ss_source, "spacing": spacing,
        "f_depth": f_depth, "f_render": f_render,
        "depth_grid": list(scal3r.depth_hw), "res": [RES_W, RES_H],
    }
    return scene, meta


def make_split(scene: Scene, test_every: int = TEST_EVERY):
    idx = np.arange(len(scene.cameras))
    val_mask = idx % test_every == 0

    class Pair:
        def __init__(self, train, val):
            self.train, self.val = train, val

    return Pair(scene_subset(scene, idx[~val_mask]),
                scene_subset(scene, idx[val_mask]))


def run(*, arm: str, pose_source: str, rel_step: float = 0.01,
        grow_grad2d: float = 2e-4, grow_scale3d: float = 0.003,
        max_steps: int = 7000, decay_means: bool = False,
        pose_opt: bool = False, pose_opt_lr: float = 1e-4,
        out_dir: str | None = None, log_fn=print):
    t0 = time.time()
    scene, meta = build_scene(pose_source=pose_source)
    geo = check_pose_point_consistency(scene)
    log_fn(f"[scene] {meta['res'][0]}x{meta['res'][1]}  frames={meta['frames']}  "
           f"poses={pose_source}  sim.s={meta['sim_s']:.4f} "
           f"(doc {DOC['sim_s']})  residual={meta['sim_residual']:.3%} "
           f"(doc {DOC['residual']:.1%})")
    log_fn(f"[geom ] stride={meta['stride']}  pts={meta['points']:,}  "
           f"s_norm={meta['s_norm']:.6f} (doc {DOC['s_norm']})  "
           f"scene_scale={meta['scene_scale']:.5f} (doc {DOC['scene_scale']})  "
           f"spacing={meta['spacing']:.4e} (doc {DOC['spacing']:.4e})")
    log_fn(f"[geom ] footprint={geo['radius_p50']:.2f}px  "
           f"visible={geo['visible_frac']:.1%}  "
           f"f_depth={meta['f_depth']:.3f} (doc {DOC['f_depth']})")

    split = make_split(scene)
    cfg = build_config(overrides=[
        f"data.path={GARDEN}",
        "data.split_mode=experiment",
        f"data.test_every={TEST_EVERY}",
        "data.init_points=sparse",
        "data.depth.enabled=false",
        "gauge.mode=none",
        "gauge.scale_source=extent",
        "model.sh_degree=3",
        "model.packed=false",
        "loss.ssim_lambda=0.2",
        "loss.dist_weight=0.1",
        "loss.dist_start_iter=3000",
        "loss.normal_weight=0.05",
        "loss.normal_start_iter=2000",
        f"train.max_steps={max_steps}",
        f"train.eval_steps=[{max_steps}]",
        "train.save_steps=[]",
        "train.cache_images=true",
        "train.batch_size=1",
        f"train.lr.decay_means={str(decay_means).lower()}",
        "train.lr.means_final_ratio=0.01",
        f"train.lr.means_per_spacing={rel_step}",
        "train.spatial_lr_scale=1.0",
        f"density.grow_grad2d={grow_grad2d}",
        f"density.grow_scale3d={grow_scale3d}",
        "density.prune_scale3d=0.1",
        "density.prune_opa=0.005",
        "density.refine_start_iter=500",
        f"density.refine_stop_iter={max_steps}",
        "density.refine_every=100",
        "density.reset_every=3000",
        "density.dead_check_events=200",
        f"train.pose_opt={str(pose_opt).lower()}",
        f"train.pose_opt_lr={pose_opt_lr}",
        f"train.out_dir={out_dir}",
    ])
    trainer = Trainer(cfg, split, log_fn=log_fn)
    result = trainer.fit()
    stats = trainer.instrumented.stats
    summary = {
        "arm": arm, "pose_source": pose_source, "rel_step": rel_step,
        "decay_means": decay_means, "pose_opt": pose_opt,
        "pose_opt_lr": pose_opt_lr if pose_opt else None,
        "grow_grad2d": grow_grad2d, "grow_scale3d": grow_scale3d,
        "max_steps": max_steps,
        "psnr": round(result.get("val/psnr", float("nan")), 4),
        "ssim": round(result.get("val/ssim", float("nan")), 4),
        "gs": len(trainer.params["means"]),
        "dup": stats.total_duplicated, "split": stats.total_split,
        "prune": stats.total_pruned, "resets": stats.reset_events,
        "minutes": round((time.time() - t0) / 60, 1), **meta,
    }
    log_fn("RESULT " + json.dumps(summary))
    return summary


ARMS = {
    # name: (pose_source, decay_means, pose_opt, pose_opt_lr)
    "doc13":        ("colmap", False, False, None),
    "doc13_decay":  ("colmap", True,  False, None),
    "s3r_pose":     ("scal3r", False, False, None),
    "s3r_pose_opt": ("scal3r", False, True,  1e-4),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--rel-step", type=float, default=0.01)
    ap.add_argument("--grow-grad2d", type=float, default=2e-4)
    ap.add_argument("--grow-scale3d", type=float, default=0.003)
    ap.add_argument("--max-steps", type=int, default=7000)
    ap.add_argument("--pose-opt-lr", type=float, default=None,
                    help="override the CameraOpt learning rate (s3r_pose_opt)")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)

    pose_source, decay, pose_opt, lr = ARMS[a.arm]
    if a.pose_opt_lr is not None:
        lr = a.pose_opt_lr
    out = a.out_dir or os.path.join(
        os.environ.get("GARDEN_OUT", os.path.expanduser("~/garden_repro")),
        a.arm)
    return run(arm=a.arm, pose_source=pose_source, rel_step=a.rel_step,
               grow_grad2d=a.grow_grad2d, grow_scale3d=a.grow_scale3d,
               max_steps=a.max_steps, decay_means=decay,
               pose_opt=pose_opt, pose_opt_lr=lr or 1e-4, out_dir=out)


if __name__ == "__main__":
    main()
