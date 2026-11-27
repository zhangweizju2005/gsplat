"""Runtime scene-geometry diagnostics: is this cloud consistent with these poses?

These checks are *defence in depth*, not proof. A similarity applied to the
wrong side of a transform is itself a similarity, so it leaves every internal
ratio of a scene unchanged (see :func:`check_pose_point_consistency`'s measured
table) -- the real defence against gauge errors is the direction guard on
:class:`surfel.data.gauge.Sim3`. What a projected footprint can catch is the
severe end: sub-pixel splats, points behind the cameras, a cloud that does not
cover the views at all.

They live apart from gauge.py because they are not gauge algebra: they measure
a finished (camera, points, K) triple and report numbers a caller can log and
compare across runs.
"""

from __future__ import annotations

from typing import List

import numpy as np


class GaugeMismatchError(ValueError):
    """Raised when a pose source and a depth source cannot be combined as-is."""


def projected_footprint_px(
    cam_to_worlds: np.ndarray,
    points: np.ndarray,
    Ks: np.ndarray,
    *,
    max_cameras: int = 16,
    max_points: int = 50_000,
    seed: int = 0,
) -> dict:
    """Median projected radius, in pixels, of the point cloud seen by the cameras.

    This is the one quantity here that is **not** gauge-invariant in a useful
    way, because it compares a *world* length against a *camera-space* depth:

        radius_px ≈ focal * point_spacing_3d / z

    A similarity transform scales the spacing and ``z`` together, so the radius
    is invariant -- which is exactly why it cannot be fooled by normalisation,
    and also why it *does* reveal the real failure: if the poses and the points
    are not in the same gauge, ``z`` is wrong relative to the spacing and the
    radius comes out too small.

    Measured on garden at 1297x840: a correct DGI cloud gives median radius
    ~1.6 px; a run where the poses had been transformed twice gave ~0.3 px and
    left 41% of the frame uncovered.

    Returns a dict with ``radius_p50``/``radius_p10``/``visible_frac`` plus the
    inputs that produced them, so a caller can log why a check passed.
    """
    c2w = np.asarray(cam_to_worlds, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64)
    Ks = np.asarray(Ks, dtype=np.float64)
    if pts.shape[0] < 8 or c2w.shape[0] == 0:
        return {"radius_p50": float("nan"), "radius_p10": float("nan"),
                "visible_frac": 0.0, "n_sampled": 0}

    rng = np.random.default_rng(seed)

    # Point spacing must be measured on the *full* cloud, then the camera loop
    # may work on a sample. Getting that order backwards is what made this
    # function report an 8.51 px footprint on garden where the analytic answer
    # is 2.54 px: measuring nearest-neighbour distance on a 50k subsample of a
    # 1.5M-point cloud inflates it by 3.1x, because the subsample really is
    # that much sparser. The tree is built on every point (one pass), the query
    # is limited to ``max_points`` rows.
    #
    # The statistic is the one the initialiser uses -- the RMS over the k-1
    # nearest distances, matching ``distCUDA2`` in ``create_splats_2dgs`` -- so
    # the reported radius describes the model that will actually be built, not
    # a slightly smaller one. RMS is ~1.3x the plain nearest distance on an
    # irregular cloud, which is precisely the factor that decides whether a
    # splat clears the rasteriser's ``radius_clip``.
    from scipy.spatial import cKDTree

    full = pts
    tree = cKDTree(full)
    k = min(4, full.shape[0])
    idx = rng.choice(full.shape[0], max_points, replace=False) \
        if full.shape[0] > max_points else np.arange(full.shape[0])
    d, _ = tree.query(full[idx], k=k, workers=-1)
    d = np.atleast_2d(d)
    # Column 0 is the point itself (distance 0).
    spacing = float(np.median(np.sqrt((d[:, 1:] ** 2).mean(axis=-1))))

    if full.shape[0] > max_points:
        pts = full[idx]

    step = max(1, c2w.shape[0] // max_cameras)
    radii: List[float] = []
    visible = 0
    total = 0
    for ci in range(0, c2w.shape[0], step):
        try:
            w2c = np.linalg.inv(c2w[ci])
        except np.linalg.LinAlgError:  # pragma: no cover
            continue
        # A single shared intrinsic is a legitimate input (COLMAP models often
        # have one camera shared by every frame); index it, do not walk off the
        # end of the array.
        if Ks.ndim != 3:
            K = Ks
        elif Ks.shape[0] == 1:
            K = Ks[0]
        else:
            K = Ks[ci]
        pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        ok = z > 1e-9
        total += int(z.size)
        visible += int(ok.sum())
        if ok.any():
            f = 0.5 * (float(K[0, 0]) + float(K[1, 1]))
            radii.append(f * spacing / float(np.median(z[ok])))

    if not radii:
        return {"radius_p50": float("nan"), "radius_p10": float("nan"),
                "visible_frac": 0.0, "n_sampled": len(pts)}
    return {
        "radius_p50": float(np.median(radii)),
        "radius_p10": float(np.quantile(radii, 0.1)),
        "visible_frac": float(visible) / max(total, 1),
        "spacing": spacing,
        "n_sampled": len(pts),
    }


def check_pose_point_consistency(
    scene,
    *,
    min_radius_px: float = 0.2,
    max_radius_px: float = 400.0,
    min_visible_frac: float = 0.5,
    raise_on_fail: bool = False,
) -> dict:
    """Measure a scene's camera/point geometry and flag *gross* inconsistencies.

    **This cannot detect every gauge error, and that is a measured fact, not a
    limitation of effort.** A similarity applied to the wrong side of a
    transform is itself a similarity, so it leaves every internal ratio of the
    scene unchanged. Measured on garden, comparing a correct DGI cloud against
    one built from double-transformed poses:

    =======================  ==============  ===================
    statistic                 correct         double-transformed
    =======================  ==============  ===================
    point-extent / cam-extent  0.99            0.79   (-20%)
    z_p50 / cam_nn             9.49            7.33   (-23%)
    pt_radius / cam_radius     0.99            0.79   (-20%)
    camera radius (absolute)   4.549          22.908  (5.0x)
    camera-space z (absolute)  4.827          19.169  (4.0x)
    radius_p50 @324x210        2.71 px         0.78 px
    radius_p50 @1297x840       8.44 px         3.25 px
    =======================  ==============  ===================

    Every ratio moves by less than 25% -- comfortably inside the normal
    variation between datasets -- while the absolute quantities move 4-5x. And
    normalisation divides precisely those absolute quantities back out, which is
    why it can never fix this class of error.

    So the real defence is the direction guard on :class:`Sim3`; see
    :meth:`Sim3.apply_to_scal3r_poses` and
    :meth:`Sim3.apply_to_reference_poses`. This function is a diagnostic that
    catches only the *severe* cases (sub-pixel splats, everything behind the
    cameras) and reports the numbers otherwise, so a caller can log them and
    compare runs.

    ``raise_on_fail=False`` is the default on purpose: for an incomplete check a
    warning carrying the measurements is more useful than a hard abort.
    """
    c2w = scene.cam_to_worlds() if hasattr(scene, "cam_to_worlds") else scene[0]
    pts = scene.points if hasattr(scene, "points") else scene[1]
    Ks = scene.Ks() if hasattr(scene, "Ks") else scene[2]

    stats = projected_footprint_px(c2w, pts, Ks)
    r50 = stats["radius_p50"]
    vis = stats["visible_frac"]
    reasons: list = []

    if not np.isfinite(r50):
        reasons.append(
            "no point fell in front of any sampled camera "
            f"(visible_frac={vis:.2%}) -- a strong gauge-mismatch signal"
        )
    else:
        if r50 < min_radius_px:
            reasons.append(
                f"median projected radius {r50:.3f} px < {min_radius_px} px: "
                "splats are sub-pixel and the rasteriser will drop them"
            )
        if r50 > max_radius_px:
            reasons.append(
                f"median projected radius {r50:.1f} px > {max_radius_px} px"
            )
        if vis < min_visible_frac:
            reasons.append(f"only {vis:.1%} of points are in front of the cameras")

    stats["ok"] = not reasons
    stats["reasons"] = reasons
    # Record the absolute scale so a caller can compare it against a reference
    # run -- the only signal that actually discriminates (see the docstring).
    stats["camera_radius"] = float(
        np.linalg.norm(c2w[:, :3, 3] - np.median(c2w[:, :3, 3], axis=0), axis=1).max()
    )
    if reasons and raise_on_fail:
        raise GaugeMismatchError(
            "pose/point gauge inconsistency: "
            + "; ".join(reasons)
            + f". (spacing={stats.get('spacing', float('nan')):.6g}, "
            f"radius_p10={stats.get('radius_p10', float('nan')):.4g}, "
            f"camera_radius={stats['camera_radius']:.4g}, "
            f"n={stats.get('n_sampled', 0)}). Most likely cause: a Sim(3) applied "
            "to data already in the target gauge. Note that normalisation cannot "
            "fix this -- it divides out exactly the absolute scale that changed."
        )
    return stats


__all__ = [
    "GaugeMismatchError",
    "projected_footprint_px",
    "check_pose_point_consistency",
]
