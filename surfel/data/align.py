"""Rigid multi-source alignment: fit and gate a Sim(3) between pose sets.

This is the ingest-side glue for mixing sources (Scal3R poses into a COLMAP
gauge, or any two pose sets that observe the same camera centres). The fitting
math lives in :mod:`surfel.data.gauge` (Umeyama with a reflection guard and
direction-tagged transforms); what this module adds is the *matching* and the
*residual gate* -- the two places where "the two pose sets are not actually the
same scene" has to be caught before a silently wrong similarity reaches
training.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from ..config import Config
from .errors import DatasetError
from .gauge import Sim3, estimate_sim3, sim3_residual, trajectory_span


def align_to_reference(
    source_c2ws: np.ndarray,
    reference_c2ws: np.ndarray,
    *,
    max_residual: float = 0.05,
    source: str = "scal3r",
    target: str = "colmap",
) -> Tuple[Sim3, dict]:
    """Fit and validate the Sim(3) taking ``source`` poses into ``reference``.

    A similarity can always be fitted; the *residual* is what says whether the
    two trajectories are actually the same scene. Measured on one real pair the
    residual was 8.6e-8 when the sources shared a gauge and 11.1% when they did
    not -- six orders of magnitude apart, so the threshold is not delicate.

    ``max_residual`` is normally supplied from ``cfg.gauge.sim3_max_residual``.
    ``source``/``target`` are recorded on the returned transform so its guarded
    apply helpers can reject a wrong-side application.
    """
    if source_c2ws.shape[0] != reference_c2ws.shape[0]:
        raise DatasetError(
            f"align requires matched frames: {source_c2ws.shape[0]} vs "
            f"{reference_c2ws.shape[0]}"
        )
    src_c = source_c2ws[:, :3, 3]
    ref_c = reference_c2ws[:, :3, 3]
    sim = estimate_sim3(src_c, ref_c, source=source, target=target)
    rms, mx = sim3_residual(src_c, ref_c, sim)
    span = trajectory_span(ref_c)
    frac = rms / span if span > 0 else float("inf")
    report = {
        "scale": sim.s,
        "rms": rms,
        "max": mx,
        "span": span,
        "residual_fraction": frac,
        "ok": frac <= max_residual,
    }
    if not report["ok"]:
        raise DatasetError(
            f"Sim(3) residual {frac:.3%} exceeds the {max_residual:.1%} threshold "
            f"(rms {rms:.4g} over a trajectory span of {span:.4g}). The two "
            "trajectories are not the same scene in two gauges -- most often "
            "because one side is already aligned and the other is raw, or "
            "because the frame correspondence is wrong."
        )
    return sim, report


def align_scal3r_to_colmap(
    scal3r_cam_to_worlds,
    scal3r_names,
    colmap_model,
    cfg: Config,
) -> Tuple[Sim3, dict]:
    """Align a Scal3R reconstruction into a COLMAP model's gauge.

    This is the one-line glue the "mixed source" path needs: fit the Sim(3) on
    matched camera centres, gate it with ``cfg.gauge.sim3_max_residual``, and
    return the transform to apply to Scal3R poses *and* depth together.

    Frames are matched by name. That is why :mod:`surfel.data.scal3r` resolves
    Scal3R's zero-padded indices to the original filenames -- with the indices
    left in place this function matched 0 of 185 garden frames and reported
    nothing, which is the failure mode it is written to avoid.

    Returns ``(sim3, report)``. ``report`` carries ``scale``/``rms``/
    ``residual_fraction`` so the caller can log *why* the gate passed.
    """
    cmap = {im.name: im for im in colmap_model.sorted_images()}
    s_index = {n: i for i, n in enumerate(scal3r_names)}
    common = sorted(set(cmap) & set(s_index))
    if not common:
        raise DatasetError(
            "no frame name overlaps between the Scal3R run and the COLMAP "
            f"model ({len(s_index)} vs {len(cmap)} frames). Check that the "
            "Scal3R reader resolved name_map.json: its names must be the "
            "original filenames, not the zero-padded indices."
        )
    sim, report = align_to_reference(
        np.asarray(scal3r_cam_to_worlds)[[s_index[n] for n in common]],
        np.stack([cmap[n].cam_to_world for n in common]),
        max_residual=cfg.gauge.sim3_max_residual,
        source="scal3r",
        target="colmap",
    )
    report["n_matched"] = len(common)
    report["n_scal3r"] = len(s_index)
    report["n_colmap"] = len(cmap)
    report["frames"] = common
    return sim, report


__all__ = [
    "align_to_reference",
    "align_scal3r_to_colmap",
]
