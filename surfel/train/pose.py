"""Photometric pose refinement (off by default).

This exists because reproducing the project's pose-optimisation comparison needs
the same mechanism, not because it is recommended. The measured record is
gauge-dependent, and conflating the two gauges is what made an earlier reading
of it wrong:

* on the **mixed**-gauge benches it has been negative in every arm tried:
  -0.27 dB on strip0, -1.20 dB on flight0, -2.30 dB on the mixed-D arm;
* on the **single**-gauge Scal3R bench (poses and depth from one run) it is
  positive: 20.444 -> ~21.4 dB, but only with the full recipe below. A constant
  LR alone reaches the same val while paying a 2.62 dB "wander tax" on a
  perfect-pose bench, i.e. it perturbs poses that were already right;
* a frozen-pose, pure-photometric bundle adjustment **diverged monotonically**
  (rotation error 1.15 deg -> 12.87 deg over 30k steps, 0 of 264 frames
  improved) while the *training* loss still fell -- because the global
  photometric optimum is not at the GT poses;
* the amount a pose can move is bounded by Adam's budget, ``lr * sqrt(N)``-ish,
  so on a large scene the translation update is frozen unless the world has
  been normalised first.

So: the mechanism is here, it is honest about what it does, and it is off.
Enable it to reproduce a comparison, not to improve a result.

The parameterisation is a right-multiplication in the camera frame
(``R' = R * dR``, ``t' = t + dt``), which keeps the update well-conditioned
regardless of where the camera sits in the world -- the alternative
(world-frame translation deltas) makes the effective learning rate depend on
distance from the origin, which is exactly the pathology normalisation avoids.

The three schedule knobs (:func:`pose_lr_at`, gradient accumulation) are in this
module rather than the trainer so the recipe's arithmetic is testable without a
GPU: the measured configuration is a *shape* (decay over an absolute horizon,
accumulate N frames per step), and a shape is what silently drifts when it is
re-derived inline.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor


def pose_lr_at(
    step: int,
    *,
    lr_init: float,
    lr_final: Optional[float],
    horizon: int,
    warmup_steps: int = 0,
) -> float:
    """Pose LR at ``step``: geometric decay to ``lr_final`` by ``horizon``, then hold.

    ``lr_final=None`` means "no schedule" (constant ``lr_init``), which is what
    the archived arms used.

    ``horizon`` is an **absolute** step count, not a fraction of the run. The
    distinction is a measured failure, not a style choice: spreading a 100x
    decay over a 30k budget parked the LR in the churn band for 15k steps and
    reproduced the constant-LR pathologies (net/path 0.194 -> 0.059) while val
    did not improve. Holding the 7k horizon at 30k kept the good dynamics.

    The decay is geometric (log-linear) because an optimiser LR is a
    multiplicative quantity; linear interpolation would spend most of the
    schedule in the fast region.

    ``warmup_steps`` ramps linearly from 0 over that many steps. Measured and
    **not** recommended (delaying the start made the residual worse: 2.50e-3
    vs 1.65e-3 at a 3k delay; the early movement was productive), so it
    defaults to 0 -- it exists only to reproduce the arms that tested it.
    """
    s = int(step)
    if warmup_steps > 0 and s < warmup_steps:
        return float(lr_init) * (s / float(warmup_steps))
    if lr_final is None:
        return float(lr_init)
    t = min(max(s / float(max(1, horizon)), 0.0), 1.0)
    # log-space interpolation; lr_final <= lr_init is enforced by the schema.
    return float(
        lr_init * (float(lr_final) / float(lr_init)) ** t
    )


def pose_step_due(step: int, accum: int) -> bool:
    """Whether the pose optimiser should step at ``step`` given accumulation.

    ``accum=1`` steps every iteration; ``accum=25`` steps once per 25. The pose
    gradient is *not* re-zeroed on skipped iterations, which is what turns the
    per-frame gradient into a 25-frame average and removes the oscillation.
    """
    n = max(1, int(accum))
    return (int(step) + 1) % n == 0



def _six_dof_to_matrix(d6: Tensor) -> Tensor:
    """``[..., 6]`` (rotation vector, translation) -> ``[..., 4, 4]``.

    Uses a Rodrigues exponential map rather than a 6D rotation representation:
    the update magnitude, not just its direction, has to be controllable, and
    the matrix exponential gives that directly.
    """
    rot = d6[..., :3]
    trans = d6[..., 3:]
    theta = rot.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    axis = rot / theta
    zero = torch.zeros_like(theta[..., 0])
    K = torch.stack(
        [
            zero, -axis[..., 2], axis[..., 1],
            axis[..., 2], zero, -axis[..., 0],
            -axis[..., 1], axis[..., 0], zero,
        ],
        dim=-1,
    ).reshape(*rot.shape[:-1], 3, 3)
    eye = torch.eye(3, device=d6.device, dtype=d6.dtype).expand_as(K)
    sin = torch.sin(theta).unsqueeze(-1)
    cos = torch.cos(theta).unsqueeze(-1)
    R = eye + sin * K + (1.0 - cos) * (K @ K)

    M = torch.zeros(*d6.shape[:-1], 4, 4, device=d6.device, dtype=d6.dtype)
    M[..., :3, :3] = R
    M[..., :3, 3] = trans
    M[..., 3, 3] = 1.0
    return M


class CameraOptModule(torch.nn.Module):
    """Per-image pose deltas, applied in the camera frame."""

    def __init__(self, n: int) -> None:
        super().__init__()
        self.deltas = torch.nn.Parameter(torch.zeros(n, 6))

    def zero_init(self) -> None:
        with torch.no_grad():
            self.deltas.zero_()

    def forward(self, cam_to_worlds: Tensor, indices: Tensor) -> Tensor:
        d = _six_dof_to_matrix(self.deltas[indices])
        return cam_to_worlds @ d

    def pose_drift(self, indices: Tensor) -> dict:
        """Magnitude of the accumulated correction, for monitoring."""
        with torch.no_grad():
            d6 = self.deltas[indices]
            rot = d6[:, :3].norm(dim=-1)
            trans = d6[:, 3:].norm(dim=-1)
        return {
            "rot_deg_median": float(torch.rad2deg(rot.median())) if rot.numel() else 0.0,
            "trans_median": float(trans.median()) if trans.numel() else 0.0,
        }


__all__ = ["CameraOptModule", "pose_lr_at", "pose_step_due"]
