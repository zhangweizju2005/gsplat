"""Checkpoint semantics for resume: serialise, restore, migrate, and verify.

This module owns everything a resume needs *besides* the training loop: how a
strategy's running state is (de)serialised, how Adam momenta travel across a
parameter-count change, how the shuffle generator is fast-forwarded so batch
order continues, and the identity assertion that turned the project's worst bug
into a hard error.

The worst bug, for the record: ``Trainer.load`` used to replace
``self.params[k]`` with a fresh ``Parameter`` whenever the checkpoint's shape
differed from the freshly initialised model. The optimisers kept referencing
the *orphaned* tensors, so every ``opt.step()`` updated nothing that gets
rendered -- while loss and metrics kept looking normal. Everything here follows
from that lesson: parameters are resized in place, optimiser references are
verified by identity, and any migration that cannot be proven is refused loudly
or reported, never swallowed.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch

from ..model.splats import _make_adam


def serialise_strategy_state(state: Any) -> Optional[Dict[str, Any]]:
    """Convert a strategy state dict into something ``torch.save``-friendly.

    The state may hold tensors (``grad2d``, ``count``, ``radii``), scalars
    (``scene_scale``) and a 51x51 binomial table. Tensors are moved to CPU and
    non-tensor scalars are kept as-is; anything not trivially serialisable is
    dropped rather than silently pickled into an unusable object.
    """
    if not isinstance(state, dict):
        return None
    out: Dict[str, Any] = {}
    for k, v in state.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().cpu()
        elif isinstance(v, (int, float, bool, str)) or v is None:
            out[k] = v
        # Anything else (closures, references) is intentionally skipped: it
        # cannot be restored meaningfully and would make the checkpoint fragile.
    return out


def fast_forward_loader(
    gen: torch.Generator, n_items: int, batch_size: int, steps: int
) -> int:
    """Position a shuffle generator at the epoch containing ``steps``.

    ``DataLoader(shuffle=True, generator=g)`` draws one permutation per epoch
    (``torch.randperm(n, generator=g)``) and consumes ``per_epoch =
    ceil(n / batch_size)`` batches from it before drawing the next. To make a
    resumed run see the same batch order the uninterrupted run would have seen,
    the generator must be advanced past the permutations of the *completed*
    epochs, and the caller must then skip the batches already consumed inside
    the current epoch.

    Returns the number of batches to skip.
    """
    if steps <= 0 or n_items <= 0:
        return 0
    per_epoch = max(1, math.ceil(n_items / max(1, batch_size)))
    completed_epochs = int(steps) // per_epoch
    for _ in range(completed_epochs):
        torch.randperm(n_items, generator=gen)
    return int(steps) % per_epoch


def rebuild_optimizers(
    params: Dict[str, torch.nn.Parameter],
    lrs: Dict[str, float],
    *,
    batch_size: int,
    device,
) -> Dict[str, torch.optim.Optimizer]:
    """Build optimisers over *existing* parameter objects.

    :func:`~surfel.model.splats.build_optimizers` takes a ``SplatInit`` and wraps
    the tensors it holds. On resume the live tensors are the ones in
    ``self.params`` (possibly resized by a checkpoint), so the optimizer must be
    constructed from those identities, not from the original initialisation.
    The batch-size scaling is gsplat's convention and is reproduced exactly as
    ``build_optimizers`` does it.
    """
    sqrt_b = math.sqrt(batch_size)
    optimizers: Dict[str, torch.optim.Optimizer] = {}
    for name, param in params.items():
        optimizers[name] = _make_adam(
            param,
            lr=float(lrs[name]) * sqrt_b,
            eps=1e-15 / sqrt_b,
            betas=(1 - batch_size * (1 - 0.9), 1 - batch_size * (1 - 0.999)),
        )
    return optimizers


def restore_optimizer_state(
    optimizers: Dict[str, torch.optim.Optimizer],
    saved: Dict[str, Any],
) -> None:
    """Load Adam momenta, tolerating a size change in an individual group.

    ``load_state_dict`` raises when the tensor shapes disagree, and a strategy
    may have changed only *one* parameter's count. Per-optimiser guarding keeps
    the restorable groups restorable instead of discarding all of them.
    """
    for name, opt in optimizers.items():
        state = saved.get(name)
        if state is None:
            continue
        try:
            opt.load_state_dict(state)
        except (ValueError, KeyError) as exc:
            # Reported rather than swallowed: the caller decides whether a
            # restarted momentum is acceptable.
            print(
                f"WARNING: could not restore optimizer[{name!r}] state ({exc}); "
                "its momenta restart from zero"
            )


def migrate_optimizer_state_prefix(
    optimizers: Dict[str, torch.optim.Optimizer],
    saved: Optional[Dict[str, Any]],
    params: Dict[str, torch.nn.Parameter],
) -> int:
    """Carry over the leading rows of a saved optimiser state.

    Adam's ``exp_avg`` / ``exp_avg_sq`` / ``step`` describe Gaussians, so a
    resume into a differently sized model cannot load them wholesale -- but the
    first ``min(saved_n, live_n)`` rows are still valid, because the checkpoint
    and the live model share their ``min`` prefix (the live model was
    initialised from the same cloud and then grew, or the checkpoint grew).
    Rows beyond that start at zero, which is the same state a new Gaussian has.

    Returns the number of rows migrated, for the resume log line.
    """
    if not saved:
        return 0
    migrated = 0
    for name, opt in optimizers.items():
        state = saved.get(name)
        if not state:
            continue
        live_param = opt.param_groups[0]["params"][0]
        live_n = int(live_param.shape[0])
        per_param = state.get("state", {})
        for saved_idx, saved_state in per_param.items():
            rows = {
                k: v
                for k, v in saved_state.items()
                if isinstance(v, torch.Tensor) and v.dim() >= 1 and v.shape[0] <= live_n
            }
            if not rows:
                continue
            n = min(int(next(iter(rows.values())).shape[0]), live_n)
            new_state: Dict[str, Any] = {}
            for k, v in saved_state.items():
                if k in rows:
                    # Pad to the full live length: Adam requires the moment to
                    # match the parameter's shape exactly, and the tail rows are
                    # Gaussians the checkpoint never saw.
                    full = torch.zeros(
                        (live_n, *v.shape[1:]), dtype=v.dtype, device=live_param.device
                    )
                    full[:n] = v[:n].to(live_param.device)
                    new_state[k] = full
                elif isinstance(v, torch.Tensor):
                    # Scalars shaped like the parameter count (none today) or
                    # genuinely scalar (``step``); keep scalars as-is.
                    new_state[k] = v.to(live_param.device).clone()
                else:
                    new_state[k] = v
            opt.state[live_param] = new_state
            migrated = max(migrated, n)
    return migrated


def resize_parameter(param: torch.nn.Parameter, value: torch.Tensor) -> None:
    """Write ``value`` into ``param`` while keeping the *object* alive.

    ``param.data = ...`` replaces the storage but not the ``Parameter``, so
    every holder of a reference -- the renderer's ``params`` dict, the
    densification strategy, and the optimiser's ``param_groups`` -- keeps
    pointing at a live tensor. Replacing ``self.params[k]`` with a new
    ``Parameter`` instead is what froze resumed runs: the optimiser kept
    updating an orphan.
    """
    if tuple(param.data.shape) == tuple(value.shape):
        param.data.copy_(value)
    else:
        # Densification changed the count. A fresh storage of the checkpoint's
        # shape is required; the optimiser state cannot be reused for it, which
        # is why load() rebuilds the optimisers afterwards.
        param.data = value.detach().clone()


def assert_optimizers_track_params(
    params: Dict[str, torch.nn.Parameter],
    optimizers: Dict[str, torch.optim.Optimizer],
) -> None:
    """Fail loudly if an optimiser no longer points at the live parameters.

    This is the gate for the failure mode that made resume silent: an optimiser
    holding an orphaned tensor still runs, still reports a loss, and updates
    nothing that is rendered. Identity is the only thing that distinguishes the
    two cases, so it is compared directly.
    """
    for name, opt in optimizers.items():
        live = params.get(name)
        if live is None:
            continue
        tracked = opt.param_groups[0]["params"]
        if len(tracked) != 1 or tracked[0] is not live:
            raise RuntimeError(
                f"optimizer[{name!r}] does not track the live parameter (it holds "
                f"{len(tracked)} tensor(s), identity match failed). Training would "
                "run and log normally while never updating the model."
            )
        if tuple(opt.param_groups[0]["params"][0].shape) != tuple(live.shape):
            raise RuntimeError(
                f"optimizer[{name!r}] tracks a parameter of shape "
                f"{tuple(opt.param_groups[0]['params'][0].shape)} but the live one "
                f"is {tuple(live.shape)}"
            )


def restore_strategy_state(state: Dict[str, Any], saved: Dict[str, Any], device) -> None:
    """Copy a serialised strategy state back in, adapting to the current size.

    The running statistics are per-Gaussian (``grad2d`` / ``count`` / ``radii``),
    and a checkpoint is normally taken *after* the model has been densified, so
    their saved length rarely matches a freshly initialised model's. Two cases:

    * **same length** -- copy the values; this is the true resume case, and
      keeping the accumulated statistics is the whole point.
    * **different length** -- rebuild a zero-filled tensor of the current size
      rather than skipping. Skipping would leave the key ``None``, and gsplat's
      ``_update_state`` does ``state["grad2d"][gs_ids] = ...`` only after
      initialising from ``len(params["means"])``; an explicit ``None`` here made
      the next ``refine`` step raise ``AttributeError: 'NoneType' has no
      attribute shape``. Rebuilding costs one refine window of statistics, which
      is the honest cost of resuming with a different size.
    """
    for k, v in saved.items():
        if isinstance(v, torch.Tensor):
            cur = state.get(k)
            if isinstance(cur, torch.Tensor) and cur.shape == v.shape:
                cur.copy_(v.to(device))
            else:
                # Rebuild at the current Gaussian count so the key is never None.
                state[k] = torch.zeros_like(cur) if isinstance(cur, torch.Tensor) else v.to(device)
        else:
            state[k] = v


__all__ = [
    "serialise_strategy_state",
    "fast_forward_loader",
    "rebuild_optimizers",
    "restore_optimizer_state",
    "migrate_optimizer_state_prefix",
    "resize_parameter",
    "assert_optimizers_track_params",
    "restore_strategy_state",
]
