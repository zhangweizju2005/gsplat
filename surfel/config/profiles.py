"""Scene profiles: named bundles of settings for a class of capture.

Rationale, from the project's measurements rather than from taste: nearly every
disaster in this project's history was a *default* that quietly assumed an
object-centric scene. A profile is one place to say "this is an aerial block"
and have all the coupled knobs move together.

What actually changes between an object-centric scene and an aerial one:

=====================  =========================  ==========================
knob                   object (garden-like)       aerial block
=====================  =========================  ==========================
world scale            ~1 unit extent            10^2..10^3 m extent
means LR               needs scene scaling        design value once normalised
distortion weight      optional                   0.1, on from step 3000
normal consistency     0.05                       0.05 from step 2000
depth supervision      absent                     present, ramped 0.05 -> 1.0
near/far               fixed 0.2 / 200            derived (up to km)
densify grad threshold 2e-4 (upstream)            6e-4 (verified transferable)
refine_stop            15k of 30k                 7k of 7k
=====================  =========================  ==========================

The last row is the one that is easy to get wrong: the archived MatrixCity runs
use the *entire* run as the densification window, because at 7000 steps a
window closing at 15000 never closes. Carrying the upstream default over would
have meant densification stopping in the last third of the run for no visible
reason.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Literal

from .schema import Config

ProfileName = Literal["aerial", "aerial_long", "object", "smoke"]

#: Profiles are declared as override dicts so they compose with the same
#: validated setter the CLI uses -- no second code path to keep in sync.
_PROFILES: dict[str, dict[str, object]] = {
    # ---------------------------------------------------------------------
    # aerial: the default for a city block / flight strip.
    # ---------------------------------------------------------------------
    "aerial": {
        # 7000 steps matches every archived MatrixCity run, so numbers are
        # directly comparable with outputs/f0_gtpose etc.
        "train.max_steps": 7000,
        "train.eval_steps": "[7000]",
        "train.save_steps": "[7000]",
        "train.lr.decay_means": True,
        # The single most consequential value in this profile, measured on
        # garden 1297x840 over 7000 steps (see SURFEL_2DGS_LARGE_SCENE §14.9):
        #
        #   rel_step   PSNR    SSIM
        #   0.001      24.39   0.749
        #   0.003      24.76   0.770
        #   0.010      24.92   0.783
        #   0.030      25.09   0.783
        #   0.100      23.06   0.617   <- where the absolute 1.6e-4 lands
        #
        # 0.010 is also where GSL's archived MatrixCity f0_gtpose sits (8.0e-3
        # m/step over a 0.772 kNN spacing); two configurations tuned on different
        # scenes and different backends agree once the gauge is factored out.
        #
        # Expressing it per spacing rather than as an absolute means_lr is what
        # makes that transfer possible: means is the only one of the five
        # parameter groups whose LR is dimensionful. Fixing this alone moved
        # garden 1297 from 22.52 to 25.685 dB (+3.16).
        "train.lr.means_per_spacing": 0.01,
        "train.spatial_lr_scale": 1.0,
        # Density window covers the whole run: at 7k steps the upstream 15k
        # stop never triggers anyway, but stating it keeps the semantics equal
        # if someone raises max_steps.
        "density.strategy": "default",
        "density.prune_opa": 0.005,
        # Measured at the corrected LR: 2e-4 / 0.003 scores 0.67 dB HIGHER than
        # 6e-4 / 0.01 (25.685 vs 25.013), and at the WRONG (10x too large) LR the
        # threshold made almost no difference either (22.52 vs 22.744). So these
        # are the values the 25.685 arm used, not the archived GSL ones: with the
        # learning rate right, a lower threshold densifies usefully instead of
        # suppressing the symptom of an oversized LR.
        "density.grow_grad2d": 0.0002,
        # 0.001, not the 0.003 the garden arm used.
        #
        # ``grow_scale3d`` had been filed as "an efficiency parameter, not a
        # quality one" on the strength of a 0.001 vs 0.01 sweep. That sweep
        # skipped the value actually in use, and a 2x2 resolution check found
        # 0.003 costs a consistent 0.43-0.44 dB at both resolutions tested:
        #
        #   resolution    gs=0.003   gs=0.001    delta
        #   518x433        24.622     25.051      +0.43
        #   1036x867       23.556     23.993      +0.44
        #
        # The gain is additive with resolution (no interaction term), so this is
        # a general improvement rather than a high-resolution fix. It also
        # produced FEWER Gaussians (21.3 M vs 26.7 M at 518): the higher
        # threshold was buying duplicate mass rather than detail, visible as a
        # duplicate/split ratio of 1.92 at 0.003 versus 0.009 at 0.001.
        #
        # Measured at 20000 steps on UAVScenes; at 7000 steps the same arm was
        # already +0.54 dB ahead, so the direction does not depend on the budget.
        "density.grow_scale3d": 0.001,
        "density.prune_scale3d": 0.1,
        "density.refine_start_iter": 500,
        "density.refine_stop_iter": 7000,
        "density.refine_every": 100,
        "density.reset_every": 3000,
        # 2DGS geometry regularisers: the values the archived strip/f0 recipes
        # used. dist is what keeps building facades from becoming a stack of
        # parallel sheets.
        "loss.dist_weight": 0.1,
        "loss.dist_start_iter": 3000,
        "loss.normal_weight": 0.05,
        "loss.normal_start_iter": 2000,
        "loss.depth_scale": None,
        "loss.depth_eps": 1e-6,
        # Normalise the world so optimiser step sizes are scale-free.
        "gauge.mode": "normalize",
        "gauge.scale_source": "depth_p99",
        "model.sh_degree": 3,
        "model.near_plane": None,
        "model.far_plane": None,
    },
    # ---------------------------------------------------------------------
    # aerial_long: same physics, 30k-step budget (Mip-NeRF-360-like cadence
    # applied to a city block). Densification window opens wider and SH warms
    # up on the same schedule as the upstream reference.
    # ---------------------------------------------------------------------
    "aerial_long": {
        "train.max_steps": 30000,
        "train.eval_steps": "[7000, 30000]",
        "train.save_steps": "[7000, 30000]",
        "train.lr.decay_means": True,
        # Same gauge-free form as ``aerial``, and for the same reason: the
        # absolute default (1.6e-4) lands at 0.119 kNN spacings/step on garden,
        # which measured 22.52 dB against 24.92 dB at 0.010. Leaving this unset
        # here would mean the only profile sized for a real production run kept
        # the value the sweep showed to be ~3 dB worse.
        #
        # Not retuned for the 30000-step schedule: the sweep covered 7000 steps
        # only. A longer run can afford a marginally larger step, but that is
        # unmeasured -- treat 0.01 as the floor and validate before raising it.
        "train.lr.means_per_spacing": 0.01,
        "train.spatial_lr_scale": 1.0,
        "density.strategy": "default",
        "density.prune_opa": 0.005,
        "density.grow_grad2d": 0.0006,
        "density.refine_start_iter": 500,
        "density.refine_stop_iter": 20000,
        "density.refine_every": 100,
        "density.reset_every": 3000,
        "loss.dist_weight": 0.1,
        "loss.dist_start_iter": 7000,
        "loss.normal_weight": 0.05,
        "loss.normal_start_iter": 5000,
        "gauge.mode": "normalize",
        "gauge.scale_source": "depth_p99",
        "model.sh_degree": 3,
        "model.sh_degree_interval": 1000,
    },
    # ---------------------------------------------------------------------
    # object: matches the upstream gsplat 2DGS reference so results are
    # comparable with published Mip-NeRF 360 numbers.
    # ---------------------------------------------------------------------
    "object": {
        "train.max_steps": 30000,
        "train.eval_steps": "[7000, 30000]",
        "train.save_steps": "[7000, 30000]",
        "train.lr.decay_means": True,
        # Gauge-free means LR, as in ``aerial``. Object-centric scenes have a
        # very different kNN spacing from an aerial block, which is precisely
        # why the absolute form cannot be shared between profiles: the same
        # 1.6e-4 is ~0.12 spacings/step on one and something else entirely on
        # the other. Stating the ratio makes both profiles sit at the same
        # relative rate without hard-coding either scene's units.
        # Unmeasured on an object scene at 30000 steps; 0.01 is the value the
        # garden sweep selected, treated as a starting point, not an optimum.
        "train.lr.means_per_spacing": 0.01,
        "train.spatial_lr_scale": 1.0,
        "density.strategy": "default",
        "density.prune_opa": 0.005,
        "density.grow_grad2d": 0.0002,
        "density.refine_start_iter": 500,
        "density.refine_stop_iter": 15000,
        "density.reset_every": 3000,
        "loss.dist_weight": 0.01,
        "loss.dist_start_iter": 3000,
        "loss.normal_weight": 0.05,
        "loss.normal_start_iter": 7000,
        "gauge.mode": "normalize",
        "gauge.scale_source": "extent",
        "model.sh_degree": 3,
    },
    # ---------------------------------------------------------------------
    # smoke: 200 steps, everything on, for wiring checks only. Numbers from
    # this profile are meaningless by construction.
    # ---------------------------------------------------------------------
    "smoke": {
        "train.max_steps": 200,
        "train.eval_steps": "[200]",
        "train.save_steps": "[200]",
        "density.refine_start_iter": 50,
        "density.refine_stop_iter": 200,
        "density.refine_every": 25,
        "density.reset_every": 100,
        "loss.dist_start_iter": 20,
        "loss.normal_start_iter": 20,
        "data.depth.ramp_steps": 200,
        "model.sh_degree": 0,
    },
}


def profile_names() -> list[str]:
    return sorted(_PROFILES)


def profile_overrides(name: str) -> list[str]:
    """Return ``key=value`` strings for a profile, ready for ``build_config``."""
    if name not in _PROFILES:
        raise KeyError(
            f"unknown profile {name!r}; available: {profile_names()}"
        )
    return [f"{k}={_fmt(v)}" for k, v in _PROFILES[name].items()]


def _fmt(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def apply_profile(cfg: Config, name: str) -> Config:
    """Overlay a profile onto an existing config, in place, and return it."""
    from .loader import _set_dotted

    if name not in _PROFILES:
        raise KeyError(
            f"unknown profile {name!r}; available: {profile_names()}"
        )
    for key, value in _PROFILES[name].items():
        _set_dotted(cfg, key, _fmt(value))
    cfg.profile = name
    return cfg


def make_profile_config(name: str) -> Config:
    """A fresh config with only the profile applied (no file, no overrides)."""
    return apply_profile(Config(), name)


# --------------------------------------------------------------------------
# Recipes: named, versioned YAML configs shipped with the package
# --------------------------------------------------------------------------
# A recipe reproduces one measured arm. Profiles are coarse scene-class presets;
# a recipe pins every value that arm actually used, including the ones no profile
# sets. Reconstructing a measured arm from `--profile` plus a dozen `--set` flags
# is how a run silently stops matching the arm it claims to reproduce: the flags
# end up in a shell history instead of in the repository, and the profile's own
# docstring cannot say which combination was measured.
def recipe_dir() -> Path:
    """Directory holding the shipped recipe YAMLs."""
    return Path(__file__).resolve().parent / "configs"


def recipe_names() -> list[str]:
    """Available recipe stems (file names without the ``.yaml`` suffix)."""
    d = recipe_dir()
    if not d.is_dir():  # pragma: no cover - packaging without data files
        return []
    return sorted(p.stem for p in d.glob("*.yaml"))


def recipe_path(name: str) -> Path:
    """Resolve a recipe name (or an explicit path) to a file, or raise."""
    if not name:
        raise KeyError(f"empty recipe name; available: {recipe_names()}")
    # An explicit path is accepted so a local experiment YAML resolves the same
    # way; a bare name is looked up in the shipped directory.
    given = Path(name).expanduser()
    if given.suffix in (".yaml", ".yml") or given.is_file():
        if given.is_file():
            return given.resolve()
        raise KeyError(f"recipe file not found: {given}")
    p = recipe_dir() / f"{name}.yaml"
    if not p.is_file():
        raise KeyError(
            f"unknown recipe {name!r}; available: {recipe_names()} "
            f"(looked in {recipe_dir()})"
        )
    return p


__all__ = [
    "profile_names",
    "profile_overrides",
    "apply_profile",
    "make_profile_config",
    "recipe_dir",
    "recipe_names",
    "recipe_path",
]


__all__ = [
    "ProfileName",
    "profile_names",
    "profile_overrides",
    "apply_profile",
    "make_profile_config",
]
