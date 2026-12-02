"""Tests for the recipe layer and the pose-optimiser schedule knobs.

Both exist to stop a measured configuration from silently degrading:

* the cameraopt recipe is a *shape* (an absolute decay horizon plus gradient
  accumulation), and a shape re-derived inline drifts without anyone noticing;
* a recipe is a complete document, so a ``profile:`` inside it must actually be
  applied -- before that fix it was recorded in the manifest while every value
  came from the dataclass defaults.

Everything here is CPU-only; no rasteriser is involved.
"""

from __future__ import annotations

import textwrap

import pytest

from surfel.config import build_config
from surfel.config.profiles import (
    profile_names,
    recipe_names,
    recipe_path,
)
from surfel.train.pose import pose_lr_at, pose_step_due


# --------------------------------------------------------------------------
# Pose LR schedule
# --------------------------------------------------------------------------
def test_pose_lr_decays_to_the_endpoint_at_the_horizon():
    """Geometric decay from lr_init to lr_final, reached exactly at ``horizon``."""
    lr0, lr1, h = 1e-3, 1e-5, 7000
    assert pose_lr_at(0, lr_init=lr0, lr_final=lr1, horizon=h) == pytest.approx(lr0)
    assert pose_lr_at(h, lr_init=lr0, lr_final=lr1, horizon=h) == pytest.approx(lr1)
    # Geometric, not linear: the midpoint is the geometric mean, i.e. 1e-4.
    assert pose_lr_at(h // 2, lr_init=lr0, lr_final=lr1, horizon=h) == pytest.approx(
        1e-4, rel=1e-9
    )


def test_pose_lr_holds_after_the_horizon_instead_of_stretching():
    """The measured failure: a horizon that tracks max_steps parks lr in the churn band.

    Stretching 1e-3 -> 1e-5 over a 30k budget leaves lr around 2e-5..5e-5 for
    tens of thousands of steps, which reproduced the constant-lr dynamics
    (net/path 0.059) and worsened the GT residual. The horizon must be absolute,
    so at 30k the value is simply the endpoint.
    """
    lr0, lr1, h = 1e-3, 1e-5, 7000
    for step in (h, h * 2, 30_000):
        assert pose_lr_at(step, lr_init=lr0, lr_final=lr1, horizon=h) == pytest.approx(
            lr1
        )


def test_pose_lr_constant_when_no_endpoint_is_configured():
    """``lr_final=None`` is the archived arms' behaviour: no schedule at all."""
    for step in (0, 1, 7000, 30_000):
        assert pose_lr_at(step, lr_init=5e-5, lr_final=None, horizon=7000) == 5e-5


def test_pose_step_due_steps_once_per_accum_window():
    """``accum=25`` steps on the last iteration of each window, never before."""
    fired = [s for s in range(50) if pose_step_due(s, 25)]
    assert fired == [24, 49]
    # accum=1 fires every step; a partial final window still fires.
    assert all(pose_step_due(s, 1) for s in range(5))
    assert pose_step_due(0, 7) is False
    assert pose_step_due(6, 7) is True


# --------------------------------------------------------------------------
# Schema validation for the knobs
# --------------------------------------------------------------------------
def _train(**kw):
    from surfel.config.schema import TrainConfig

    return TrainConfig(**kw)


def test_pose_knobs_validate_the_measured_recipe():
    cfg = _train(
        pose_opt=True,
        pose_opt_lr=1e-3,
        pose_opt_lr_final=1e-5,
        pose_opt_horizon=7000,
        pose_opt_accum=25,
    )
    cfg.validate()  # must not raise


def test_rising_pose_lr_is_refused():
    """A schedule that increases the pose lr overshoot: the 2e-4 arm ended worse."""
    with pytest.raises(ValueError, match="must not exceed"):
        _train(pose_opt=True, pose_opt_lr=1e-5, pose_opt_lr_final=1e-3).validate()


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"pose_opt_accum": 0}, "pose_opt_accum"),
        ({"pose_opt_horizon": 0}, "pose_opt_horizon"),
        ({"pose_opt_lr": 0.0}, "pose_opt_lr"),
        ({"pose_opt_lr_final": 0.0}, "pose_opt_lr_final"),
    ],
)
def test_pose_knobs_reject_degenerate_values(kw, match):
    with pytest.raises(ValueError, match=match):
        _train(pose_opt=True, **kw).validate()


def test_pose_knobs_are_ignored_when_pose_opt_is_off():
    """Defaults must not make an unrelated config fail to validate."""
    _train(pose_opt=False, pose_opt_accum=0).validate()


# --------------------------------------------------------------------------
# Recipes
# --------------------------------------------------------------------------
def test_shipped_recipes_are_discoverable_and_build():
    names = recipe_names()
    assert names, f"no recipes found in {recipe_path('unused').parent}"
    for name in names:
        cfg = build_config(yaml_path=recipe_path(name))
        assert cfg.profile in profile_names()


def test_unknown_recipe_lists_what_exists():
    with pytest.raises(KeyError, match="available"):
        recipe_path("no_such_recipe")


def test_recipe_profile_is_applied_not_merely_recorded(tmp_path):
    """A ``profile:`` key inside a YAML must change values, not just the label.

    Regression: the loader used to merge the key as a plain field, so a recipe
    saying ``profile: aerial`` had every actual value come from dataclass
    defaults -- ``loss.dist_weight`` stayed 0.0 instead of aerial's 0.1.
    """
    p = tmp_path / "r.yaml"
    p.write_text(
        textwrap.dedent(
            """\
            profile: aerial
            data:
              path: /tmp/does-not-need-to-exist
            """
        )
    )
    cfg = build_config(yaml_path=p)
    assert cfg.profile == "aerial"
    bare = build_config(overrides=["data.path=/tmp/does-not-need-to-exist"])
    assert cfg.loss.dist_weight != bare.loss.dist_weight
    assert cfg.density.grow_scale3d != bare.density.grow_scale3d


def test_yaml_keys_win_over_the_profile_they_name(tmp_path):
    """The profile is a base layer: the recipe's own keys must override it."""
    p = tmp_path / "r.yaml"
    p.write_text(
        textwrap.dedent(
            """\
            profile: aerial
            data:
              path: /tmp/x
            train:
              max_steps: 1234
            """
        )
    )
    cfg = build_config(yaml_path=p)
    assert cfg.train.max_steps == 1234
    # ... while the profile's other values survive.
    assert cfg.loss.dist_weight == 0.1


def test_cameraopt_recipe_carries_the_full_recipe():
    """The garden cameraopt recipe must express all four measured knobs."""
    # Exact name, not a substring: "nocamopt" also contains "camopt".
    name = "garden_3_scal3r_dgi_camopt"
    assert name in recipe_names(), f"{name} is missing"
    cfg = build_config(yaml_path=recipe_path(name))
    t = cfg.train
    assert t.pose_opt is True
    assert t.pose_opt_lr == pytest.approx(1e-3)
    assert t.pose_opt_lr_final == pytest.approx(1e-5)
    assert t.pose_opt_horizon == 7000
    assert t.pose_opt_accum == 25


def test_non_cameraopt_recipe_leaves_pose_opt_off():
    """The frozen-pose arm must not inherit the cameraopt knobs."""
    name = "garden_2_sfm_dgi_nocamopt"
    cfg = build_config(yaml_path=recipe_path(name))
    assert cfg.train.pose_opt is False
