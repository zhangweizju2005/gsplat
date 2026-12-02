"""Run a feed-forward reconstruction (Scal3R / VGGT) and export a bundle.

This module is the *outer* wrapper around the upstream predictors. It exists so
that no upstream source file has to be edited:

* The Scal3R entry point is invoked as a subprocess, so its dependency tree and
  its own argument parsing stay untouched.
* Its one environment-sensitive behaviour -- depth is written with
  ``cv2.imwrite(*.exr)``, and OpenCV only exposes the OpenEXR codec when
  ``OPENCV_IO_ENABLE_OPENEXR=1`` was set *before* ``imgcodecs`` initialised --
  is handled by exporting the variable into the child environment. That is the
  documented way to enable the codec; nothing in Scal3R needs patching.
* If the installed OpenCV has no EXR codec at all, the wrapper detects it up
  front (by probing a tiny write) and reports the fix instead of letting the
  child crash after inference has already succeeded and the depths are lost.

Depth container policy
----------------------
``depth_format`` selects what the bundle stores, independent of what the
predictor wrote:

* ``"exr"`` (default) -- keep the predictor's float32 EXR.
* ``"npy"`` -- convert to ``.npy`` at export time.

Both are lossless float32; the choice is about interoperability with other
tools, not accuracy. ``surfel.data.feedforward.read_bundle`` reads either.

Usage
-----
::

    python -m surfel.data.feedforward_run --method scal3r \\
        --images /data/garden/images_4 --out /data/garden/ff \\
        --depth-format exr

    # then train on it
    python -m surfel.train.run --profile aerial --data.path /data/garden/ff \\
        --set data.parser=feedforward --set data.init_points=depth
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

#: Depths written by Scal3R into ``<run>/depths/NNNNNN.<ext>``.
SCAL3R_DEPTH_EXTS = (".exr", ".npy")


# --------------------------------------------------------------------------
# OpenCV codec capability
# --------------------------------------------------------------------------
def exr_codec_available(python_exe: Optional[str] = None) -> bool:
    """Whether the target interpreter's OpenCV can write EXR.

    Probed by actually writing a 4x4 float array, because that is the only
    signal that reflects both "the codec is compiled in" and "the enable flag
    took effect". Build info alone reports what was compiled, not what is
    reachable at runtime.
    """
    exe = python_exe or sys.executable
    code = (
        "import os; os.environ['OPENCV_IO_ENABLE_OPENEXR']='1';"
        "import cv2, numpy as np, tempfile, os;"
        "p=os.path.join(tempfile.gettempdir(),'_ff_exr_probe.exr');"
        "ok=False\n"
        "try:\n"
        "    ok=bool(cv2.imwrite(p, np.zeros((4,4),dtype=np.float32)))\n"
        "except Exception:\n"
        "    ok=False\n"
        "finally:\n"
        "    try: os.remove(p)\n"
        "    except OSError: pass\n"
        "print('OK' if ok else 'NO')\n"
    )
    try:
        out = subprocess.run(
            [exe, "-c", code], capture_output=True, text=True, timeout=180
        )
        return out.stdout.strip().endswith("OK")
    except Exception:
        return False


def opencv_version(python_exe: Optional[str] = None) -> str:
    exe = python_exe or sys.executable
    try:
        out = subprocess.run(
            [exe, "-c", "import cv2;print(cv2.__version__)"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _child_env(enable_exr: bool) -> dict:
    """Environment for the predictor subprocess.

    The OpenEXR flag must be present *before* ``import cv2`` in the child, which
    is precisely why it is set here and not inside any upstream function.
    """
    env = dict(os.environ)
    if enable_exr:
        env["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


# --------------------------------------------------------------------------
# Scal3R
# --------------------------------------------------------------------------
def find_scal3r_repo(explicit: Optional[str] = None) -> Path:
    """Locate the Scal3R checkout that provides ``scal3r.run``."""
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env = os.environ.get("SCAL3R_ROOT")
    if env:
        candidates.append(Path(env).expanduser())
    candidates.append(Path.home() / "Github" / "Scal3R")
    for c in candidates:
        if (c / "scal3r" / "run.py").exists():
            return c
    raise FileNotFoundError(
        "Scal3R checkout not found. Pass --scal3r-root, set SCAL3R_ROOT, or "
        "clone it to ~/Github/Scal3R."
    )


def _scal3r_production_flags(
    block_size: int | None,
    overlap_size: int | None,
    pgo_workers: int | None,
    max_align_points_per_frame: int | None,
    state_device: str | None,
    state_dtype: str | None,
    streaming_state: bool | None,
    use_amp: bool,
    save_depth: bool | None,
    save_xyz: bool | None,
) -> List[str]:
    """Translate this wrapper's options into backend flags.

    Every knob is ``None`` = leave Scal3R's own default alone, so the wrapper
    never silently changes upstream behaviour.

    Why ``state_device``/``state_dtype`` matter
    -------------------------------------------
    Scal3R's aggregator and DPT decoder keep one state per block alive across the
    whole nested ``layer x block`` loop, so all block states are resident at
    once. Upstream stages them on the host, which runs past the RAM limit on a
    long sequence (measured: the kernel OOM-killed the process at ~60 GB RSS on
    1678 frames). ``--state_device cuda --state_dtype bf16`` keeps that state in
    VRAM at half precision: measured 1.68x faster and +0.03pp ATE on 900 frames,
    because it removes the per-layer host round trip that
    ``--streaming_state 1`` instead forces through the disk (which on a large-VRAM
    card was 35% SLOWER with no VRAM saving, and wrote 134 GB of offload state).

    ``--test_use_amp`` is a ``store_true`` upstream, so the bare flag is the
    switch -- never ``--test_use_amp 1``.
    """
    flags: List[str] = []
    if block_size is not None and block_size > 0:
        flags += ["--block_size", str(block_size)]
    if overlap_size is not None and overlap_size > 0:
        flags += ["--overlap_size", str(overlap_size)]
    if pgo_workers is not None and pgo_workers >= 0:
        flags += ["--pgo_workers", str(pgo_workers)]
    if max_align_points_per_frame is not None and max_align_points_per_frame > 0:
        flags += ["--max_align_points_per_frame", str(max_align_points_per_frame)]
    if state_device:
        flags += ["--state_device", state_device]
    if state_dtype:
        flags += ["--state_dtype", state_dtype]
    if streaming_state is not None:
        flags += ["--streaming_state", "1" if streaming_state else "0"]
    if use_amp:
        flags += ["--test_use_amp"]
    if save_depth is not None:
        flags += ["--save_dpt", "1" if save_depth else "0"]
    if save_xyz is not None:
        flags += ["--save_xyz", "1" if save_xyz else "0"]
    return flags


def run_scal3r(
    images_dir: str | Path,
    out_dir: str | Path,
    *,
    scal3r_root: Optional[str] = None,
    python_exe: Optional[str] = None,
    depth_format: str = "exr",
    block_size: Optional[int] = None,
    overlap_size: Optional[int] = None,
    pgo_workers: Optional[int] = None,
    max_align_points_per_frame: Optional[int] = None,
    state_device: Optional[str] = None,
    state_dtype: Optional[str] = None,
    streaming_state: Optional[bool] = None,
    use_amp: bool = False,
    save_depth: Optional[bool] = None,
    save_xyz: Optional[bool] = None,
    extra_args: Sequence[str] = (),
    dry_run: bool = False,
) -> Path:
    """Run Scal3R on a folder of images, returning the run directory.

    Invokes ``scal3r.pipelines.backend`` rather than ``scal3r.run``. The
    ``run`` entry point builds an ``InferenceRequest`` dataclass and forwards
    only the fields declared on it, so a knob that exists in the backend (e.g.
    ``--state_device``, which is what keeps a long sequence out of host RAM)
    cannot be reached through it at all. The backend is also the layer that
    owns the parsers, so ``--image_patterns`` is available directly and the
    generated-config workaround for case-sensitive extensions is unnecessary.

    Scal3R runs as a subprocess so this wrapper never imports it: its package
    expects its own repo root on ``sys.path``, and importing it here would pull
    its dependency pins into the training environment.

    The only environment adjustment is ``OPENCV_IO_ENABLE_OPENEXR``, which must
    be set *before* the child imports ``cv2`` or the EXR codec is unavailable.
    """
    root = find_scal3r_repo(scal3r_root)
    exe = python_exe or sys.executable
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    images = Path(images_dir)
    if not images.is_dir():
        raise FileNotFoundError(f"image directory not found: {images}")

    fmt = str(depth_format).lower().lstrip(".")
    if fmt not in ("exr", "npy"):
        raise ValueError(f"depth_format must be 'exr' or 'npy', got {depth_format!r}")

    enable_exr = fmt == "exr"
    if enable_exr and not exr_codec_available(exe):
        raise RuntimeError(
            "depth_format='exr' but this OpenCV cannot write EXR "
            f"(OpenCV {opencv_version(exe)}). OpenCV's EXR support is compiled "
            "in, so installing the system OpenEXR libraries does not add it: "
            "use an OpenCV build that has it (the 4.x wheels do; 5.1.0 does "
            "not), or re-run with --depth-format npy."
        )

    run_dir = out / "scal3r"
    cmd = [
        exe,
        "-m",
        "scal3r.pipelines.backend",
        "--input_dir", str(images),
        "--result_dir", str(run_dir),
        "--config", str(root / "configs" / "models" / "scal3r.yaml"),
    ]

    # Scal3R's default patterns are case-sensitive, so a folder of ``*.JPG``
    # (what Mip-NeRF 360 ships) fails with "No images found" while every file is
    # present. The backend takes the pattern list on the command line, so widen
    # it to the extensions actually present instead of generating a config.
    patterns = _image_patterns_for(images)
    cmd.extend(["--image_patterns", patterns])

    cmd.extend(_scal3r_production_flags(block_size, overlap_size, pgo_workers,
                                        max_align_points_per_frame,
                                        state_device, state_dtype,
                                        streaming_state, use_amp,
                                        save_depth, save_xyz))

    cmd.extend(extra_args)

    if dry_run:
        print("would run:", " ".join(cmd))
        print("env: OPENCV_IO_ENABLE_OPENEXR=1" if enable_exr else "env: (exr disabled)")
        return run_dir

    proc = subprocess.run(cmd, cwd=str(root), env=_child_env(enable_exr))
    if proc.returncode != 0:
        raise RuntimeError(
            f"Scal3R exited with {proc.returncode}. Its own diagnostics are "
            "above; this wrapper adds no flags of its own beyond the result "
            "directory and the image patterns."
        )
    return run_dir


#: Extensions the image scanner will look for. Scal3R's own default list is
#: case-sensitive, which is why a folder of ``*.JPG`` needs an explicit pattern.
_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def _image_patterns_for(images: Path) -> str:
    """Comma-separated glob patterns covering the extensions actually present.

    Scal3R matches case-sensitively, so the default ``*.png,*.jpg,...`` misses a
    Mip-NeRF 360 folder of ``*.JPG`` and the run fails with "No images found"
    while every file is there. Deriving the list from the directory keeps the
    defaults and adds only what is needed -- narrower than a blanket ``*.*``,
    which would pull in sidecar files.

    Both the lowercase default and the exact-cased form are emitted, so a mixed
    folder works whichever convention the predictor's glob honours. A purely
    lowercase folder gets just its own pattern -- no redundant entry.
    """
    found = [p.suffix for p in images.iterdir()
             if p.is_file() and p.suffix.lower() in _IMAGE_EXTS]
    if not found:
        raise FileNotFoundError(f"no images found in {images}")
    patterns: set[str] = set()
    for ext in found:
        patterns.add(f"*{ext.lower()}")
        if ext != ext.lower():
            patterns.add(f"*{ext}")
    return ",".join(sorted(patterns))


# --------------------------------------------------------------------------
# VGGT
# --------------------------------------------------------------------------
def run_vggt(
    images_dir: str | Path,
    npz_out: str | Path,
    *,
    vggt_root: Optional[str] = None,
    python_exe: Optional[str] = None,
    extra_args: Sequence[str] = (),
    dry_run: bool = False,
) -> Path:
    """Refuse, with the reason and the fix.

    There is no VGGT adapter, so there is no point dumping anything for one.
    VGGT-X's ``demo_colmap.py`` keeps ``predictions['depth']`` in memory and
    writes ``1/(depth+eps)`` rescaled to ``[0, 1]`` per frame, discarding the
    normalisation bounds. The absolute depth is therefore unrecoverable from what
    it leaves on disk, and any bundle built from those files would supervise an
    arbitrarily-scaled quantity while looking perfectly healthy.

    To enable this path, dump ``predictions['depth']`` and ``pose_enc`` from
    ``run_VGGT`` in the fork (a few lines there), then write an adapter against
    that dump. The bundle format itself already supports it -- it is the
    front end's output that is insufficient.
    """
    raise NotImplementedError(
        "the VGGT path is not supported: VGGT-X writes depth as per-frame "
        "min-max normalised INVERSE depth and discards the bounds, so absolute "
        "depth cannot be recovered from its output. Use --method scal3r, or dump "
        "predictions['depth'] / pose_enc from run_VGGT first (see "
        "surfel/data/feedforward.py's module docstring)."
    )



# --------------------------------------------------------------------------
# Depth re-containerisation (post-run, no upstream involvement)
# --------------------------------------------------------------------------
def convert_depths(
    depth_dir: str | Path,
    target: str,
    *,
    keep_source: bool = False,
) -> int:
    """Convert every depth map in ``depth_dir`` to ``target`` (``exr``/``npy``).

    This is the escape hatch when a predictor wrote one container and the bundle
    should hold another. Both directions are exact float32.
    """
    from .feedforward import load_depth_any, save_depth_npy

    tgt = str(target).lower().lstrip(".")
    if tgt not in ("exr", "npy"):
        raise ValueError(f"target must be 'exr' or 'npy', got {target!r}")
    d = Path(depth_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"no depth directory: {d}")

    sources = sorted(
        p for p in d.iterdir() if p.suffix.lower() in SCAL3R_DEPTH_EXTS
        and p.suffix.lower() != f".{tgt}"
    )
    if tgt == "exr":
        # Enabling the codec has to happen before imgcodecs initialises, so the
        # conversion refuses rather than producing a half-written set.
        if not exr_codec_available():
            raise RuntimeError(
                "converting to EXR needs an OpenCV with the OpenEXR codec; this "
                f"one (OpenCV {opencv_version()}) does not have it"
            )
        os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

    import cv2

    n = 0
    for src in sources:
        arr = load_depth_any(src)
        dst = d / f"{src.stem}.{tgt}"
        if tgt == "npy":
            save_depth_npy(arr, dst)
        else:
            if not cv2.imwrite(str(dst), arr.astype("float32")):
                raise RuntimeError(f"cv2 could not write {dst}")
        if not keep_source and src != dst:
            src.unlink()
        n += 1
    return n


def pick_depth_suffix(depth_dir: str | Path) -> str:
    """Detect which depth container a run directory actually contains."""
    d = Path(depth_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"no depth directory: {d}")
    counts = {ext: 0 for ext in SCAL3R_DEPTH_EXTS}
    for p in d.iterdir():
        s = p.suffix.lower()
        if s in counts:
            counts[s] += 1
    best = max(counts, key=lambda k: counts[k])
    if counts[best] == 0:
        raise FileNotFoundError(f"no depth maps in {d}")
    return best


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m surfel.data.feedforward_run",
        description=(
            "Run Scal3R or VGGT on a folder of images and export a "
            "surfel-feedforward/1 bundle. Upstream sources are never modified."
        ),
    )
    p.add_argument("--method", choices=["scal3r", "vggt", "export-only"], required=True)
    p.add_argument("--images", required=True, help="Folder of input images.")
    p.add_argument("--out", required=True, help="Output directory for the run + bundle.")
    p.add_argument(
        "--depth-format",
        choices=["exr", "npy"],
        default="exr",
        help=(
            "Container for depths in the bundle. 'exr' (default) keeps the "
            "predictor's float32 EXR; 'npy' converts at export time. Both are "
            "lossless. Requires an OpenCV with the OpenEXR codec for 'exr'."
        ),
    )
    p.add_argument("--scal3r-root", default=None, help="Scal3R checkout (else $SCAL3R_ROOT).")
    p.add_argument("--vggt-root", default=None, help="VGGT checkout (else $VGGT_ROOT).")
    p.add_argument("--python", default=None, help="Interpreter used for the subprocess.")
    p.add_argument(
        "--run-dir",
        default=None,
        help="For --method export-only: existing predictor run to convert.",
    )
    p.add_argument(
        "--convert-depths",
        choices=["exr", "npy"],
        default=None,
        help="Convert an existing run's depths before exporting.",
    )
    p.add_argument("--dry-run", action="store_true")
    # ---- Scal3R runtime knobs (None = upstream default; see _scal3r_production_flags)
    g = p.add_argument_group(
        "scal3r runtime",
        "Forwarded to scal3r.run. Defaults are upstream's: nothing here is "
        "changed unless you set it.",
    )
    g.add_argument("--block-size", type=int, default=None,
                   help="Frames per block. Must match the scene's row length; "
                        "60 suits a ~56-58-frame scan row.")
    g.add_argument("--overlap-size", type=int, default=None,
                   help="Frames shared by adjacent blocks. Keep it >=30%% of "
                        "block_size: chained PGO alignment fails below that.")
    g.add_argument("--pgo-workers", type=int, default=None,
                   help="Workers for adjacent-block alignment.")
    g.add_argument("--max-align-points-per-frame", type=int, default=None,
                   help="Cap on per-overlap-frame points used for PGO.")
    g.add_argument("--state-device", default=None,
                   help="Where aggregator/DPT state lives between layers "
                        "(e.g. 'cuda'). Upstream stages it on the CPU, which "
                        "OOMs the host on long sequences.")
    g.add_argument("--state-dtype", default=None,
                   help="Narrow the staged state (e.g. 'bf16') to fit VRAM.")
    g.add_argument("--streaming-state", dest="streaming_state",
                   action="store_true", default=None,
                   help="Stream state through disk instead of RAM/VRAM. Fallback "
                        "only: measured 35%% slower with no VRAM saving.")
    g.add_argument("--no-streaming-state", dest="streaming_state",
                   action="store_false", help="Force streaming off.")
    g.add_argument("--amp", dest="use_amp", action="store_true",
                   help="bf16 autocast during inference.")
    g.add_argument("--save-depth", dest="save_depth", action="store_true",
                   default=None, help="Write per-frame depth maps.")
    g.add_argument("--no-save-depth", dest="save_depth", action="store_false",
                   help="Skip depth writing (saves disk; DGI needs them).")
    g.add_argument("--save-xyz", dest="save_xyz", action="store_true",
                   default=None, help="Write per-block point clouds.")
    g.add_argument("--no-save-xyz", dest="save_xyz", action="store_false",
                   help="Skip point-cloud writing.")
    p.add_argument(
        "--extra",
        nargs=argparse.REMAINDER,
        default=[],
        help="Everything after this is forwarded to the predictor.",
    )
    return p


def _scal3r_kwargs(args) -> dict:
    """The Scal3R knobs shared by the dry-run and the real invocation."""
    return dict(
        scal3r_root=args.scal3r_root, python_exe=args.python,
        depth_format=args.depth_format,
        block_size=args.block_size, overlap_size=args.overlap_size,
        pgo_workers=args.pgo_workers,
        max_align_points_per_frame=args.max_align_points_per_frame,
        state_device=args.state_device, state_dtype=args.state_dtype,
        streaming_state=args.streaming_state, use_amp=args.use_amp,
        save_depth=args.save_depth, save_xyz=args.save_xyz,
        extra_args=args.extra,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.dry_run and args.method != "export-only":
        run_scal3r(args.images, out, dry_run=True, **_scal3r_kwargs(args))
        return 0

    if args.method == "scal3r":
        run_dir = run_scal3r(args.images, out, **_scal3r_kwargs(args))
        if args.convert_depths:
            n = convert_depths(run_dir / "depths", args.convert_depths)
            print(f"converted {n} depth map(s) to .{args.convert_depths}")
        from .feedforward import export_scal3r

        suffix = pick_depth_suffix(run_dir / "depths")
        bundle = export_scal3r(
            run_dir, out / "bundle", image_dir=args.images,
            depth_suffix=suffix, depth_format=args.depth_format,
        )
        print(f"bundle: {bundle}")
        return 0

    if args.method == "vggt":
        # Kept as an explicit branch so the error is the refusal above rather
        # than "unknown method" -- the reason is worth more than the typo check.
        run_vggt(
            args.images, out / "pred.npz", vggt_root=args.vggt_root,
            python_exe=args.python, extra_args=args.extra,
        )
        return 0

    # export-only
    if not args.run_dir:
        raise SystemExit("--method export-only requires --run-dir")
    if args.convert_depths:
        n = convert_depths(Path(args.run_dir) / "depths", args.convert_depths)
        print(f"converted {n} depth map(s)")
    from .feedforward import export_scal3r

    suffix = pick_depth_suffix(Path(args.run_dir) / "depths")
    bundle = export_scal3r(
        args.run_dir, out / "bundle", image_dir=args.images,
        depth_suffix=suffix, depth_format=args.depth_format,
    )
    print(f"bundle: {bundle}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "exr_codec_available",
    "opencv_version",
    "find_scal3r_repo",
    "run_scal3r",
    "run_vggt",
    "convert_depths",
    "pick_depth_suffix",
    "main",
]
