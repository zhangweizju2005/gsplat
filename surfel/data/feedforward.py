"""Standardised feed-forward bundle: write depth + poses in one portable layout.

Why this module exists
----------------------
Scal3R and VGGT both predict poses and depth, but neither writes them in a form
this project can consume on every machine:

* Scal3R's exporter hard-codes ``cv2.imwrite('depths/NNNNNN.exr')``. The OpenCV
  wheel in this environment is built without the OpenEXR codec, so depth export
  aborts *after* inference has already succeeded -- the poses are fine, the
  depths are lost. It also gates ``OPENCV_IO_ENABLE_OPENEXR`` inside
  ``save_image``, i.e. after ``imgcodecs`` has initialised, so the variable
  cannot take effect even where the codec exists.
* VGGT-X (the installed fork) writes no reusable prediction dump at all: poses
  go straight to COLMAP-format files and depth goes to
  ``estimated_depths/*.npy`` as **min-max normalised inverse depth**, with the
  normalisation bounds discarded. Absolute depth therefore cannot be recovered
  from what it leaves on disk, so there is deliberately no VGGT adapter here --
  see the note at the end of this docstring.

Rather than patch either upstream, this module defines **one bundle format** and
an adapter that produces it. Everything downstream (DGI, the COLMAP-free dataset
path) reads the bundle, so a swap of front end changes nothing else.

Why there is no ``export_vggt``
-------------------------------
An adapter existed and was removed because it could not be correct. It expected
an ``.npz`` holding ``extrinsic`` / ``intrinsic`` / ``depth`` / ``depth_conf``,
i.e. raw depth. ``demo_colmap.py`` keeps those arrays in memory and never writes
them; what it does write is ``1/(depth+eps)`` rescaled to ``[0, 1]`` per frame,
after which neither the offset nor the scale is stored anywhere. Any adapter
built on those files would have to invent the mapping, so a run using it would
look healthy while supervising an arbitrarily-scaled quantity -- worse than an
obvious failure. Its unit test only ever exercised a hand-built npz, so it could
not notice.

To support VGGT properly, dump ``predictions['depth']`` and ``pose_enc`` from
``run_VGGT`` (a few lines, in the fork) and then write an adapter against that.
Until then ``data.parser=feedforward`` accepts bundles only from Scal3R.

Bundle layout
-------------
::

    <bundle>/
      frames.json            # manifest: frames, K, c2w, depth paths, gauge
      images/000000.jpg ...  # one file per frame, original bytes
      depths/000000.npy ...  # float32 [H,W] z-depth, compressed .npy

``frames.json``::

    {
      "format": "surfel-feedforward/1",
      "source": "scal3r",
      "image_grid": [W, H],          # resolution of `images/`
      "depth_grid": [W, H],          # resolution of `depths/` (K describes this)
      "camera_convention": "opencv",  # +z forward, x right, y down
      "pose_convention": "c2w",       # camera-to-world, 4x4 row-major
      "depth_kind": "z",              # z-depth along the optical axis
      "gauge": {"kind": "similarity", "scale": 1.234, "note": "..."},
      "frames": [
        {"index": 0, "name": "DSC07956.JPG",
         "image": "images/000000.jpg", "depth": "depths/000000.npy",
         "K": [[fx,0,cx],[0,fy,cy],[0,0,1]],       # for the DEPTH grid
         "c2w": [[...],[...],[...],[...]]}
      ]
    }

The three facts that make a bundle self-checking, and that were each a
documented failure in this project:

1. ``depth_grid`` is stated explicitly and ``K`` is *defined* to describe it.
   Pairing a depth grid with intrinsics from another resolution is silent and
   costs 8-12 dB.
2. ``image_grid`` is separate. Depth may be lower resolution than the images
   (Scal3R: 518x322 depth against 1297x840 images). Consumers resample colour by
   *normalised* position, never by assuming the grids match.
3. ``gauge`` records where the scale came from. Feed-forward output is defined
   only up to a similarity; training tolerates that, but mixing with a metric
   source does not, and the manifest is where that has to be visible.

Dependencies: ``numpy`` and (optionally) ``cv2`` for image copying. No EXR, no
Open3D, no upstream package.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .depth import read_depth

FORMAT_ID = "surfel-feedforward/1"

#: Manifest key order is fixed so a diff between two bundles is readable.
_FRAME_KEYS = ("index", "name", "image", "depth", "K", "c2w")


# --------------------------------------------------------------------------
# YAML subset reader (OpenCV FileStorage output)
# --------------------------------------------------------------------------
def read_opencv_yaml(path: str | Path) -> Dict[str, Any]:
    """Read the subset of OpenCV ``FileStorage`` YAML that Scal3R/VGGT write.

    Deliberately not PyYAML: OpenCV emits custom tags (``!!opencv-matrix``) that
    plain ``yaml.safe_load`` rejects, and pulling in a loader just for these two
    files would add a dependency for no gain. The grammar used here is the one
    OpenCV actually produces: flat ``key: value`` pairs plus ``!!opencv-matrix``
    blocks with ``rows`` / ``cols`` / ``dt`` / ``data``.
    """
    import re

    p = Path(path)
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    out: Dict[str, Any] = {}
    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        line = raw.strip()
        i += 1
        if not line or line.startswith("%") or line in ("---", "..."):
            continue
        # list entry:  - "name"
        if line.startswith("- "):
            out.setdefault("__list__", []).append(line[2:].strip().strip('"'))
            continue
        if ":" not in line:
            continue
        key, _, rest = line.partition(":")
        key = key.strip()
        rest = rest.strip()
        if rest.startswith("!!opencv-matrix"):
            rows = cols = None
            data: List[float] = []
            while i < n:
                sub = lines[i].strip()
                i += 1
                if not sub or sub in ("---", "..."):
                    break
                if sub.startswith("rows:"):
                    rows = int(sub.split(":", 1)[1])
                elif sub.startswith("cols:"):
                    cols = int(sub.split(":", 1)[1])
                elif sub.startswith("data:"):
                    body = sub.split(":", 1)[1].strip()
                    if i < n and body.startswith("["):
                        while "]" not in body and i < n:
                            body += " " + lines[i].strip()
                            i += 1
                    data = [float(x) for x in re.findall(r"[-+0-9.eE]+", body)]
                elif re.match(r"^[A-Za-z_]", sub) and not sub.startswith(
                    ("rows", "cols", "dt", "data")
                ):
                    # a new top-level key: step back and let the outer loop see it
                    i -= 1
                    break
            if rows and cols:
                out[key] = np.asarray(data, dtype=np.float64).reshape(rows, cols)
            else:
                out[key] = np.asarray(data, dtype=np.float64)
            continue
        if rest.startswith("[") and rest.endswith("]"):
            out[key] = [float(x) for x in re.findall(r"[-+0-9.eE]+", rest)]
        else:
            out[key] = rest.strip('"')
    return out


def _yaml_names(parsed: Dict[str, Any]) -> List[str]:
    names = parsed.get("__list__")
    if not names:
        raise ValueError("camera YAML has no names[] list")
    return list(names)


# --------------------------------------------------------------------------
# Depth I/O (never EXR)
# --------------------------------------------------------------------------
def save_depth_npy(depth: np.ndarray, path: str | Path) -> Path:
    """Write float32 depth as a compressed ``.npy``.

    ``.npy`` rather than ``.exr`` on purpose: OpenCV's EXR codec is absent from
    the wheel used here, and PNG would quantise float depth. ``.npy`` is exact,
    needs no codec, and is what ``surfel.data.depth.read_depth`` already prefers.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(depth)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"depth must be 2-D, got {arr.shape}")
    np.save(p, arr.astype(np.float32), allow_pickle=False)
    return p


def load_depth_any(path: str | Path) -> np.ndarray:
    """Read a depth map, raising instead of returning ``None``.

    Wraps :func:`surfel.data.depth.read_depth` -- the one reader the project
    keeps for the depth containers (.npy, .exr, 16-bit PNG) -- and translates
    its "absent or unreadable -> ``None``" contract into the exporter's error
    contract, where an unreadable depth is an error, not a signal. Container
    semantics (EXR env gating, uint16 scaling, single-channel squeeze) live in
    that one function.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"no depth map: {p}")
    arr = read_depth(p)
    if arr is None:
        hint = ""
        if p.suffix.lower() == ".exr":
            hint = (
                " (this OpenCV build may lack the OpenEXR codec; the 4.x "
                "wheels have it, 5.1.0 does not)"
            )
        raise ValueError(f"cannot read depth {p}{hint}")
    return arr


# --------------------------------------------------------------------------
# Bundle writer
# --------------------------------------------------------------------------
@dataclass
class BundleFrame:
    """One frame of a feed-forward bundle."""

    name: str
    image_src: Path
    depth: Optional[np.ndarray]
    K: np.ndarray
    c2w: np.ndarray
    #: Optional per-frame light field: confidence / mask used by DGI filtering.
    confidence: Optional[np.ndarray] = None
    depth_scale: float = 1.0


@dataclass
class BundleWriter:
    """Accumulate frames and write a ``surfel-feedforward/1`` bundle."""

    root: Path
    source: str
    image_grid: Tuple[int, int]
    depth_grid: Optional[Tuple[int, int]] = None
    #: How ``depths/`` was derived from ``images/``. Two numbers cannot express
    #: this: Scal3R resizes the image *uniformly* until it covers the target and
    #: then centre-crops, so ``depth_grid`` is a crop of a uniform resize, not a
    #: per-axis scale of the image. Without this field the two are
    #: indistinguishable from the grids alone, and a reader that assumes per-axis
    #: scaling produces an anisotropic K -- measured -3.6% on fy for the
    #: 1297x840 -> 518x322 garden case.
    #:
    #: ``None`` means "unknown; assume per-axis resize" (the historical
    #: behaviour). ``"resize"`` means the depth grid is the image grid resized,
    #: possibly non-uniformly, with no crop. ``"cover"`` means uniform
    #: resize-to-cover followed by a centre crop, and ``crop_offset`` records the
    #: crop's top-left corner in the resized frame (defaults to centred).
    depth_resample: Optional[str] = None
    #: ``(left, top, resized_w, resized_h)`` for ``depth_resample="cover"``:
    #: the crop's top-left corner plus the *pre-crop* grid it was taken from.
    #: The pre-crop size is needed because ``(fw, fh)`` alone cannot fix the
    #: scale -- Scal3R aligns its resized size to 14 px, so sx and sy differ in
    #: the fourth decimal and using the horizontal one for both axes shifts the
    #: principal point by the wrong amount.
    depth_crop_offset: Optional[Tuple[int, int, int, int]] = None
    camera_convention: str = "opencv"
    pose_convention: str = "c2w"
    depth_kind: str = "z"
    #: Depth container written into ``depths/``: ``"exr"`` (default, float32,
    #: interoperable) or ``"npy"`` (float32, needs no codec). Both are lossless;
    #: EXR falls back to npy if this OpenCV lacks the codec, with a note.
    depth_format: str = "exr"
    gauge: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    frames: List[BundleFrame] = field(default_factory=list)

    # -- construction ---------------------------------------------------
    def add(
        self,
        *,
        name: str,
        image_src: str | Path,
        K: np.ndarray,
        c2w: np.ndarray,
        depth: Optional[np.ndarray] = None,
        confidence: Optional[np.ndarray] = None,
        depth_scale: float = 1.0,
    ) -> None:
        """Record one frame. Depth may be ``None`` (poses-only bundle)."""
        K = np.asarray(K, dtype=np.float64)
        c2w = np.asarray(c2w, dtype=np.float64)
        if K.shape != (3, 3):
            raise ValueError(f"{name}: K must be 3x3, got {K.shape}")
        if c2w.shape != (4, 4):
            raise ValueError(f"{name}: c2w must be 4x4, got {c2w.shape}")
        # A pose is only usable if its rotation block is rigid; Scal3R's
        # mat.txt carries a cbrt(det) factor and fails this, extri.yml passes.
        R = c2w[:3, :3]
        if abs(np.linalg.det(R) - 1.0) > 1e-3 or np.abs(R @ R.T - np.eye(3)).max() > 1e-3:
            raise ValueError(
                f"{name}: c2w rotation block is not orthonormal "
                f"(det={np.linalg.det(R):.5f}); this is the mat.txt signature, "
                "use extri.yml instead"
            )
        if depth is not None:
            d = np.asarray(depth)
            if d.ndim == 3 and d.shape[-1] == 1:
                d = d[..., 0]
            if d.ndim != 2:
                raise ValueError(f"{name}: depth must be 2-D, got {d.shape}")
            grid = (int(d.shape[1]), int(d.shape[0]))  # (W, H)
            if self.depth_grid is None:
                self.depth_grid = grid
            elif self.depth_grid != grid:
                raise ValueError(
                    f"{name}: depth grid {grid} differs from {self.depth_grid}; "
                    "a bundle must have one depth resolution because K is shared"
                )
        self.frames.append(
            BundleFrame(
                name=name,
                image_src=Path(image_src),
                depth=None if depth is None else np.asarray(depth, dtype=np.float32),
                K=K,
                c2w=c2w,
                confidence=confidence,
                depth_scale=float(depth_scale),
            )
        )

    # -- writing --------------------------------------------------------
    def _write_depth(self, depth: np.ndarray, stem_without_suffix: Path) -> Path:
        """Write one depth map in ``self.depth_format``, with a safe fallback.

        EXR is the default because it is the interoperable float container. If
        this OpenCV has no OpenEXR codec, writing it would raise *after* the
        predictor had already spent its time, so the writer degrades to ``.npy``
        and records why in the manifest notes instead of failing.
        """
        fmt = str(self.depth_format).lower().lstrip(".")
        arr = np.asarray(depth, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]

        if fmt == "exr":
            import os

            import cv2

            os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
            out = stem_without_suffix.with_suffix(".exr")
            out.parent.mkdir(parents=True, exist_ok=True)
            try:
                ok = bool(cv2.imwrite(str(out), arr))
            except Exception:
                ok = False
            if ok:
                return out
            note = (
                "depth_format='exr' unsupported by this OpenCV build; wrote .npy"
            )
            if note not in self.notes:
                self.notes.append(note)
        return save_depth_npy(arr, stem_without_suffix.with_suffix(".npy"))

    def write(self) -> Path:
        """Materialise ``images/``, ``depths/`` and ``frames.json``."""
        root = Path(self.root)
        (root / "images").mkdir(parents=True, exist_ok=True)
        if self.depth_grid is not None:
            (root / "depths").mkdir(parents=True, exist_ok=True)

        entries = []
        for idx, fr in enumerate(self.frames):
            stem = f"{idx:06d}"
            dst_img = root / "images" / f"{stem}{fr.image_src.suffix.lower()}"
            if fr.image_src.resolve() != dst_img.resolve():
                if dst_img.exists() or dst_img.is_symlink():
                    dst_img.unlink()
                try:
                    # Hardlink first: bundles are often built next to their
                    # source and copying gigabytes to duplicate bytes is waste.
                    dst_img.hardlink_to(fr.image_src)
                except OSError:
                    shutil.copy2(fr.image_src, dst_img)

            entry: Dict[str, Any] = {
                "index": idx,
                "name": fr.name,
                "image": str(dst_img.relative_to(root)),
                "depth": None,
                "K": fr.K.tolist(),
                "c2w": fr.c2w.tolist(),
            }
            if fr.depth is not None:
                dep = self._write_depth(fr.depth, root / "depths" / stem)
                entry["depth"] = str(dep.relative_to(root))
                if fr.depth_scale != 1.0:
                    entry["depth_scale"] = fr.depth_scale
            if fr.confidence is not None:
                conf = root / "depths" / f"{stem}.conf.npy"
                np.save(conf, np.asarray(fr.confidence, dtype=np.float32))
                entry["confidence"] = str(conf.relative_to(root))
            entries.append({k: entry[k] for k in _FRAME_KEYS if k in entry} | {
                k: v for k, v in entry.items() if k not in _FRAME_KEYS
            })

        manifest = {
            "format": FORMAT_ID,
            "source": self.source,
            "image_grid": list(self.image_grid),
            "depth_grid": list(self.depth_grid) if self.depth_grid else None,
            "depth_resample": self.depth_resample,
            "depth_crop_offset": (
                list(self.depth_crop_offset) if self.depth_crop_offset else None
            ),
            "camera_convention": self.camera_convention,
            "pose_convention": self.pose_convention,
            "depth_kind": self.depth_kind,
            "gauge": self.gauge,
            "n_frames": len(entries),
            "frames": entries,
        }
        if self.notes:
            manifest["notes"] = list(self.notes)
        out = root / "frames.json"
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        return out


# --------------------------------------------------------------------------
# Bundle reader
# --------------------------------------------------------------------------
@dataclass
class LoadedBundle:
    root: Path
    manifest: Dict[str, Any]

    #: ``(W, H)`` of the images and of the depth maps.
    image_grid: Tuple[int, int]
    depth_grid: Optional[Tuple[int, int]]

    names: List[str]
    image_paths: List[Path]
    depth_paths: List[Optional[Path]]
    Ks: np.ndarray              # [N,3,3], defined on ``depth_grid``
    cam_to_world: np.ndarray    # [N,4,4]
    depth_scales: np.ndarray    # [N] per-frame multiplier (1.0 when unset)

    #: How the depth grid relates to the image grid; see ``BundleWriter``.
    #: ``None`` for bundles written before the field existed, in which case the
    #: caller must assume a plain per-axis resize (the old behaviour).
    depth_resample: Optional[str] = None
    depth_crop_offset: Optional[Tuple[int, int, int, int]] = None

    @property
    def has_depth(self) -> bool:
        return self.depth_grid is not None and any(p is not None for p in self.depth_paths)

    def load_depth(self, i: int) -> Optional[np.ndarray]:
        p = self.depth_paths[i]
        return None if p is None else load_depth_any(p)


def read_bundle(path: str | Path) -> LoadedBundle:
    """Parse a ``surfel-feedforward/1`` bundle and validate its invariants."""
    root = Path(path)
    if (root / "frames.json").exists():
        mpath = root / "frames.json"
    else:  # accept a bundle nested one level down (e.g. <run>/bundle/)
        cands = sorted(root.glob("*/frames.json"))
        if not cands:
            raise FileNotFoundError(f"no frames.json under {root}")
        mpath = cands[0]
        root = mpath.parent

    with open(mpath, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    fmt = manifest.get("format")
    if fmt != FORMAT_ID:
        raise ValueError(
            f"{mpath}: format is {fmt!r}, expected {FORMAT_ID!r}. Re-export the "
            "bundle with surfel.data.feedforward instead of reading it directly."
        )

    frames = manifest.get("frames") or []
    if not frames:
        raise ValueError(f"{mpath}: bundle has no frames")

    # Validated before touching the filesystem: this is a statement about the
    # format, and reporting a missing image first would hide the real problem
    # behind an unrelated error.
    resample = manifest.get("depth_resample")
    crop = manifest.get("depth_crop_offset")
    if resample is not None and resample not in ("resize", "cover"):
        raise ValueError(
            f"{mpath}: unknown depth_resample {resample!r}; expected 'resize' or "
            "'cover'. A wrong value here silently mislocates every depth pixel, "
            "so it is refused rather than guessed."
        )

    names, imgs, deps, Ks, c2ws, scales = [], [], [], [], [], []
    for fr in frames:
        names.append(str(fr["name"]))
        imgs.append(root / fr["image"])
        deps.append(root / fr["depth"] if fr.get("depth") else None)
        K = np.asarray(fr["K"], dtype=np.float64)
        if K.shape != (3, 3):
            raise ValueError(f"{mpath}: frame {fr.get('index')} K is {K.shape}, want 3x3")
        Ks.append(K)
        c2w = np.asarray(fr["c2w"], dtype=np.float64)
        if c2w.shape != (4, 4):
            raise ValueError(f"{mpath}: frame {fr.get('index')} c2w is {c2w.shape}, want 4x4")
        c2ws.append(c2w)
        scales.append(float(fr.get("depth_scale", 1.0)))
        if not imgs[-1].exists():
            raise FileNotFoundError(f"{mpath}: frame image missing: {imgs[-1]}")

    ig = manifest.get("image_grid")
    dg = manifest.get("depth_grid")
    return LoadedBundle(
        root=root,
        manifest=manifest,
        image_grid=(int(ig[0]), int(ig[1])) if ig else (0, 0),
        depth_grid=(int(dg[0]), int(dg[1])) if dg else None,
        depth_resample=resample,
        depth_crop_offset=tuple(int(v) for v in crop) if crop else None,
        names=names,
        image_paths=imgs,
        depth_paths=deps,
        Ks=np.stack(Ks, axis=0),
        cam_to_world=np.stack(c2ws, axis=0),
        depth_scales=np.asarray(scales, dtype=np.float64),
    )


# --------------------------------------------------------------------------
# Adapters
# --------------------------------------------------------------------------
def scal3r_crop_geometry(
    image_w: int,
    image_h: int,
    *,
    proc_max_size: int = 518,
    proc_align_size: int = 14,
    center_crop: bool = True,
) -> Tuple[int, int, int, int]:
    """Replicate Scal3R's resize+crop to get ``(left, top, resized_w, resized_h)``.

    Mirrors ``determine_target_size`` + ``resize_to_cover`` + the centred crop in
    ``surfel``'s own code, so the bundle can state exactly how its depth grid
    relates to its images instead of leaving a reader to guess.

    Three details are reproduced because each changes the answer:

    * the target height is ``int(aspect * proc_max_size)`` then floored to a
      multiple of ``proc_align_size`` -- for 1297x840 that is 322, not 336;
    * ``resize_to_cover`` uses ``max`` of the two ratios and then rounds the
      *resized* size to ``proc_align_size``, which makes sx and sy differ
      slightly (0.399383 vs 0.400000 on garden);
    * the crop is centred by integer division, so an odd remainder drops the
      extra pixel from the bottom/right.

    Verified against Scal3R's actual pipeline for garden 1297x840 -> 518x322
    (resized 518x336, crop top=7).
    """
    align = max(1, int(proc_align_size))
    if proc_max_size > 0:
        target_h = int((image_h / image_w) * proc_max_size)
        target_w = int(proc_max_size)
    else:
        target_h, target_w = int(image_h), int(image_w)
    target_h = max(align, target_h // align * align)
    target_w = max(align, target_w // align * align)

    ratio = max(target_h / max(image_h, 1), target_w / max(image_w, 1))
    resized_h = max(align, round(image_h * ratio / align) * align)
    resized_w = max(align, round(image_w * ratio / align) * align)

    left = (resized_w - target_w) // 2 if center_crop else 0
    top = (resized_h - target_h) // 2 if center_crop else 0
    # Scal3R crops to (target_h, target_w), which is the depth grid.
    return int(left), int(top), int(resized_w), int(resized_h)


@dataclass(frozen=True)
class IntrinsicCheck:
    """Verdict from cross-checking a front end's K against a reference K.

    Three outcomes are possible and they are *not* interchangeable, so they are
    named rather than reduced to a boolean:

    ``"agrees"``
        The front end's K matches the reference mapped through the same
        resize+crop geometry. Nothing to do.

    ``"front_end_misfit"``
        The front end kept the reference geometry but misfit the camera -- most
        often the focal, with the principal point landing on its centred
        default. It re-estimated the camera; there is no bundle bug. Use the
        reference K for both unprojection and rendering.

    ``"crop_geometry_suspect"``
        The principal point disagrees *and* the front end did not fall back to a
        centred default. That is the signature of a mis-recorded resize/crop
        geometry, which is a bundle bug, not a front-end property.

    Telling the last two apart needs the front end's default principal point.
    Measured on two independent datasets, the front end places ``cx/cy`` exactly
    on the centre of its output grid every time. When the reference happens to
    map to that same centre the two hypotheses are indistinguishable, which is
    exactly why the check must report which branch it took instead of only
    reporting the residual.
    """

    verdict: str
    K_ref: np.ndarray
    K_front: np.ndarray
    d_fx_pct: float
    d_fy_pct: float
    d_cx_px: float
    d_cy_px: float
    front_end_principal_on_grid_centre: bool
    reference_principal_on_grid_centre: bool

    #: Tolerances that separate the verdicts. Focal beyond 1% is a real
    #: misfit; principal point beyond 1 px is beyond integer-pixel noise.
    FOCAL_TOL: float = 0.01
    PP_TOL: float = 1.0
    CENTRE_TOL: float = 1.0

    @property
    def should_override(self) -> bool:
        """Whether the reference K should replace the front end's K."""
        return self.verdict == "front_end_misfit"

    @property
    def is_bundle_bug(self) -> bool:
        return self.verdict == "crop_geometry_suspect"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "K_ref": self.K_ref.tolist(),
            "K_front": self.K_front.tolist(),
            "d_fx_pct": round(self.d_fx_pct, 3),
            "d_fy_pct": round(self.d_fy_pct, 3),
            "d_cx_px": round(self.d_cx_px, 3),
            "d_cy_px": round(self.d_cy_px, 3),
            "front_end_principal_on_grid_centre": (
                self.front_end_principal_on_grid_centre
            ),
            "reference_principal_on_grid_centre": (
                self.reference_principal_on_grid_centre
            ),
        }


def map_K_through_cover_crop(
    K_ref: np.ndarray,
    image_grid: Tuple[int, int],
    *,
    proc_max_size: int = 518,
    proc_align_size: int = 14,
    center_crop: bool = True,
) -> np.ndarray:
    """Reference K on the full image, expressed on the front end's depth grid.

    ``sx`` and ``sy`` come from the *resized* grid, not the depth grid: the
    depth grid is a crop of a uniform resize, so dividing by it would fold the
    cropped-away rows into the scale and introduce the anisotropy this exists to
    avoid. The crop offset shifts the principal point.
    """
    iw, ih = int(image_grid[0]), int(image_grid[1])
    left, top, rw, rh = scal3r_crop_geometry(
        iw,
        ih,
        proc_max_size=proc_max_size,
        proc_align_size=proc_align_size,
        center_crop=center_crop,
    )
    sx, sy = rw / float(iw), rh / float(ih)
    K_ref = np.asarray(K_ref, dtype=np.float64)
    return np.array(
        [
            [K_ref[0, 0] * sx, 0.0, K_ref[0, 2] * sx - left],
            [0.0, K_ref[1, 1] * sy, K_ref[1, 2] * sy - top],
            [0.0, 0.0, 1.0],
        ]
    )


def check_depth_intrinsics(
    K_front: np.ndarray,
    K_ref: np.ndarray,
    depth_grid: Tuple[int, int],
) -> IntrinsicCheck:
    """Compare a front end's depth-grid K against the reference-mapped K."""
    K_front = np.asarray(K_front, dtype=np.float64)
    K_ref = np.asarray(K_ref, dtype=np.float64)
    if K_front.shape != (3, 3) or K_ref.shape != (3, 3):
        raise ValueError(
            f"K must be 3x3; got front {K_front.shape} and ref {K_ref.shape}"
        )
    d_fx = float(K_front[0, 0] / K_ref[0, 0] - 1.0)
    d_fy = float(K_front[1, 1] / K_ref[1, 1] - 1.0)
    d_cx = float(K_front[0, 2] - K_ref[0, 2])
    d_cy = float(K_front[1, 2] - K_ref[1, 2])

    dw, dh = int(depth_grid[0]), int(depth_grid[1])
    cx_grid, cy_grid = dw / 2.0, dh / 2.0
    front_centred = bool(
        abs(K_front[0, 2] - cx_grid) < IntrinsicCheck.CENTRE_TOL
        and abs(K_front[1, 2] - cy_grid) < IntrinsicCheck.CENTRE_TOL
    )
    ref_centred = bool(
        abs(K_ref[0, 2] - cx_grid) < IntrinsicCheck.CENTRE_TOL
        and abs(K_ref[1, 2] - cy_grid) < IntrinsicCheck.CENTRE_TOL
    )

    focal_off = (
        abs(d_fx) > IntrinsicCheck.FOCAL_TOL
        or abs(d_fy) > IntrinsicCheck.FOCAL_TOL
    )
    pp_off = (
        abs(d_cx) > IntrinsicCheck.PP_TOL or abs(d_cy) > IntrinsicCheck.PP_TOL
    )

    # The front end's centred default only *explains* a principal-point
    # disagreement when the reference actually disagrees with that default.
    # Otherwise the comparison is uninformative (see the class docstring).
    pp_reestimated = front_centred and not ref_centred

    if pp_off and not pp_reestimated:
        verdict = "crop_geometry_suspect"
    elif focal_off or pp_reestimated:
        verdict = "front_end_misfit"
    else:
        verdict = "agrees"

    return IntrinsicCheck(
        verdict=verdict,
        K_ref=K_ref,
        K_front=K_front,
        d_fx_pct=100.0 * d_fx,
        d_fy_pct=100.0 * d_fy,
        d_cx_px=d_cx,
        d_cy_px=d_cy,
        front_end_principal_on_grid_centre=front_centred,
        reference_principal_on_grid_centre=ref_centred,
    )


def export_scal3r(
    run_dir: str | Path,
    out_dir: str | Path,
    *,
    image_dir: Optional[str | Path] = None,
    depth_dir: Optional[str | Path] = None,
    depth_suffix: Optional[str] = None,
    depth_format: str = "exr",
    proc_max_size: int = 518,
    proc_align_size: int = 14,
    center_crop: bool = True,
    notes: Optional[Sequence[str]] = None,
) -> Path:
    """Convert a Scal3R run directory into a bundle.

    Reads ``intri.yml`` / ``extri.yml`` (never ``mat.txt``: its rotation block
    carries a ``cbrt(det)`` factor, so it is not rigid) and, when present, the
    depth maps. Depth is optional: a poses-only bundle is valid and lets a run
    use Scal3R poses with SfM points.

    Scal3R's ``K`` describes the *depth* grid, which is smaller than the images
    (garden: 518x322 vs 1297x840). That is recorded, not corrected -- DGI must
    unproject with this K.

    ``depth_suffix`` is auto-detected when left as ``None``: predictors differ
    in container (Scal3R writes ``.exr``, a converted run may hold ``.npy``), and
    guessing it wrong would silently produce a poses-only bundle.
    """
    root = Path(run_dir)
    # Scal3R may nest the camera files one level down.
    if not (root / "intri.yml").exists():
        for cand in (root / "scal3r", root / "s3r"):
            if (cand / "intri.yml").exists():
                root = cand
                break
        else:
            raise FileNotFoundError(f"no intri.yml under {run_dir}")

    intri = read_opencv_yaml(root / "intri.yml")
    extri = read_opencv_yaml(root / "extri.yml")
    names = _yaml_names(intri)
    if _yaml_names(extri) != names:
        raise ValueError("intri.yml and extri.yml list different frames")

    img_dir = Path(image_dir) if image_dir else (root / "images")
    dep_dir = Path(depth_dir) if depth_dir else (root / "depths")

    # Resolve the container before walking frames. Auto-detection prefers an
    # explicit suffix, then whatever files are actually present; a wrong guess
    # would yield a poses-only bundle with no error.
    resolved_suffix = depth_suffix
    if resolved_suffix is None and dep_dir.is_dir():
        for ext in (".exr", ".npy"):
            if any(p.suffix.lower() == ext for p in dep_dir.iterdir()):
                resolved_suffix = ext
                break
    if resolved_suffix is None:
        resolved_suffix = ".exr"  # nothing to read; value is irrelevant

    # Frame-name resolution: Scal3R uses zero-padded indices, the source images
    # keep their original names. A wrong mapping gives 0 matched frames with no
    # error, so the mapping is applied to `name` and not only to the path.
    name_map: Dict[str, str] = {}
    for cand in (
        root.parent / "name_map.json",
        root / "name_map.json",
        root / "runtime" / "name_map.json",
    ):
        if cand.exists():
            with open(cand, "r", encoding="utf-8") as fh:
                name_map = {str(k): str(v) for k, v in json.load(fh).items()}
            break
    if not name_map:
        for cand in (root / "runtime" / "image_manifest.txt", root.parent / "runtime" / "image_manifest.txt"):
            if cand.exists():
                lines = [l.strip() for l in cand.read_text(encoding="utf-8").splitlines() if l.strip()]
                name_map = {f"{i:06d}": Path(l).name for i, l in enumerate(lines)}
                break

    def _img_for(tag: str, original: str) -> Optional[Path]:
        for stem in (original, tag):
            for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
                c = img_dir / f"{Path(stem).stem}{ext}"
                if c.exists():
                    return c
        return None

    writer: Optional[BundleWriter] = None
    kept, skipped = 0, 0
    for tag in names:
        original = name_map.get(tag, tag)
        img = _img_for(tag, original)
        if img is None:
            skipped += 1
            continue

        # Build c2w from the rigid w2c pair.
        Rot = intri.get(f"Rot_{tag}", extri.get(f"Rot_{tag}"))
        T = intri.get(f"T_{tag}", extri.get(f"T_{tag}"))
        if Rot is None or T is None:
            skipped += 1
            continue
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = np.asarray(Rot, dtype=np.float64).reshape(3, 3)
        w2c[:3, 3] = np.asarray(T, dtype=np.float64).ravel()[:3]
        c2w = np.linalg.inv(w2c)

        K = np.asarray(intri[f"K_{tag}"], dtype=np.float64).reshape(3, 3)

        depth = None
        if dep_dir.exists():
            dp = dep_dir / f"{tag}{resolved_suffix}"
            if dp.exists():
                try:
                    depth = load_depth_any(dp)
                except Exception:
                    depth = None

        if writer is None:
            from PIL import Image

            with Image.open(img) as im:
                iw, ih = im.size
            geom = scal3r_crop_geometry(
                int(iw),
                int(ih),
                proc_max_size=proc_max_size,
                proc_align_size=proc_align_size,
                center_crop=center_crop,
            )
            writer = BundleWriter(
                root=Path(out_dir),
                source="scal3r",
                image_grid=(int(iw), int(ih)),
                depth_format=depth_format,
                # Scal3R builds its input as ``resize_to_cover`` (uniform) then
                # ``crop_nhwc_image`` (centre crop, ``center_crop=True`` by
                # default). Recording the *measured* geometry -- rather than
                # letting the reader infer it from two grid sizes -- is what
                # makes the inverse exact: the resized grid is aligned to
                # ``proc_align_size``, so its vertical scale differs from the
                # horizontal one in the fourth decimal and the crop is not
                # necessarily centred on an integer pixel.
                depth_resample="cover",
                depth_crop_offset=geom,
                gauge={
                    "kind": "similarity",
                    "scale": 1.0,
                    "note": (
                        "Scal3R's own arbitrary gauge; poses and depth are mutually "
                        "consistent but not metric. Use gauge.mode=normalize "
                        "downstream, or fit a Sim(3) against a metric reference."
                    ),
                },
                notes=list(notes or []) + [
                    "K is defined on the depth grid; DGI must unproject with it",
                    "poses come from extri.yml (rigid w2c); mat.txt was not used",
                ],
            )
        writer.add(
            name=original if original != tag else tag,
            image_src=img,
            K=K,
            c2w=c2w,
            depth=depth,
        )
        kept += 1

    if writer is None:
        raise RuntimeError(
            f"no frames could be assembled from {run_dir}: {skipped} were skipped "
            "(missing image or pose). Check image_dir."
        )
    if skipped:
        writer.notes.append(f"{skipped} frame(s) skipped for a missing image or pose")
    return writer.write()


__all__ = [
    "FORMAT_ID",
    "BundleFrame",
    "BundleWriter",
    "IntrinsicCheck",
    "LoadedBundle",
    "check_depth_intrinsics",
    "map_K_through_cover_crop",
    "read_bundle",
    "read_opencv_yaml",
    "save_depth_npy",
    "load_depth_any",
    "export_scal3r",
]
