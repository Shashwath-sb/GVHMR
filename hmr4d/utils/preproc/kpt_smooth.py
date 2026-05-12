"""Temporal smoothing of ViTPose 2D keypoints.

Aimed at categorical misdetections (e.g., an occluded wrist snapping to
the head for one or many frames) on top of an otherwise smooth motion
signal — not at general jitter, which the downstream GVHMR temporal model
already handles.

Three passes (the anatomical pre-pass is the heavy lifter for multi-frame
failure modes that pure temporal smoothing can't fix):

0. Anatomical sanity check. For each kinematic chain (shoulder→elbow,
   elbow→wrist, hip→knee, knee→ankle), compute the per-clip robust median
   bone length, then zero the confidence of any frame whose bone length
   exceeds `anat_scale` × that median. This catches the cricket failure
   mode where ViTPose flips between two stable positions for 5–11 frames
   in a row — temporal median can't help when the wrong mode dominates a
   neighborhood, but geometry is independent of time.

1. Confidence-gated linear interpolation. ViTPose's own confidence (plus
   any anatomically-zeroed frames from Pass 0) gates the interpolation.
   Frames whose conf < low_conf get (x, y) replaced by linear interpolation
   from surrounding confident frames. Confidence values themselves are
   left untouched after Pass 1 so downstream consumers see the original
   uncertainty signal.

2. Temporal median (window=5 default). Mops up residual 1–2 frame spikes
   that the geometric check missed (e.g., a confident misdetection whose
   bone length happened to stay near-plausible). Median has zero lag on
   smooth motion — median({good, good, good, good, good}) == good — which
   is why EMA isn't a good fit even though it's the more obvious choice.
"""
import numpy as np
import torch


# COCO-17 kinematic chains, (parent_idx, child_idx)
# 5=L_sh, 6=R_sh, 7=L_el, 8=R_el, 9=L_wr, 10=R_wr,
# 11=L_hip, 12=R_hip, 13=L_knee, 14=R_knee, 15=L_ank, 16=R_ank
COCO_CHAINS = [
    (5, 7), (7, 9),     # left arm
    (6, 8), (8, 10),    # right arm
    (11, 13), (13, 15), # left leg
    (12, 14), (14, 16), # right leg
]


def anatomical_filter(kpts, scale=1.5, jump_threshold=50.0):
    """
    Pass 0: zero the conf of frames whose child-joint position is
    anatomically implausible AND arrived via a sudden positional jump.

    The two-criterion test (bone-too-long AND sudden jump) is what
    distinguishes a categorical misdetection from genuine fast motion:

    - **Bad cricket case** (right elbow snaps onto the head): the bone
      length balloons to ~1.8× the typical value AND the elbow position
      jumps 100+ px between consecutive frames. Both criteria fire — flag.

    - **Genuine fast motion** (left wrist during the bat swing): the bone
      length naturally extends to ~1.8× the foreshortened-stance value
      because the arm is now perpendicular to the camera. But the frame-
      to-frame position delta is tiny (~5 px). Only the bone-length test
      fires — leave alone.

    Algorithm: for each (parent, child) chain, find contiguous frames where
    the bone length exceeds `scale` × the global median. A block is flagged
    iff its boundary (entry or exit transition) has a child-joint position
    jump > `jump_threshold`. Frames inside flagged blocks get their child
    conf zeroed; Pass 1 then interpolates from confident neighbors.

    Args:
        kpts: (F, J, 3) tensor — (x, y, conf) per frame per joint.
        scale: bone-length threshold multiplier on the per-clip global
            median. 1.5 is a clean separator for the cricket failure mode.
        jump_threshold: pixels. A block boundary qualifies as "sudden" if
            the child joint moved more than this between consecutive frames.
            50 px is conservative — genuine swing motion peaks at ~30 px/frame
            in cricket clips at 60 fps.

    Returns:
        (kpts_out, n_zeroed): tensor with conf zeroed on flagged frames,
        and total count of (frame, joint) entries that got flagged.
    """
    out = kpts.clone()
    xy = out[..., :2]
    conf = out[..., 2]
    F = out.shape[0]
    n_zeroed = 0

    for parent, child in COCO_CHAINS:
        dists = (xy[:, parent] - xy[:, child]).norm(dim=-1)  # (F,)
        ref = dists.median()
        too_long = dists > scale * ref  # (F,) bool

        # Position discontinuities of the child joint, frame-to-frame
        deltas = (xy[1:, child] - xy[:-1, child]).norm(dim=-1)  # (F-1,)
        big_jump = deltas > jump_threshold  # (F-1,) bool

        # For frame index t: jump_in[t]  = "big jump from t-1 -> t"
        #                    jump_out[t] = "big jump from t   -> t+1"
        jump_in = torch.cat([torch.tensor([False]), big_jump])  # (F,)
        jump_out = torch.cat([big_jump, torch.tensor([False])])  # (F,)

        bad = torch.zeros(F, dtype=torch.bool)
        i = 0
        while i < F:
            if not too_long[i]:
                i += 1
                continue
            # Found a too-long block starting at i; extend while still too-long.
            j = i
            while j < F and too_long[j]:
                j += 1
            # Block is [i, j-1] inclusive. Check for discontinuity at either boundary.
            entered_via_jump = bool(jump_in[i])
            exited_via_jump = (j < F) and bool(jump_out[j - 1])
            if entered_via_jump or exited_via_jump:
                bad[i:j] = True
            i = j

        n_zeroed += int(bad.sum())
        conf[bad, child] = 0.0

    return out, n_zeroed


def smooth_keypoints(kpts, low_conf=0.3, median_window=3, anatomical=True, anat_scale=1.5):
    """
    Args:
        kpts: (F, J, 3) torch.Tensor or np.ndarray. Last dim is (x, y, conf).
        low_conf: frames with conf < this get interpolated. 0 disables Pass 1.
        median_window: odd int ≥ 1. 1 disables Pass 2.
        anatomical: run Pass 0 (geometric bone-length check) before Pass 1.
        anat_scale: passed through to `anatomical_filter`. 1.5 is a safe default.

    Returns:
        Same shape/dtype/device as input, with (x, y) smoothed; conf untouched.
    """
    is_tensor = isinstance(kpts, torch.Tensor)
    n_anat = 0
    if anatomical:
        # Run Pass 0 on a tensor copy so the zeroed-conf signal flows to Pass 1.
        kpts_tensor = kpts if is_tensor else torch.from_numpy(kpts)
        kpts_tensor, n_anat = anatomical_filter(kpts_tensor, scale=anat_scale)
        if is_tensor:
            orig_dtype, orig_device = kpts.dtype, kpts.device
            arr = kpts_tensor.detach().cpu().numpy().astype(np.float64, copy=True)
        else:
            arr = kpts_tensor.numpy().astype(np.float64, copy=True)
    elif is_tensor:
        orig_dtype, orig_device = kpts.dtype, kpts.device
        arr = kpts.detach().cpu().numpy().astype(np.float64, copy=True)
    else:
        arr = kpts.astype(np.float64, copy=True)

    F, J, _ = arr.shape
    xy = arr[..., :2].copy()
    conf = arr[..., 2]

    n_interp = 0
    if low_conf > 0:
        t = np.arange(F)
        for j in range(J):
            good = conf[:, j] >= low_conf
            n_bad = int((~good).sum())
            if good.sum() < 2 or n_bad == 0:
                continue
            for coord in (0, 1):
                xy[:, j, coord] = np.interp(t, t[good], xy[good, j, coord])
            n_interp += n_bad

    if median_window > 1:
        if median_window % 2 == 0:
            raise ValueError("median_window must be odd")
        pad = median_window // 2
        padded = np.pad(xy, ((pad, pad), (0, 0), (0, 0)), mode="edge")
        out = np.empty_like(xy)
        for i in range(F):
            out[i] = np.median(padded[i : i + median_window], axis=0)
        xy = out

    arr[..., :2] = xy
    # Restore original confidence values — Pass 0 zeroed them only to drive
    # the interpolation in Pass 1; downstream consumers should see the
    # original ViTPose uncertainty signal.
    if is_tensor:
        arr[..., 2] = kpts.detach().cpu().numpy()[..., 2]
    else:
        arr[..., 2] = kpts[..., 2]

    out_tensor = torch.from_numpy(arr).float() if is_tensor else arr
    if is_tensor:
        out_tensor = out_tensor.to(dtype=orig_dtype, device=orig_device)
    return out_tensor, {"n_interp": n_interp, "n_anatomical": n_anat}
