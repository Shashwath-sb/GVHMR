# GVHMR Cricket-Pipeline Optimizations

Status: **implemented on this branch (`main`)**, not yet validated on GPU. Continue from the verification section below.

## Context

GVHMR's upstream demo (`tools/demo/demo.py`) is built for sharing rendered videos in a Colab notebook. For our cricket-shot mesh extraction (indoor nets, single batsman, static camera, ~4 s × 60 fps clips on an L40S), the upstream defaults waste time:

- Renders a 1080p mesh-overlay video and a 24 mm "global" view per clip (~70 s/clip).
- Copies the input video into the output dir before processing (extra re-encode).
- Runs ViTPose (huge ViT-H/16) and HMR2 backbone in FP32 at hardcoded `batch_size=16` — well below what L40S 48 GB can sustain.
- Repeats every preprocess stage on every invocation when re-running the same clip.
- Ships a multi-step DPVO build (Eigen download + CUDA compile of `third-party/DPVO`) we never use because the camera is static.
- The tracker picks "top-1 by area-sum", which can silently lock onto a coach / bowler / net-side person instead of the batsman.

Production target: SMPL params + `(L, 22, 3)` 3D joint positions per clip, written to `outputs/demo/<name>/hmr4d_results.pt`. No rendered video.

### Frame-rate decision (deliberate)

We feed all input frames to GVHMR at native rate (60 fps now, possibly 120/240 fps in stadium). HMR4D's motion prior was trained at 30 fps, so at 60 fps each predicted frame-to-frame motion looks at half real-world velocity — i.e., the output reads like slow-mo. That's acceptable here:

- Per-frame SMPL params (pose, shape, root) remain valid.
- Downstream consumers that want real-world joint velocities should multiply by `(input_fps / 30)`.
- Trade strict velocity correctness for higher temporal density (more data points through the bat-swing).

### Env target

**Python 3.10 + PyTorch 2.3.0 + CUDA 12.1.** PyPI ships pytorch3d only for macOS (≤cp310, no CUDA). No py3.12 wheel exists at `dl.fbaipublicfiles.com` either. Stay on py3.10. User-side: Docker container with py3.10 base.

## Files changed on this branch

| File | Change |
|------|--------|
| `tools/demo/demo.py` | New CLI flags, drop input-copy, gate render, force-preprocess, batch sizes, FK joints, per-stage timing, `--validate-fp16` |
| `hmr4d/utils/preproc/vitpose.py` | FP16, configurable batch size (default 64); cast heatmap back to fp32 for numpy UDP postprocess |
| `hmr4d/utils/preproc/vitfeat_extractor.py` | FP16, configurable batch size (default 64); save features as fp32 |
| `hmr4d/utils/preproc/tracker.py` | `get_one_track(video_path, person_bbox=None)` — closest-to-center picker, `(cx, cy)` override, top-1-area tie-break |
| `gvhmr_colab_demo.py` | Drop DPVO install + checkpoint, drop `display_video`, replace with `download_checkpoints.sh` call |
| `docs/INSTALL.md` | Hard-pin py3.10 + cu121 + torch 2.3, explicit install order, DPVO marked optional |
| `tools/install/download_checkpoints.sh` (new) | Single-command aria2c fetch of 5 checkpoints (no DPVO) |

## CLI surface (`tools/demo/demo.py`)

| Flag | Default | Purpose |
|------|---------|---------|
| `--video` | `inputs/demo/dance_3.mp4` | Input video path (single clip). |
| `--output_root` | `outputs/demo` | Output root; final dir is `<output_root>/<video_stem>/`. |
| `--moving-cam` | off | Opt-in: run SimpleVO/DPVO. Default assumes static camera. |
| `-s` / `--static_cam` | (no-op alias) | Accepted for back-compat; static-cam is now the default. |
| `--use_dpvo` | off | Use DPVO (only if `--moving-cam`). |
| `--f_mm` | None | Override fullframe focal length in mm. |
| `--render` | off | Opt-in: render incam + global videos and merge. |
| `--force-preprocess` | off | Wipe cached `bbx.pt` / `vitpose.pt` / `vit_features.pt` / `slam_results.pt` before running. |
| `--vitpose-bs` | 64 | ViTPose batch size (real GPU batch is 2× because of `flip_test`). |
| `--hmr2-bs` | 64 | HMR2 feature-extractor batch size. |
| `--person-bbox "cx,cy"` | None | Image-pixel hint for which YOLO track is the batsman. |
| `--validate-fp16` | off | One-time: run preprocess in fp16 AND fp32, report max-abs diffs, exit. |
| `--verbose` | off | Save bbox/vitpose video overlays. |

## Output schema (`hmr4d_results.pt`)

```python
{
  "smpl_params_global": {body_pose, betas, global_orient, transl},  # SMPL-X
  "smpl_params_incam":  {body_pose, betas, global_orient, transl},  # SMPL-X, cam frame
  "K_fullimg":          (L, 3, 3),                                   # camera intrinsics
  "joints_incam":       (L, 22, 3),  # SMPL-X joints in cam frame, meters     [NEW]
  "joints_global":      (L, 22, 3),  # SMPL-X joints in gravity-aligned world  [NEW]
  "net_outputs":        {...},        # intermediate network outputs (debug)
}
```

For shot kinematics (bat-hand path, footwork distance, joint speed in m/s), use `joints_global`. For 2D overlay on the original video, use `joints_incam` projected with `K_fullimg`.

## Verification (run on the GPU machine)

Preconditions: cloned this repo, py3.10 env active, `pip install -r requirements.txt && pip install -e .` done, `bash tools/install/download_checkpoints.sh` done.

A representative cricket clip lives at `session-030d8df5-…/1/orig_left.mp4` (1920×1080, 60 fps, ~242 frames).

```bash
# 1. End-to-end smoke (default: static-cam, no render)
python tools/demo/demo.py --video=session-030d8df5-.../1/orig_left.mp4
# Expected files:
#   outputs/demo/orig_left/preprocess/{bbx.pt, vitpose.pt, vit_features.pt}
#   outputs/demo/orig_left/hmr4d_results.pt
# Expected NOT to be created:
#   0_input_video.mp4, 1_incam.mp4, 2_global.mp4, *_3_incam_global_horiz.mp4

# 2. Re-run is fast (caches hit)
python tools/demo/demo.py --video=session-030d8df5-.../1/orig_left.mp4
# Should skip YOLO, ViTPose, HMR2 features.

# 3. Cache invalidation
python tools/demo/demo.py --video=session-030d8df5-.../1/orig_left.mp4 --force-preprocess

# 4. Render path still works (debug)
python tools/demo/demo.py --video=session-030d8df5-.../1/orig_left.mp4 --render

# 5. Moving-cam still works (regression check)
python tools/demo/demo.py --video=session-030d8df5-.../1/orig_left.mp4 --moving-cam

# 6. FP16 vs FP32 sanity check (one-time)
python tools/demo/demo.py --video=session-030d8df5-.../1/orig_left.mp4 --validate-fp16
# Expect:
#   [Validate-FP16] PASS  kp_max_abs_diff<1.0px  feat_cos_min>0.999  nan_or_inf=False
```

Sanity checks on the saved output:

```python
import torch
r = torch.load("outputs/demo/orig_left/hmr4d_results.pt")
assert set(r) >= {"smpl_params_global", "smpl_params_incam", "K_fullimg", "joints_incam", "joints_global"}
assert r["joints_incam"].shape == (242, 22, 3)   # native 60 fps × 4.04 s
assert r["joints_global"].shape == (242, 22, 3)
assert torch.isfinite(r["joints_incam"]).all()

vit = torch.load("outputs/demo/orig_left/preprocess/vit_features.pt")
assert vit.dtype == torch.float32

vp = torch.load("outputs/demo/orig_left/preprocess/vitpose.pt")
assert vp.shape == (242, 17, 3) and torch.isfinite(vp).all()
```

### Expected timing (L40S, 4 s × 60 fps clip)

| Stage | Cold | Cached |
|-------|------|--------|
| YOLO + tracking | ~3 s | 0 |
| ViTPose (fp16, bs=64) | ~3 s | 0 |
| HMR2 features (fp16, bs=64) | ~4 s | 0 |
| HMR4D inference | ~1 s | ~1 s |
| FK | ~0.1 s | ~0.1 s (or 0 if cached) |
| **Total** | **~10–12 s** | **~1.5 s** |

Compared to upstream demo: ~80–100 s/clip (mostly rendering).

## Known follow-ups (not done in this branch)

1. **In-process batch over many clips.** Current `tools/demo/demo_folder.py` shells out to `demo.py` per clip, paying model-load cost (~10 s) every time. For 38 cricket clips that's ~6 min of just loading. A batch script that loads YOLO/ViTPose/HMR2/GVHMR once and loops over clips would amortize this to seconds per clip after the first.
2. **Output-dir name collisions.** `outputs/demo/<video_stem>/` uses `Path(video).stem`. Every cricket clip is `orig_left.mp4` — they'll all collide on `outputs/demo/orig_left/`. Workaround now: pass `--output_root outputs/demo/<ball_id>` per clip. Better: derive `video_name` from the parent dir as well (e.g. `<session>_<ball_id>_<orig_left>`).
3. **FP16 fallback path.** If `--validate-fp16` fails on a future clip type, we'd want a `--no-fp16` runtime flag rather than editing constructor calls. Easy to add.
4. **Stereo fusion.** Each `session-…/N/` has `orig_left.mp4` + `orig_right.mp4`. GVHMR is monocular, so we currently process one view at a time. If stereo fusion becomes valuable (e.g. to disambiguate depth or hand position at bat-impact), that's a phase-2 effort.
5. **Bat-impact-aware windowing.** Process only the ~1.5 s shot window instead of the full 4 s — `--start-sec` / `--end-sec` flags via ffmpeg trim. Cheap to add once the upstream shot-detector is wired in.
6. **Save a fp32 fallback for vit_features.** Already done, but worth validating that the GVHMR transformer's `f_imgseq` consumer still produces correct outputs when the upstream features are fp32-but-came-from-fp16. If the temporal model is sensitive to that small numerical noise, we may need to pin the HMR2 backbone to fp32 (loses the ~2× speedup on that stage but keeps everything else).

## How to ship if validation fails

If `--validate-fp16` fails (kp_diff ≥ 1 px, or NaN/Inf, or feat_cos < 0.999):

1. Disable FP16 globally by setting `fp16=False` in the two constructor sites in `tools/demo/demo.py:run_preprocess` (`VitPoseExtractor(...)` and `Extractor(...)`). Re-run.
2. If that passes, keep FP32 and skip Step 3 of the original optimization plan. Render-off + bs=64 + force-preprocess still get most of the speedup.
3. File a follow-up to investigate which stage is fp16-fragile (likely the heatmap argmax for ViTPose under aggressive bat motion).
