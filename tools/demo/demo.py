import cv2
import torch
import pytorch_lightning as pl
import numpy as np
import argparse
from hmr4d.utils.pylogger import Log
import hydra
from hydra import initialize_config_module, compose
from pathlib import Path
from pytorch3d.transforms import quaternion_to_matrix

from hmr4d.configs import register_store_gvhmr
from hmr4d.utils.video_io_utils import (
    get_video_lwh,
    read_video_np,
    save_video,
    merge_videos_horizontal,
    get_writer,
    get_video_reader,
)
from hmr4d.utils.vis.cv2_utils import draw_bbx_xyxy_on_image_batch, draw_coco17_skeleton_batch

from hmr4d.utils.preproc import Tracker, Extractor, VitPoseExtractor, SimpleVO

from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy, estimate_K, convert_K_to_K4, create_camera_sensor
from hmr4d.utils.geo_transform import compute_cam_angvel
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
from hmr4d.utils.net_utils import detach_to_cpu, to_cuda
from hmr4d.utils.smplx_utils import make_smplx
from hmr4d.utils.vis.renderer import Renderer, get_global_cameras_static, get_ground_params_from_points
from tqdm import tqdm
from hmr4d.utils.geo_transform import apply_T_on_points, compute_T_ayfz2ay
from einops import einsum, rearrange


CRF = 23  # 17 is lossless, every +6 halves the mp4 size


def parse_args_to_cfg():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default="inputs/demo/dance_3.mp4")
    parser.add_argument("--output_root", type=str, default=None, help="by default to outputs/demo")
    # Static-cam is the cricket-nets default. Pass --moving-cam to opt out (runs SimpleVO/DPVO).
    parser.add_argument("--moving-cam", dest="moving_cam", action="store_true",
                        help="Opt-in: run visual odometry. Default assumes static camera.")
    parser.add_argument("-s", "--static_cam", action="store_true",
                        help="No-op alias kept for back-compat; static-cam is now the default.")
    parser.add_argument("--use_dpvo", action="store_true", help="If true, use DPVO. By default not using DPVO.")
    parser.add_argument(
        "--f_mm",
        type=int,
        default=None,
        help="Focal length of fullframe camera in mm. Leave it as None to use default values."
        "For iPhone 15p, the [0.5x, 1x, 2x, 3x] lens have typical values [13, 24, 48, 77]."
        "If the camera zoom in a lot, you can try 135, 200 or even larger values.",
    )
    parser.add_argument("--verbose", action="store_true", help="If true, draw intermediate results")
    parser.add_argument("--render", action="store_true",
                        help="Opt-in: render incam + global videos and merge. Off by default.")
    parser.add_argument("--force-preprocess", dest="force_preprocess", action="store_true",
                        help="Wipe cached preprocess artifacts (bbx/vitpose/vit_features/slam) before running.")
    parser.add_argument("--vitpose-bs", dest="vitpose_bs", type=int, default=64,
                        help="ViTPose batch size. Real GPU batch is 2x with flip_test.")
    parser.add_argument("--hmr2-bs", dest="hmr2_bs", type=int, default=64,
                        help="HMR2 feature-extractor batch size.")
    parser.add_argument("--person-bbox", dest="person_bbox", type=str, default=None,
                        help='"cx,cy" in image-pixel coords; selects the track closest to that point.')
    parser.add_argument("--validate-fp16", dest="validate_fp16", action="store_true",
                        help="Run preprocess in fp16 AND fp32, report max-abs diffs, then exit.")
    parser.add_argument("--smooth-keypoints", dest="smooth_keypoints", action="store_true",
                        help="Apply confidence-gated interpolation + 3-frame median to ViTPose "
                             "kp2d before feeding to GVHMR. Fixes single-frame categorical "
                             "misdetections (e.g., occluded wrist snapping to the head).")
    parser.add_argument("--smooth-low-conf", dest="smooth_low_conf", type=float, default=0.3,
                        help="Pass-1 confidence threshold: frames below this get interpolated. "
                             "Set 0 to disable Pass 1. Default 0.3.")
    parser.add_argument("--smooth-median-window", dest="smooth_median_window", type=int, default=5,
                        help="Pass-2 temporal median window (odd int). 1 disables Pass 2. "
                             "Default 5 (kills up-to-2-frame outliers; zero lag on smooth motion). "
                             "Drop to 3 for tighter motion fidelity if your spikes are always 1 frame.")
    parser.add_argument("--no-anatomical", dest="no_anatomical", action="store_true",
                        help="Disable Pass 0 (geometric bone-length sanity check). Pass 0 catches "
                             "multi-frame failure modes that temporal median can't fix — like an "
                             "occluded right elbow hallucinating onto the head for 11 frames.")
    parser.add_argument("--anat-scale", dest="anat_scale", type=float, default=1.5,
                        help="Pass 0 threshold: bone lengths > anat_scale × per-clip robust median "
                             "are flagged as implausible. Default 1.5 (clean separation on the "
                             "cricket bistability case; tighten toward 1.3 if false negatives, "
                             "loosen toward 1.8 if genuine arm extensions are getting rejected).")
    args = parser.parse_args()

    static_cam = not args.moving_cam

    # Parse --person-bbox "cx,cy"
    person_bbox = None
    if args.person_bbox is not None:
        try:
            cx, cy = (float(v) for v in args.person_bbox.split(","))
            person_bbox = (cx, cy)
        except Exception as e:
            raise ValueError(f"--person-bbox must be 'cx,cy', got {args.person_bbox!r}") from e

    # Input
    video_path = Path(args.video).resolve()
    assert video_path.exists(), f"Video not found at {video_path}"
    length, width, height = get_video_lwh(video_path)
    Log.info(f"[Input]: {video_path}")
    Log.info(f"(L, W, H) = ({length}, {width}, {height})")
    # Cfg
    with initialize_config_module(version_base="1.3", config_module=f"hmr4d.configs"):
        overrides = [
            f"video_name={video_path.stem}",
            f"static_cam={static_cam}",
            f"verbose={args.verbose}",
            f"use_dpvo={args.use_dpvo}",
            f"video_path={video_path}",
        ]
        if args.f_mm is not None:
            overrides.append(f"f_mm={args.f_mm}")
        if args.output_root is not None:
            overrides.append(f"output_root={args.output_root}")
        register_store_gvhmr()
        cfg = compose(config_name="demo", overrides=overrides)

    Log.info(f"[Output Dir]: {cfg.output_dir}")
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.preprocess_dir).mkdir(parents=True, exist_ok=True)

    return cfg, args, person_bbox


@torch.no_grad()
def run_preprocess(cfg, vitpose_bs=64, hmr2_bs=64, person_bbox=None, force_preprocess=False):
    Log.info(f"[Preprocess] Start!")
    tic = Log.time()
    video_path = cfg.video_path
    paths = cfg.paths
    static_cam = cfg.static_cam
    verbose = cfg.verbose
    timings = {}

    if force_preprocess:
        Log.info("[Preprocess] --force-preprocess: wiping cached artifacts")
        for p in (paths.bbx, paths.vitpose, paths.vit_features, paths.slam):
            Path(p).unlink(missing_ok=True)

    # Get bbx tracking result
    stage_tic = Log.time()
    if not Path(paths.bbx).exists():
        tracker = Tracker()
        bbx_xyxy = tracker.get_one_track(video_path, person_bbox=person_bbox).float()  # (L, 4)
        bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()  # (L, 3) apply aspect ratio and enlarge
        torch.save({"bbx_xyxy": bbx_xyxy, "bbx_xys": bbx_xys}, paths.bbx)
        del tracker
        timings["yolo"] = Log.time() - stage_tic
    else:
        bbx_xys = torch.load(paths.bbx)["bbx_xys"]
        Log.info(f"[Preprocess] bbx (xyxy, xys) from {paths.bbx}")
        timings["yolo"] = 0.0  # cached
    if verbose:
        video = read_video_np(video_path)
        bbx_xyxy = torch.load(paths.bbx)["bbx_xyxy"]
        video_overlay = draw_bbx_xyxy_on_image_batch(bbx_xyxy, video)
        save_video(video_overlay, cfg.paths.bbx_xyxy_video_overlay)

    # Get VitPose
    stage_tic = Log.time()
    if not Path(paths.vitpose).exists():
        vitpose_extractor = VitPoseExtractor(batch_size=vitpose_bs)
        vitpose = vitpose_extractor.extract(video_path, bbx_xys)
        torch.save(vitpose, paths.vitpose)
        del vitpose_extractor
        timings["vitpose"] = Log.sync_time() - stage_tic
    else:
        vitpose = torch.load(paths.vitpose)
        Log.info(f"[Preprocess] vitpose from {paths.vitpose}")
        timings["vitpose"] = 0.0  # cached
    if verbose:
        video = read_video_np(video_path)
        video_overlay = draw_coco17_skeleton_batch(video, vitpose, 0.5)
        save_video(video_overlay, paths.vitpose_video_overlay)

    # Get vit features
    stage_tic = Log.time()
    if not Path(paths.vit_features).exists():
        extractor = Extractor(batch_size=hmr2_bs)
        vit_features = extractor.extract_video_features(video_path, bbx_xys)
        torch.save(vit_features, paths.vit_features)
        del extractor
        timings["hmr2"] = Log.sync_time() - stage_tic
    else:
        Log.info(f"[Preprocess] vit_features from {paths.vit_features}")
        timings["hmr2"] = 0.0  # cached

    # Get visual odometry results
    if not static_cam:  # use slam to get cam rotation
        if not Path(paths.slam).exists():
            if not cfg.use_dpvo:
                simple_vo = SimpleVO(cfg.video_path, scale=0.5, step=8, method="sift", f_mm=cfg.f_mm)
                vo_results = simple_vo.compute()  # (L, 4, 4), numpy
                torch.save(vo_results, paths.slam)
            else:  # DPVO
                from hmr4d.utils.preproc.slam import SLAMModel

                length, width, height = get_video_lwh(cfg.video_path)
                K_fullimg = estimate_K(width, height)
                intrinsics = convert_K_to_K4(K_fullimg)
                slam = SLAMModel(video_path, width, height, intrinsics, buffer=4000, resize=0.5)
                bar = tqdm(total=length, desc="DPVO")
                while True:
                    ret = slam.track()
                    if ret:
                        bar.update()
                    else:
                        break
                slam_results = slam.process()  # (L, 7), numpy
                torch.save(slam_results, paths.slam)
        else:
            Log.info(f"[Preprocess] slam results from {paths.slam}")

    Log.info(f"[Preprocess] End. Time elapsed: {Log.time()-tic:.2f}s")
    return timings


def load_data_dict(cfg):
    paths = cfg.paths
    length, width, height = get_video_lwh(cfg.video_path)
    if cfg.static_cam:
        R_w2c = torch.eye(3).repeat(length, 1, 1)
    else:
        traj = torch.load(cfg.paths.slam)
        if cfg.use_dpvo:  # DPVO
            traj_quat = torch.from_numpy(traj[:, [6, 3, 4, 5]])
            R_w2c = quaternion_to_matrix(traj_quat).mT
        else:  # SimpleVO
            R_w2c = torch.from_numpy(traj[:, :3, :3])
    if cfg.f_mm is not None:
        K_fullimg = create_camera_sensor(width, height, cfg.f_mm)[2].repeat(length, 1, 1)
    else:
        K_fullimg = estimate_K(width, height).repeat(length, 1, 1)

    data = {
        "length": torch.tensor(length),
        "bbx_xys": torch.load(paths.bbx)["bbx_xys"],
        "kp2d": torch.load(paths.vitpose),
        "K_fullimg": K_fullimg,
        "cam_angvel": compute_cam_angvel(R_w2c),
        "f_imgseq": torch.load(paths.vit_features),
    }
    return data


def render_incam(cfg):
    incam_video_path = Path(cfg.paths.incam_video)
    if incam_video_path.exists():
        Log.info(f"[Render Incam] Video already exists at {incam_video_path}")
        return

    pred = torch.load(cfg.paths.hmr4d_results)
    smplx = make_smplx("supermotion").cuda()
    smplx2smpl = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt").cuda()
    faces_smpl = make_smplx("smpl").faces

    # smpl
    smplx_out = smplx(**to_cuda(pred["smpl_params_incam"]))
    pred_c_verts = torch.stack([torch.matmul(smplx2smpl, v_) for v_ in smplx_out.vertices])

    # -- rendering code -- #
    video_path = cfg.video_path
    length, width, height = get_video_lwh(video_path)
    K = pred["K_fullimg"][0]

    # renderer
    renderer = Renderer(width, height, device="cuda", faces=faces_smpl, K=K)
    reader = get_video_reader(video_path)  # (F, H, W, 3), uint8, numpy
    bbx_xys_render = torch.load(cfg.paths.bbx)["bbx_xys"]

    # -- render mesh -- #
    verts_incam = pred_c_verts
    writer = get_writer(incam_video_path, fps=30, crf=CRF)
    for i, img_raw in tqdm(enumerate(reader), total=get_video_lwh(video_path)[0], desc=f"Rendering Incam"):
        img = renderer.render_mesh(verts_incam[i].cuda(), img_raw, [0.8, 0.8, 0.8])

        # # bbx
        # bbx_xys_ = bbx_xys_render[i].cpu().numpy()
        # lu_point = (bbx_xys_[:2] - bbx_xys_[2:] / 2).astype(int)
        # rd_point = (bbx_xys_[:2] + bbx_xys_[2:] / 2).astype(int)
        # img = cv2.rectangle(img, lu_point, rd_point, (255, 178, 102), 2)

        writer.write_frame(img)
    writer.close()
    reader.close()


def render_global(cfg):
    global_video_path = Path(cfg.paths.global_video)
    if global_video_path.exists():
        Log.info(f"[Render Global] Video already exists at {global_video_path}")
        return

    debug_cam = False
    pred = torch.load(cfg.paths.hmr4d_results)
    smplx = make_smplx("supermotion").cuda()
    smplx2smpl = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt").cuda()
    faces_smpl = make_smplx("smpl").faces
    J_regressor = torch.load("hmr4d/utils/body_model/smpl_neutral_J_regressor.pt").cuda()

    # smpl
    smplx_out = smplx(**to_cuda(pred["smpl_params_global"]))
    pred_ay_verts = torch.stack([torch.matmul(smplx2smpl, v_) for v_ in smplx_out.vertices])

    def move_to_start_point_face_z(verts):
        "XZ to origin, Start from the ground, Face-Z"
        # position
        verts = verts.clone()  # (L, V, 3)
        offset = einsum(J_regressor, verts[0], "j v, v i -> j i")[0]  # (3)
        offset[1] = verts[:, :, [1]].min()
        verts = verts - offset
        # face direction
        T_ay2ayfz = compute_T_ayfz2ay(einsum(J_regressor, verts[[0]], "j v, l v i -> l j i"), inverse=True)
        verts = apply_T_on_points(verts, T_ay2ayfz)
        return verts

    verts_glob = move_to_start_point_face_z(pred_ay_verts)
    joints_glob = einsum(J_regressor, verts_glob, "j v, l v i -> l j i")  # (L, J, 3)
    global_R, global_T, global_lights = get_global_cameras_static(
        verts_glob.cpu(),
        beta=2.0,
        cam_height_degree=20,
        target_center_height=1.0,
    )

    # -- rendering code -- #
    video_path = cfg.video_path
    length, width, height = get_video_lwh(video_path)
    _, _, K = create_camera_sensor(width, height, 24)  # render as 24mm lens

    # renderer
    renderer = Renderer(width, height, device="cuda", faces=faces_smpl, K=K)
    # renderer = Renderer(width, height, device="cuda", faces=faces_smpl, K=K, bin_size=0)

    # -- render mesh -- #
    scale, cx, cz = get_ground_params_from_points(joints_glob[:, 0], verts_glob)
    renderer.set_ground(scale * 1.5, cx, cz)
    color = torch.ones(3).float().cuda() * 0.8

    render_length = length if not debug_cam else 8
    writer = get_writer(global_video_path, fps=30, crf=CRF)
    for i in tqdm(range(render_length), desc=f"Rendering Global"):
        cameras = renderer.create_camera(global_R[i], global_T[i])
        img = renderer.render_with_ground(verts_glob[[i]], color[None], cameras, global_lights)
        writer.write_frame(img)
    writer.close()


def compute_fk_joints(pred):
    """Run SMPL-X forward kinematics on predicted SMPL params to get (L, 22, 3) joints.
    Adds 'joints_incam' and 'joints_global' (cpu tensors) to pred in-place.
    """
    smplx_body = make_smplx("supermotion").cuda()
    with torch.no_grad():
        out_incam = smplx_body(**to_cuda(pred["smpl_params_incam"]))
        out_global = smplx_body(**to_cuda(pred["smpl_params_global"]))
    pred["joints_incam"] = out_incam.joints[:, :22].detach().cpu()
    pred["joints_global"] = out_global.joints[:, :22].detach().cpu()


def run_validate_fp16(cfg, args, person_bbox=None):
    """Run ViTPose + HMR2 in fp16 AND fp32; report diffs. One-time sanity check."""
    Log.info("[Validate-FP16] Running both fp16 and fp32 paths…")
    video_path = cfg.video_path

    # bbx (cached or compute once; doesn't depend on dtype)
    if not Path(cfg.paths.bbx).exists():
        tracker = Tracker()
        bbx_xyxy = tracker.get_one_track(video_path, person_bbox=person_bbox).float()
        bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()
        torch.save({"bbx_xyxy": bbx_xyxy, "bbx_xys": bbx_xys}, cfg.paths.bbx)
        del tracker
    bbx_xys = torch.load(cfg.paths.bbx)["bbx_xys"]

    Log.info("[Validate-FP16]   ViTPose fp32…")
    vp32 = VitPoseExtractor(batch_size=args.vitpose_bs, fp16=False).extract(video_path, bbx_xys).float()
    torch.cuda.empty_cache()
    Log.info("[Validate-FP16]   ViTPose fp16…")
    vp16 = VitPoseExtractor(batch_size=args.vitpose_bs, fp16=True).extract(video_path, bbx_xys).float()
    torch.cuda.empty_cache()

    Log.info("[Validate-FP16]   HMR2 fp32…")
    f32 = Extractor(batch_size=args.hmr2_bs, fp16=False).extract_video_features(video_path, bbx_xys).float()
    torch.cuda.empty_cache()
    Log.info("[Validate-FP16]   HMR2 fp16…")
    f16 = Extractor(batch_size=args.hmr2_bs, fp16=True).extract_video_features(video_path, bbx_xys).float()
    torch.cuda.empty_cache()

    kp_diff = (vp16[..., :2] - vp32[..., :2]).abs().max().item()
    feat_cos = torch.nn.functional.cosine_similarity(f16, f32, dim=-1).min().item()
    nans = bool(torch.isnan(vp16).any() or torch.isnan(f16).any() or torch.isinf(vp16).any() or torch.isinf(f16).any())

    kp_ok = kp_diff < 1.0
    cos_ok = feat_cos > 0.999
    status = "PASS" if (kp_ok and cos_ok and not nans) else "FAIL"
    Log.info(f"[Validate-FP16] {status}  kp_max_abs_diff={kp_diff:.3f}px  feat_cos_min={feat_cos:.5f}  nan_or_inf={nans}")


if __name__ == "__main__":
    cfg, args, person_bbox = parse_args_to_cfg()
    paths = cfg.paths
    Log.info(f"[GPU]: {torch.cuda.get_device_name()}")
    Log.info(f'[GPU]: {torch.cuda.get_device_properties("cuda")}')

    if args.validate_fp16:
        run_validate_fp16(cfg, args, person_bbox=person_bbox)
        raise SystemExit(0)

    # ===== Preprocess and save to disk ===== #
    pp_timings = run_preprocess(
        cfg,
        vitpose_bs=args.vitpose_bs,
        hmr2_bs=args.hmr2_bs,
        person_bbox=person_bbox,
        force_preprocess=args.force_preprocess,
    )
    data = load_data_dict(cfg)

    # ===== Keypoint smoothing (opt-in) ===== #
    if args.smooth_keypoints:
        from hmr4d.utils.preproc.kpt_smooth import smooth_keypoints
        data["kp2d"], stats = smooth_keypoints(
            data["kp2d"],
            low_conf=args.smooth_low_conf,
            median_window=args.smooth_median_window,
            anatomical=not args.no_anatomical,
            anat_scale=args.anat_scale,
        )
        Log.info(
            f"[Smooth-Kpts] anatomical-flagged {stats['n_anatomical']} (frame, joint), "
            f"interpolated {stats['n_interp']} low-conf entries (<{args.smooth_low_conf}), "
            f"then applied window-{args.smooth_median_window} median"
        )
        if Path(paths.hmr4d_results).exists():
            Log.info(
                "[Smooth-Kpts] WARNING: hmr4d_results.pt is cached — smoothing won't take "
                "effect on this run. Delete the .pt or pass --force-preprocess to re-run inference."
            )

    # ===== HMR4D ===== #
    hmr4d_elapsed = 0.0
    if not Path(paths.hmr4d_results).exists():
        Log.info("[HMR4D] Predicting")
        model: DemoPL = hydra.utils.instantiate(cfg.model, _recursive_=False)
        model.load_pretrained_model(cfg.ckpt_path)
        model = model.eval().cuda()
        tic = Log.sync_time()
        pred = model.predict(data, static_cam=cfg.static_cam)
        pred = detach_to_cpu(pred)
        data_time = data["length"] / 30
        hmr4d_elapsed = Log.sync_time() - tic
        Log.info(f"[HMR4D] Elapsed: {hmr4d_elapsed:.2f}s for data-length={data_time:.1f}s")

        # Forward kinematics → 3D joints in cam + global frames
        fk_tic = Log.time()
        compute_fk_joints(pred)
        fk_elapsed = Log.time() - fk_tic
        Log.info(f"[FK] joints_incam{tuple(pred['joints_incam'].shape)} "
                 f"joints_global{tuple(pred['joints_global'].shape)} ({fk_elapsed:.2f}s)")

        torch.save(pred, paths.hmr4d_results)
    else:
        # Cached results — backfill FK joints if missing (older runs).
        cached = torch.load(paths.hmr4d_results)
        if "joints_incam" not in cached or "joints_global" not in cached:
            Log.info("[FK] Backfilling joints into cached hmr4d_results.pt")
            fk_tic = Log.time()
            compute_fk_joints(cached)
            fk_elapsed = Log.time() - fk_tic
            torch.save(cached, paths.hmr4d_results)
        else:
            fk_elapsed = 0.0

    # Per-stage timing summary
    Log.info(
        f"[Timing] yolo={pp_timings.get('yolo', 0):.2f}s  "
        f"vitpose={pp_timings.get('vitpose', 0):.2f}s  "
        f"hmr2={pp_timings.get('hmr2', 0):.2f}s  "
        f"hmr4d={hmr4d_elapsed:.2f}s  fk={fk_elapsed:.2f}s"
    )

    # ===== Render (opt-in) ===== #
    if args.render:
        render_incam(cfg)
        render_global(cfg)
        if not Path(paths.incam_global_horiz_video).exists():
            Log.info("[Merge Videos]")
            merge_videos_horizontal([paths.incam_video, paths.global_video], paths.incam_global_horiz_video)
