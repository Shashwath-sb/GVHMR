# -*- coding: utf-8 -*-
"""GVHMR — cricket-pipeline Colab demo.

Trimmed from the upstream notebook for the cricket-shot use case:
  - No DPVO install / checkpoint (we always run static-cam).
  - No rendering (output is hmr4d_results.pt — SMPL params + FK 3D joints).
  - Single static-cam invocation; no display_video helper.

Original upstream: https://colab.research.google.com/drive/1N9WSchizHv2bfQqkE9Wuiegw_OT7mtGj

Project: https://zju3dv.github.io/gvhmr — SIGGRAPH Asia 2024.
"""

# Verify GPU access (Colab: Runtime → Change runtime type → GPU).
!nvidia-smi

"""### Environment ~ 5 min (no DPVO build)"""

from pathlib import Path

# Clone the repo (recursive: pulls third-party submodules; only needed for moving-cam SLAM, kept for parity).
!git clone https://github.com/zju3dv/GVHMR --recursive
proj_root = str(Path('GVHMR').absolute())

# Hard requirements: Python 3.10 + CUDA 12.1 + PyTorch 2.3.0+cu121.
# %cd {proj_root}
# %pip install -r requirements.txt
# %pip install -e .

"""### Checkpoints ~ 1 min"""

# %cd {proj_root}
!mkdir -p inputs outputs

# One-shot checkpoint download (excludes DPVO).
!bash tools/install/download_checkpoints.sh

"""## Run Demo

Static camera is the default. Pass `--moving-cam` to run visual odometry. Rendering is off
by default; pass `--render` to also produce overlay videos.

```shell
python tools/demo/demo.py --video=docs/example_video/tennis.mp4
python tools/demo/demo_folder.py -f inputs/demo/folder_in -d outputs/demo/folder_out
```
"""

"""### Demo Tennis"""

video_fn = f'{proj_root}/docs/example_video/tennis.mp4'
!python {proj_root}/tools/demo/demo.py --video={video_fn}

# Output: outputs/demo/tennis/hmr4d_results.pt — SMPL params + (L, 22, 3) joints.
print(f"Output: {proj_root}/outputs/demo/tennis/hmr4d_results.pt")

"""### Custom Demo

1. Upload your video on Google Drive and set accessibility to "Anyone with link (Viewer)".
2. Copy the share link; the ID is between `/file/d/` and `/view`.
3. Call `demo_google_drive_video(url, ...)` below.
"""

# %cd {proj_root}
!mkdir -p inputs/demo

def demo_google_drive_video(url: str, moving_camera: bool = False, render: bool = False):
    """URL like https://drive.google.com/file/d/<ID>/view?usp=drive_link"""
    print(f'[1/2] 📥 Downloading video…')
    gdid = url.split('/')[5]
    video_name = f'custom_{gdid}'
    download_url = f'\'https://drive.google.com/uc?id={gdid}&export=download&confirm=t\''
    !gdown {download_url} -O inputs/demo/{video_name}.mp4

    print(f'[2/2] 💃 Running GVHMR…')
    flags = []
    if moving_camera:
        flags.append('--moving-cam')
    if render:
        flags.append('--render')
    flags = ' '.join(flags)
    !python {proj_root}/tools/demo/demo.py --video=inputs/demo/{video_name}.mp4 {flags}

    out = f'outputs/demo/{video_name}/hmr4d_results.pt'
    print(f'Output: {out}')
    return out

demo_google_drive_video(url='https://drive.google.com/file/d/1KkTsoAuj9yq5JCJ-qg4_MnNBn56wR47F/view?usp=drive_link')
