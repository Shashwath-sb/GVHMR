# Install

## Hard requirements

- **Python 3.10** (no 3.11/3.12 — pytorch3d ships no Linux wheel for either).
- **CUDA 12.1**.
- **PyTorch 2.3.0 + cu121**.

If your system Python is 3.12, use a conda env or container with Python 3.10.

## Environment

```bash
git clone https://github.com/zju3dv/GVHMR --recursive
cd GVHMR

conda create -y -n gvhmr python=3.10
conda activate gvhmr
pip install torch==2.3.0+cu121 torchvision==0.18.0+cu121 \
  --extra-index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .
```

## Checkpoints

```bash
bash tools/install/download_checkpoints.sh
```

This fetches SMPL / SMPLX body models, the GVHMR / HMR2 / ViTPose / YOLO checkpoints (≈5 GB total). DPVO weights are deliberately excluded — the static-cam pipeline doesn't need them.

You may instead manually place the files (signup required for SMPL / SMPLX):

```
inputs/checkpoints/
├── body_models/smplx/SMPLX_NEUTRAL.npz   # https://smpl-x.is.tue.mpg.de/
├── body_models/smpl/SMPL_NEUTRAL.pkl     # https://smpl.is.tue.mpg.de/
├── gvhmr/gvhmr_siga24_release.ckpt
├── hmr2/epoch=10-step=25000.ckpt
├── vitpose/vitpose-h-multi-coco.pth
└── yolo/yolov8x.pt
```

Other pretrained models live at: https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD?usp=drive_link

## Optional — DPVO (not needed for static-cam)

The static-cam pipeline never invokes DPVO. SimpleVO covers any moving-cam fallback without compilation. Skip this section unless you specifically need DPVO.

```bash
cd third-party/DPVO
wget https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip
unzip eigen-3.4.0.zip -d thirdparty && rm -rf eigen-3.4.0.zip
pip install torch-scatter -f "https://data.pyg.org/whl/torch-2.3.0+cu121.html"
pip install numba pypose
export CUDA_HOME=/usr/local/cuda-12.1/
export PATH=$PATH:/usr/local/cuda-12.1/bin/
pip install -e .
```

Then download the DPVO checkpoint:

```bash
aria2c --console-log-level=error -c -x 16 -s 16 -k 1M \
  https://huggingface.co/camenduru/GVHMR/resolve/main/dpvo/dpvo.pth \
  -d inputs/checkpoints/dpvo -o dpvo.pth
```

## Training data (optional)

We provide preprocessed data for training and evaluation. We do not redistribute the original datasets — download them from the original websites (annotation, videos, etc.) under their respective licences.

Preprocessed data: https://drive.google.com/drive/folders/10sEef1V_tULzddFxzCmDUpsIqfv7eP-P?usp=drive_link

```bash
cd inputs
# Train
tar -xzvf AMASS_hmr4d_support.tar.gz
tar -xzvf BEDLAM_hmr4d_support.tar.gz
tar -xzvf H36M_hmr4d_support.tar.gz
# Test
tar -xzvf 3DPW_hmr4d_support.tar.gz
tar -xzvf EMDB_hmr4d_support.tar.gz
tar -xzvf RICH_hmr4d_support.tar.gz
```

Resulting layout:

```
inputs/
├── AMASS/hmr4d_support/
├── BEDLAM/hmr4d_support/
├── H36M/hmr4d_support/
├── 3DPW/hmr4d_support/
├── EMDB/hmr4d_support/
└── RICH/hmr4d_support/
```
