#!/usr/bin/env bash
# Download GVHMR checkpoints needed for the static-cam cricket pipeline (no DPVO).
#
# Usage (from the GVHMR repo root):
#   bash tools/install/download_checkpoints.sh
#
# Requires: aria2c. On Debian/Ubuntu: `sudo apt install -y aria2`.

set -euo pipefail

mkdir -p inputs/checkpoints/body_models/smpl
mkdir -p inputs/checkpoints/body_models/smplx
mkdir -p inputs/checkpoints/gvhmr
mkdir -p inputs/checkpoints/hmr2
mkdir -p inputs/checkpoints/vitpose
mkdir -p inputs/checkpoints/yolo

ARIA="aria2c --console-log-level=error -c -x 16 -s 16 -k 1M"

$ARIA https://huggingface.co/camenduru/SMPLer-X/resolve/main/SMPL_NEUTRAL.pkl \
  -d inputs/checkpoints/body_models/smpl -o SMPL_NEUTRAL.pkl

$ARIA https://huggingface.co/camenduru/SMPLer-X/resolve/main/SMPLX_NEUTRAL.npz \
  -d inputs/checkpoints/body_models/smplx -o SMPLX_NEUTRAL.npz

$ARIA https://huggingface.co/camenduru/GVHMR/resolve/main/gvhmr/gvhmr_siga24_release.ckpt \
  -d inputs/checkpoints/gvhmr -o gvhmr_siga24_release.ckpt

$ARIA "https://huggingface.co/camenduru/GVHMR/resolve/main/hmr2/epoch%3D10-step%3D25000.ckpt" \
  -d inputs/checkpoints/hmr2 -o "epoch=10-step=25000.ckpt"

$ARIA https://huggingface.co/camenduru/GVHMR/resolve/main/vitpose/vitpose-h-multi-coco.pth \
  -d inputs/checkpoints/vitpose -o vitpose-h-multi-coco.pth

$ARIA https://huggingface.co/camenduru/GVHMR/resolve/main/yolo/yolov8x.pt \
  -d inputs/checkpoints/yolo -o yolov8x.pt

echo "[download_checkpoints] All checkpoints fetched into inputs/checkpoints/"
