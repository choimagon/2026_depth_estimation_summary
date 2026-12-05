#!/usr/bin/env bash
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
for name in FlexDepth-Nano FlexDepth-Small DepthART-S-relative DepthART-S-indoor DepthART-S-outdoor DepthART-S-mobilenet Distill-Any-Depth-Small Delta UniK3D-S LPCVC-Sailor-Moon; do
    "$PWD/gpu-env/bin/python" -u scripts/load_check.py "$name" > "logs/$name.load-check.log" 2>&1
    printf '%s %s\n' "$name" "$?"
done
