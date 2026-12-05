#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
zip=checkpoints/NYU_FCRN-checkpoint.zip
source=https://storage.openvinotoolkit.org/repositories/open_model_zoo/public/2022.1/fcrn-dp-nyu-depth-v2-tf/NYU_FCRN-checkpoint.zip
curl -fLsS --retry 4 -C - -o "$zip.part" "$source"
printf '%s  %s\n' a7e281b3c8ed500f6d3d759febbb3c5a72ae66a8b432ca4e68b45d4defed0f9ca1f3606cbc34a136203283b9a5370122 "$zip.part" | sha384sum -c
mv "$zip.part" "$zip"
unzip -t "$zip"
mkdir -p checkpoints/Laina-NYU
unzip -o "$zip" -d checkpoints/Laina-NYU
