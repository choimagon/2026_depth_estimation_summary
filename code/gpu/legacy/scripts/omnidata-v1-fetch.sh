#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
dest=checkpoints/omnidata_dpt_depth_v1.ckpt
url=https://huggingface.co/Shumin001/omnidata_depth/resolve/181d590/omnidata_dpt_depth_v1.ckpt
curl -fLsS --retry 4 -C - -o "$dest.mirror.part" "$url"
printf '%s  %s\n' 2d0a2a4507ff1ca74eab809dd2d32b2d "$dest.mirror.part" | md5sum -c
sha256sum "$dest.mirror.part"
if [ ! -f "$dest" ]; then mv "$dest.mirror.part" "$dest"; fi
