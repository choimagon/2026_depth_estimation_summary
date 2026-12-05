#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
state=checkpoints/omnidata_dpt_depth_v2.ckpt
url=https://huggingface.co/clay3d/omnidata/resolve/d6a58f9dbd312d68cba2240befaab51ebccdb948/omnidata_dpt_depth_v2.ckpt
curl -fLsS --retry 4 -C - -o "$state.mirror.part" "$url"
printf '%s  %s\n' 1071266b8bfdb58cdcb490d6fcddedb0 "$state.mirror.part" | md5sum -c
sha256sum "$state.mirror.part"
if [ ! -f "$state" ]; then mv "$state.mirror.part" "$state"; fi
