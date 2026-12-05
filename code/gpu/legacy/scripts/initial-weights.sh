#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
get() {
  if [ ! -s "checkpoints/$1" ]; then
    curl -fLsS --retry 4 --connect-timeout 20 -C - -o "checkpoints/$1.part" "$2"
    mv "checkpoints/$1.part" "checkpoints/$1"
  fi
}
for variant in vits vitb vitl; do
  case "$variant" in vits) size=Small;; vitb) size=Base;; vitl) size=Large;; esac
  get "depth_anything_v2_${variant}.pth" "https://huggingface.co/depth-anything/Depth-Anything-V2-$size/resolve/main/depth_anything_v2_${variant}.pth" &
  for domain in hypersim vkitti; do
    case "$domain" in hypersim) tag=Hypersim;; vkitti) tag=VKITTI;; esac
    get "depth_anything_v2_metric_${domain}_${variant}.pth" "https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-$tag-$size/resolve/main/depth_anything_v2_metric_${domain}_${variant}.pth" &
  done
  wait
done
sha256sum checkpoints/depth_anything_v2_*.pth > checkpoints/DAV2.sha256
