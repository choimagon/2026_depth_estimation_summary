#!/bin/bash
set -u
cd "$(dirname "$0")/.."
clone() { test -d "models/$1/.git" || git clone --depth 1 "$2" "models/$1"; }
clone DAV2 https://github.com/DepthAnything/Depth-Anything-V2.git &
clone DA3 https://github.com/ByteDance-Seed/Depth-Anything-3.git &
clone MoGe https://github.com/microsoft/MoGe.git &
clone Metric3D https://github.com/YvanYin/Metric3D.git &
clone UniDepth https://github.com/lpiccinelli-eth/UniDepth.git &
clone omnidata https://github.com/EPFL-VILAB/omnidata.git &
clone MiDaS https://github.com/isl-org/MiDaS.git &
clone ZoeDepth https://github.com/isl-org/ZoeDepth.git &
clone DepthPro https://github.com/apple/ml-depth-pro.git &
clone AdaBins https://github.com/shariqfarooq123/AdaBins.git &
clone Laina https://github.com/irolaina/FCRN-DepthPrediction.git &
clone DeepFactors https://github.com/jczarnowski/DeepFactors.git &
clone DPT https://github.com/isl-org/DPT.git &
clone VideoDepthAnything https://github.com/DepthAnything/Video-Depth-Anything.git &
wait
for repo in models/*; do git -C "$repo" log -1 --format='%H %s'; done
