#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
fetch() {
    local name=$1 url=$2
    if [[ ! -d "models/$name/.git" ]]; then
        GIT_TERMINAL_PROMPT=0 GIT_LFS_SKIP_SMUDGE=1 timeout 240 git -c http.version=HTTP/1.1 clone --depth 1 "$url" "models/$name" || return
    fi
    git -C "models/$name" rev-parse HEAD > "provenance/$name.revision"
    printf '%s %s\n' "$name" "$(cat "provenance/$name.revision")"
}
fetch FD-Depth https://github.com/starsleep/FD-Depth.git &
fetch DepthPro2 https://github.com/apple-aiml-research/ml-depth-pro-2.git &
fetch ZipDepth https://github.com/fabiotosi92/ZipDepth.git &
wait
fetch FlexDepth https://github.com/startnew/flexdepth.git &
fetch DepthART https://github.com/xuefeng-cvr/DepthART.git &
fetch DistillAnyDepth https://github.com/Westlake-AGI-Lab/Distill-Any-Depth.git &
fetch Delta https://github.com/GitGud-f/Delta.git &
fetch MGMono https://github.com/PENGFly2022/MGMono.git &
fetch UniK3D https://github.com/lpiccinelli-eth/UniK3D.git &
fetch SailorMoon https://github.com/chen7545/LPCVC2025_SailorMoon_Track3.git &
wait
