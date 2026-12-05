#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision=f69ff3aedf983cb34c490a0afd0d29fdd83f6a1c
root=models/omnidata-inference/omnidata_tools/torch
mkdir -p "$root/modules/midas"
url=https://raw.githubusercontent.com/EPFL-VILAB/omnidata/$revision/omnidata_tools/torch
for file in __init__ base_model blocks dpt_depth midas_net midas_net_custom transforms vit; do
    curl -fLsS --retry 4 "$url/modules/midas/$file.py" -o "$root/modules/midas/$file.py"
done
curl -fLsS --retry 4 "$url/demo.py" -o "$root/demo.py"
printf '%s\n' "$revision" > models/omnidata-inference/revision.txt
