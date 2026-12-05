#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
dest=wheels/opencv_python_headless-4.12.0.88-cp37-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
url=https://files.pythonhosted.org/packages/89/53/e19c21e0c4eb1275c3e2c97b081103b6dfb3938172264d283a519bf728b9/${dest#*/}
mkdir -p wheels/ranges
size=54023419
chunk=4501952
for i in $(seq 0 11); do
    start=$((i * chunk))
    end=$((start + chunk - 1))
    if (( end >= size )); then end=$((size - 1)); fi
    printf -v part 'wheels/ranges/opencv.%02d' "$i"
    (
        curl -4 -fsSL --retry 3 -r "$start-$end" "$url" -o "$part"
        test "$(stat -c %s "$part")" -eq "$((end - start + 1))"
    ) &
done
wait
cat wheels/ranges/opencv.* > "$dest.part"
printf '%s  %s\n' 236c8df54a90f4d02076e6f9c1cc763d794542e886c576a6fee46ec8ff75a7a9 "$dest.part" | sha256sum -c
mv "$dest.part" "$dest"
gpu-env/bin/python -m pip install --no-deps "$dest"
