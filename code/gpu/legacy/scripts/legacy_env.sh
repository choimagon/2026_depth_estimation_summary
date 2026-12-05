#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
"$HOME/miniconda3/envs/qr_mujoco/bin/python" -m venv --system-site-packages legacy-env
legacy-env/bin/python -m pip install --timeout 120 'numpy<2' 'opencv-python-headless==4.11.0.86' 'tensorflow[and-cuda]==2.16.2'
tf_libs="$(find legacy-env/lib/python3.11/site-packages/nvidia -type d -name lib -printf '%p:' | sed 's/:$//')"
LD_LIBRARY_PATH="$tf_libs" legacy-env/bin/python - <<'PY'
import tensorflow as tf
devices = tf.config.list_physical_devices('GPU')
if not devices:
    raise SystemExit('TensorFlow CUDA device enumeration failed')
print(devices)
with tf.device('/GPU:0'):
    op = tf.linalg.matmul(tf.ones([32,32]), tf.ones([32,32]))
    assert 'GPU:0' in op.device
    print(op.device, op.numpy()[0,0])
PY
touch legacy-env/.cuda-verified
