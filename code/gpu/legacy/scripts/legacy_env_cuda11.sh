#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
gpu-env/bin/python -u scripts/fetch_ranges.py scripts/legacy-wheels.json 12
legacy-env/bin/python -m pip install --timeout 120 --find-links wheels wheels/libclang-18.1.1*.whl wheels/numpy-1.26.4*.whl wheels/opencv_python_headless-4.11.0.86*.whl wheels/tensorflow-2.14.1*.whl
legacy-env/bin/python -m pip install --no-deps wheels/nvidia_cudnn_cu11-8.7.0.84*.whl
tf_libs="$(find legacy-env/lib/python3.11/site-packages/nvidia -type d -name lib -printf '%p:' | sed 's/:$//')"
LD_LIBRARY_PATH="$tf_libs:/usr/local/cuda-11.8/lib64" flock results/gpu-worker.lock legacy-env/bin/python - <<'PY'
import tensorflow as tf
devices = tf.config.list_physical_devices('GPU')
assert devices, 'TensorFlow CUDA device enumeration failed'
for device in devices:
    tf.config.experimental.set_memory_growth(device, True)
print(devices)
with tf.device('/GPU:0'):
    op = tf.nn.conv2d(tf.ones([1,32,32,3]), tf.ones([3,3,3,4]), strides=1, padding='SAME')
    assert 'GPU:0' in op.device
    print(op.device, op.numpy()[0,0,0,0])
PY
touch legacy-env/.cuda-verified
