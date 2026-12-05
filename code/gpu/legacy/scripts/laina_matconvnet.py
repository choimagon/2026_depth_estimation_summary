"""Run Laina's original Make3D MatConvNet DAG with PyTorch tensor operators."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat
import torch
from torch.nn import functional as F


@dataclass
class Layer:
    name: str
    inputs: list[str]
    output: str
    operation: object


def as_list(values):
    return np.atleast_1d(values).tolist()


def padding(block):
    return tuple(int(value) for value in np.broadcast_to(block.get('pad', 0), (4,)))


def pair(values):
    return tuple(int(value) for value in np.broadcast_to(values, (2,)))


def combine(a, c, b, d):
    features = torch.stack((a, b, c, d), dim=2).flatten(1, 2)
    return F.pixel_shuffle(features, 2)


def make_layer(raw, params, device):
    layer_kind = raw['type'].rsplit('.', 1)[-1].lower()
    block = raw['block']
    inputs = as_list(raw['inputs'])
    outputs = as_list(raw['outputs'])
    if len(outputs) != 1:
        raise ValueError(f"Expected a single output in {raw['name']}")
    tensors = [np.asarray(params[key]) for key in as_list(raw['params'])]

    def tensor(value):
        return torch.as_tensor(np.ascontiguousarray(value), dtype=torch.float32, device=device)

    if layer_kind == 'conv':
        shape = tuple(int(number) for number in as_list(block['size']))
        kernel = tensor(tensors[0].reshape(shape).transpose(3, 2, 0, 1))
        bias = tensor(tensors[1].reshape(-1)) if len(tensors) == 2 and tensors[1].size else None
        top, bottom, left, right = padding(block)
        stride = pair(block.get('stride', 1))
        dilation = pair(block.get('dilate', 1))

        def operation(x):
            if top == bottom and left == right:
                return F.conv2d(x, kernel, bias, stride, (top, left), dilation, x.shape[1] // kernel.shape[1])
            x = F.pad(x, (left, right, top, bottom))
            return F.conv2d(x, kernel, bias, stride, dilation=dilation, groups=x.shape[1] // kernel.shape[1])

    elif layer_kind == 'batchnorm':
        scale, bias = (tensor(value.reshape(1, -1, 1, 1)) for value in tensors[:2])
        moments = tensors[2].reshape(-1, 2)
        mean = tensor(moments[:, 0].reshape(1, -1, 1, 1))
        std = tensor(moments[:, 1].reshape(1, -1, 1, 1))
        if torch.any(std <= 0):
            raise ValueError(f"Non-positive normalization deviation in {raw['name']}")

        def operation(x):
            return (x - mean) / std * scale + bias

    elif layer_kind == 'pooling':
        kernel = pair(block['poolSize'])
        stride = pair(block.get('stride', 1))
        top, bottom, left, right = padding(block)
        if block.get('method', 'max') != 'max':
            raise ValueError(f"Unexpected pooling method in {raw['name']}")

        def operation(x):
            if top == bottom and left == right and top <= kernel[0] // 2 and left <= kernel[1] // 2:
                return F.max_pool2d(x, kernel, stride, (top, left))
            return F.max_pool2d(F.pad(x, (left, right, top, bottom), value=-torch.inf), kernel, stride)

    elif layer_kind == 'relu':
        slope = float(block.get('leak', 0.0))

        def operation(x):
            return F.leaky_relu(x, slope) if slope else F.relu(x)

    elif layer_kind == 'sum':
        operation = lambda *values: sum(values[1:], values[0])
    elif layer_kind == 'combine':
        operation = combine
    elif layer_kind == 'dropout':
        operation = lambda x: x
    else:
        raise ValueError(f"Unsupported layer {raw['name']} ({raw['type']})")
    return Layer(raw['name'], inputs, outputs[0], operation)


def load_make3d(checkpoint: Path, device: torch.device):
    archive = loadmat(checkpoint, simplify_cells=True)
    model = archive.get('net', archive)
    params = {entry['name']: entry['value'] for entry in model['params']}
    pending = [make_layer(raw, params, device) for raw in model['layers']]
    scheduled = {'data'}
    plan = []
    while pending:
        ready = next((layer for layer in pending if all(key in scheduled for key in layer.inputs)), None)
        if ready is None:
            raise ValueError('Model has a cyclic or unconnected layer')
        plan.append(ready)
        pending.remove(ready)
        scheduled.add(ready.output)
    if 'prediction' not in scheduled:
        raise ValueError('The MatConvNet DAG does not have its published prediction output')
    height, width, channels, batch = map(int, model['meta']['normalization']['imageSize'])
    if channels != 3 or batch != 1:
        raise ValueError('Expected a single-image RGB checkpoint')
    consumers = Counter(name for layer in plan for name in layer.inputs)

    def infer(rgb, camera):
        # DepthMapPrediction.m uses default bicubic resizing for arbitrary RGB.
        image = np.array(Image.fromarray(rgb).resize((width, height), Image.Resampling.BICUBIC))
        values = {'data': torch.from_numpy(image).to(device, dtype=torch.float32).permute(2, 0, 1)[None]}
        remaining = consumers.copy()
        for layer in plan:
            values[layer.output] = layer.operation(*(values[key] for key in layer.inputs))
            for key in layer.inputs:
                remaining[key] -= 1
                if remaining[key] == 0 and key != 'prediction':
                    del values[key]
        return values['prediction']

    print(f'Laina Make3D converted official DAG with {len(plan)} layers and {width}×{height} input', flush=True)
    return infer
