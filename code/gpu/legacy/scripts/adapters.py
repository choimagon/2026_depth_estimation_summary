"""Model-specific official inference paths. Each process loads one checkpoint."""
from pathlib import Path
import os
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device('cuda:0')

def repo(name):
    directory = ROOT / 'models' / name
    sys.path.insert(0, str(directory))
    return directory

def weights(filename):
    return ROOT / 'checkpoints' / filename

def precision():
    return torch.float16 if os.environ.get('DEPTH_FP16') == '1' else torch.float32

def dav2(variant, domain=None):
    base = repo('DAV2-inference')
    if domain:
        sys.path.insert(0, str(base / 'metric_depth'))
    from depth_anything_v2.dpt import DepthAnythingV2

    args = {
        'vits': (64, [48, 96, 192, 384]),
        'vitb': (128, [96, 192, 384, 768]),
        'vitl': (256, [256, 512, 1024, 1024]),
        'vitg': (384, [1536, 1536, 1536, 1536]),
    }
    channels, stages = args[variant]
    kwargs = dict(encoder=variant, features=channels, out_channels=stages)
    label = variant
    if domain:
        kwargs['max_depth'] = 20 if domain == 'hypersim' else 80
        label = f'metric_{domain}_{variant}'
    path = weights(f'depth_anything_v2_{label}.pth')
    model = DepthAnythingV2(**kwargs)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    model = model.to(DEVICE).eval()
    size = int(os.environ.get('DEPTH_INPUT_SIZE', 518))
    def infer(rgb, camera):
        requested = size
        if os.environ.get('DEPTH_SIZE_REFERENCE') == 'longest':
            requested = max(98, round(size * min(rgb.shape[:2]) / max(rgb.shape[:2]) / 14) * 14)
        with torch.autocast('cuda', enabled=precision() == torch.float16):
            return model.infer_image(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), input_size=requested)
    return infer

def midas(variant, filename=None):
    repo('MiDaS')
    sys.path.insert(0, str(ROOT / 'vendor/timm0612'))
    from midas.model_loader import load_model
    from midas.model_loader import default_models
    path = weights(filename or Path(default_models[variant]).name)
    height = int(os.environ['DEPTH_INPUT_SIZE']) if 'DEPTH_INPUT_SIZE' in os.environ else None
    model, transform, _, _ = load_model(DEVICE, str(path), variant, False, height, False)
    model.eval()
    def infer(rgb, camera):
        image = transform({'image': rgb.astype(np.float32) / 255})['image']
        tensor = torch.from_numpy(image).to(DEVICE).unsqueeze(0)
        with torch.autocast('cuda', enabled=precision() == torch.float16):
            pred = model(tensor)
        return torch.nn.functional.interpolate(
            pred.float().unsqueeze(1), rgb.shape[:2], mode='bicubic', align_corners=False
        )[0, 0]
    return infer

def hf_depth(checkpoint, flip=False):
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    processor = AutoImageProcessor.from_pretrained(str(weights(checkpoint)), use_fast=False)
    model = AutoModelForDepthEstimation.from_pretrained(str(weights(checkpoint)))
    model.to(DEVICE).eval()
    def infer(rgb, camera):
        batch = processor(images=rgb, return_tensors='pt').to(DEVICE)
        with torch.autocast('cuda', enabled=precision() == torch.float16):
            outputs = model(**batch)
            kwargs = {}
            if flip:
                kwargs['outputs_flipped'] = model(pixel_values=batch.pixel_values.flip(dims=[-1]))
        return processor.post_process_depth_estimation(outputs, source_sizes=[rgb.shape[:2]], **kwargs)[0]['predicted_depth']
    return infer

def moge(version, checkpoint):
    repo('MoGe')
    if version == 'v2':
        from moge.model.v2 import MoGeModel
    else:
        from moge.model.v1 import MoGeModel
    model = MoGeModel.from_pretrained(weights(checkpoint)).to(DEVICE).eval()
    def infer(rgb, camera):
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(device=DEVICE, dtype=torch.float32) / 255
        args = dict(apply_mask=False, resolution_level=int(os.environ.get('MOGE_RESOLUTION_LEVEL', 9)))
        if 'MOGE_NUM_TOKENS' in os.environ:
            args['num_tokens'] = int(os.environ['MOGE_NUM_TOKENS'])
        args['use_fp16'] = precision() == torch.float16
        return model.infer(tensor, **args)['depth']
    return infer

def unidepth(version, checkpoint, calibrated=False):
    repo('UniDepth')
    sys.path.insert(0, str(ROOT / 'vendor/unidepth-deps'))
    if version in {'v1', 'v2old'}:
        os.environ['XFORMERS_FORCE_DISABLE_TRITON'] = '1'
        repo('xformers-nystrom')
    from unidepth.models import UniDepthV1, UniDepthV2, UniDepthV2old
    if os.environ.get('UNIDEPTH_USE_TORCH_SDPA') == '1':
        from unidepth.models.backbones.metadinov2 import attention
        # The author provides native SDPA for a single dense RGB tensor.
        attention.XFORMERS_AVAILABLE = False
    cls = {'v1': UniDepthV1, 'v2': UniDepthV2, 'v2old': UniDepthV2old}[version]
    model = cls.from_pretrained(str(weights(checkpoint))).to(DEVICE).eval()
    if 'UNIDEPTH_RESOLUTION_LEVEL' in os.environ:
        model.resolution_level = int(os.environ['UNIDEPTH_RESOLUTION_LEVEL'])
    def infer(rgb, camera):
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(DEVICE)
        intrinsics = torch.as_tensor(camera, dtype=torch.float32, device=DEVICE) if calibrated else None
        with torch.autocast('cuda', enabled=precision() == torch.float16):
            return model.infer(tensor, intrinsics)['depth']
    return infer

def depth_pro(calibrated=False):
    directory = repo('DepthPro')
    sys.path.insert(0, str(directory / 'src'))
    from depth_pro import create_model_and_transforms, depth_pro
    from PIL import Image
    from dataclasses import replace
    config = replace(depth_pro.DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=str(weights('depth_pro.pt')))
    model, transform = create_model_and_transforms(config=config, device=DEVICE, precision=precision())
    model.eval()
    patch_batch = int(os.environ.get('DEPTH_PATCH_BATCH', 0))
    if patch_batch:
        encoder = model.encoder
        original_forward = encoder.patch_encoder.forward

        def forward_patches(patches):
            outputs, hook0, hook1 = [], [], []
            for group in patches.split(patch_batch):
                outputs.append(original_forward(group))
                hook0.append(encoder.backbone_highres_hook0)
                hook1.append(encoder.backbone_highres_hook1)
            encoder.backbone_highres_hook0 = torch.cat(hook0)
            encoder.backbone_highres_hook1 = torch.cat(hook1)
            return torch.cat(outputs)

        encoder.patch_encoder.forward = forward_patches

    def infer(rgb, camera):
        focal = torch.as_tensor(camera[0, 0], device=DEVICE) if calibrated else None
        return model.infer(transform(Image.fromarray(rgb)), f_px=focal)['depth']
    return infer

def create(entry):
    return globals()[entry['adapter']](*entry['args'])

def metric3d(model_name, checkpoint, version):
    directory = repo('Metric3D')
    model = torch.hub.load(str(directory), model_name, source='local', pretrain=False)
    state = torch.load(weights(checkpoint), map_location='cpu', weights_only=False)['model_state_dict']
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print('Metric3D keys', 'missing', missing, 'unexpected', unexpected)
        omitted_norm = set()
        if getattr(model.depth_model.encoder, 'multi_output', False):
            # The multilevel depth path returns feature tensors before the final norm.
            omitted_norm = {'depth_model.encoder.norm.weight', 'depth_model.encoder.norm.bias'}
        if any(name in missing and not name.endswith('.mask_token') and name not in omitted_norm
               for name, _ in model.named_parameters()):
            raise ValueError('Metric3D checkpoint omitted learned parameters')
    storage = precision() if sum(p.numel() for p in model.parameters()) > 900_000_000 else torch.float32
    model = model.to(DEVICE, dtype=storage).eval()
    if 'DEPTH_INPUT_SIZE' in os.environ:
        height, width = map(int, os.environ['DEPTH_INPUT_SIZE'].split('x'))
    else:
        height, width = (616, 1064) if version == 'v2' else (544, 1216)
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    def infer(rgb, camera):
        h, w = rgb.shape[:2]
        scale = min(height / h, width / w)
        resized_h, resized_w = int(h * scale), int(w * scale)
        image = cv2.resize(rgb, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        y, x = (height - resized_h) // 2, (width - resized_w) // 2
        padded = np.zeros((height, width, 3), dtype=np.float32)
        padded[y:y + resized_h, x:x + resized_w] = (image - mean) / std
        tensor = torch.from_numpy(padded).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
        with torch.autocast('cuda', enabled=precision() == torch.float16):
            depth, _, _ = model.inference({'input': tensor})
        depth = depth.squeeze()[y:y + resized_h, x:x + resized_w].float()
        depth = torch.nn.functional.interpolate(depth[None, None], (h, w), mode='bilinear', align_corners=False)[0, 0]
        return (depth * (float(camera[0, 0]) * scale / 1000.)).clamp(0, 300)
    return infer

def da3(checkpoint, canonical_metric):
    import json
    directory = repo('DA3')
    sys.path.insert(0, str(directory / 'src'))
    from depth_anything_3.cfg import create_object
    from depth_anything_3.utils.io.input_processor import InputProcessor
    from omegaconf import OmegaConf
    from safetensors.torch import load_file

    checkpoint_dir = weights(checkpoint)
    config = json.loads((checkpoint_dir / 'config.json').read_text())['config']
    model = create_object(OmegaConf.create(config))
    state = load_file(checkpoint_dir / 'model.safetensors')
    missing, unexpected = model.load_state_dict(
        {key.removeprefix('model.'): value for key, value in state.items()}, strict=False
    )
    del state
    # Several published checkpoints omit per-level auxiliary ray projections.
    # Depth is read from the primary head and the ray camera branch is disabled.
    if unexpected or any('output_conv2_aux' not in key for key in missing):
        raise ValueError(f'DA3 checkpoint mismatch: missing {missing}, unexpected {unexpected}')
    if missing:
        print('DA3 ignored auxiliary ray weights', missing)
    storage = precision() if sum(p.numel() for p in model.parameters()) > 900_000_000 else torch.float32
    model.to(DEVICE, dtype=storage).eval()
    processor = InputProcessor()
    size = int(os.environ.get('DEPTH_INPUT_SIZE', 504))
    def infer(rgb, camera):
        image, _, intrinsics = processor([rgb], intrinsics=camera[None] if canonical_metric else None,
                                         process_res=size, sequential=True)
        inputs = image[None].to(DEVICE)
        with torch.autocast('cuda', enabled=precision() == torch.float16):
            output = model(inputs, None, None, [], False, False, 'saddle_balanced')
        depth = output['depth'][0, 0]
        if canonical_metric:
            depth = depth * ((float(intrinsics[0, 0, 0]) + float(intrinsics[0, 1, 1])) / 600.)
        return depth
    return infer


def omnidata(version):
    directory = repo('omnidata-inference') / 'omnidata_tools/torch'
    sys.path.insert(0, str(ROOT / 'vendor/timm045'))
    sys.path.insert(0, str(directory))
    from modules.midas.dpt_depth import DPTDepthModel
    import torchvision.transforms as transforms

    # Both released Zenodo checkpoints contain 12 ViT-B blocks and a ResNet stem.
    model = DPTDepthModel(backbone='vitb_rn50_384', num_channels=1)
    checkpoint = torch.load(weights(f'omnidata_dpt_depth_{version}.ckpt'), map_location='cpu', weights_only=False)
    state = checkpoint.get('state_dict', checkpoint)
    state = {key.removeprefix('model.'): value for key, value in state.items()}
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    to_tensor = transforms.ToTensor()
    def infer(rgb, camera):
        image = cv2.resize(rgb, (384, 384), interpolation=cv2.INTER_CUBIC)
        tensor = (to_tensor(image).to(DEVICE) * 2 - 1)[None]
        with torch.autocast('cuda', enabled=precision() == torch.float16):
            return model(tensor).clamp(0, 1)
    return infer

def dpt_metric(domain):
    repo('DPT')
    sys.path.insert(0, str(ROOT / 'vendor/timm045'))
    from dpt.models import DPTDepthModel
    from dpt.transforms import Resize, NormalizeImage, PrepareForNet
    from torchvision.transforms import Compose

    filename, scale, shift, (h, w) = {
        'nyu': ('dpt_hybrid_nyu-2ce69ec7.pt', 0.000305, 0.1378, (480, 640)),
        'kitti': ('dpt_hybrid_kitti-cb926ef4.pt', 0.00006016, 0.00579, (352, 1216)),
    }[domain]
    model = DPTDepthModel(path=str(weights(filename)), scale=scale, shift=shift, invert=True,
                          backbone='vitb_rn50_384', non_negative=True, enable_attention_hooks=False)
    model.to(DEVICE).eval()
    transform = Compose([Resize(w, h, resize_target=None, keep_aspect_ratio=True, ensure_multiple_of=32,
                                resize_method='minimal', image_interpolation_method=cv2.INTER_CUBIC),
                         NormalizeImage(mean=[0.5] * 3, std=[0.5] * 3), PrepareForNet()])
    def infer(rgb, camera):
        image = transform({'image': rgb.astype(np.float32) / 255})['image']
        with torch.autocast('cuda', enabled=precision() == torch.float16):
            return model(torch.from_numpy(image).to(DEVICE)[None])
    return infer

def video_depth(variant, metric):
    repo('VideoDepthAnything')
    from video_depth_anything.video_depth import VideoDepthAnything
    from video_depth_anything.util.transform import Resize, NormalizeImage, PrepareForNet
    from torchvision.transforms import Compose
    channels, features = {
        'vits': ([48, 96, 192, 384], 64), 'vitb': ([96, 192, 384, 768], 128),
        'vitl': ([256, 512, 1024, 1024], 256),
    }[variant]
    model = VideoDepthAnything(encoder=variant, features=features, out_channels=channels, metric=metric)
    filename = f'{"metric_" if metric else ""}video_depth_anything_{variant}.pth'
    model.load_state_dict(torch.load(weights(filename), map_location='cpu', weights_only=True))
    model.to(DEVICE).eval()
    size = int(os.environ.get('DEPTH_INPUT_SIZE', 518))
    def infer(rgb, camera):
        ratio = max(rgb.shape[:2]) / min(rgb.shape[:2])
        adjusted = round(size * min(1., 1.777 / ratio) / 14) * 14
        transform = Compose([
            Resize(adjusted, adjusted, resize_target=False, keep_aspect_ratio=True, ensure_multiple_of=14,
                   resize_method='lower_bound', image_interpolation_method=cv2.INTER_CUBIC),
            NormalizeImage(mean=[.485, .456, .406], std=[.229, .224, .225]), PrepareForNet()])
        image = transform({'image': rgb.astype(np.float32) / 255})['image']
        with torch.autocast('cuda', enabled=precision() == torch.float16):
            return model(torch.from_numpy(image).to(DEVICE)[None, None])
    return infer

def vggt():
    repo('VGGT')
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    from vggt.models.vggt import VGGT

    model = VGGT()
    model.load_state_dict(torch.load(weights('vggt-1b.pt'), map_location='cpu', weights_only=True))
    model.eval()
    model.aggregator.to(device=DEVICE, dtype=precision())
    model.depth_head.to(device=DEVICE, dtype=torch.float32)
    size = int(os.environ.get('DEPTH_INPUT_SIZE', 518))
    def infer(rgb, camera):
        h, w = rgb.shape[:2]
        scale = size / max(h, w)
        scaled_h, scaled_w = (max(14, round(length * scale / 14) * 14) for length in (h, w))
        image = Image.fromarray(rgb).resize((scaled_w, scaled_h), Image.Resampling.BICUBIC)
        tensor = to_tensor(image).to(device=DEVICE)[None, None]
        with torch.autocast('cuda', enabled=precision() == torch.float16):
            tokens, patch_start = model.aggregator(tensor)
        for layer in model.depth_head.intermediate_layer_idx:
            tokens[layer] = tokens[layer].float()
        depth, _ = model.depth_head(tokens, tensor, patch_start)
        return depth[0, 0, :, :, 0]
    return infer

def adabins(domain):
    repo('AdaBins')
    from models import UnetAdaptiveBins
    from model_io import load_checkpoint
    import torch.nn as nn

    encoder_dir = ROOT / 'models/gen-efficientnet'
    encoder = torch.hub.load(str(encoder_dir), 'tf_efficientnet_b5_ap', source='local', pretrained=False)
    encoder.global_pool = nn.Identity()
    encoder.classifier = nn.Identity()
    max_depth = 10 if domain == 'nyu' else 80
    model = UnetAdaptiveBins(encoder, n_bins=256, min_val=0.001, max_val=max_depth)
    model, _, _ = load_checkpoint(weights(f'AdaBins_{domain}.pt'), model)
    model.to(DEVICE).eval()
    mean = torch.tensor([.485, .456, .406], device=DEVICE)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=DEVICE)[None, :, None, None]
    width = int(os.environ.get('DEPTH_INPUT_SIZE', 640))
    minimum_height = int(os.environ.get('DEPTH_ADABINS_MIN_HEIGHT', 224))
    def infer(rgb, camera):
        height = min(width * 3 // 4, max(minimum_height, round(rgb.shape[0] * width / rgb.shape[1])))
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
        image = torch.from_numpy(rgb).permute(2, 0, 1).to(DEVICE, torch.float32)[None] / 255
        tensor = (image - mean) / std
        with torch.autocast('cuda', enabled=precision() == torch.float16):
            original = model(tensor)[-1].float().clamp(.001, max_depth)
            flipped = model(tensor.flip([-1]))[-1].float().clamp(.001, max_depth)
        return (original + flipped.flip([-1])) / 2
    return infer

def mast3r():
    directory = repo('MASt3R')
    sys.path.insert(0, str(directory / 'dust3r'))
    from mast3r.model import AsymmetricMASt3R
    from torchvision.transforms.functional import to_tensor
    from PIL import Image

    path = weights('MASt3R_metric.pth')
    if not path.exists():
        path = weights('naver--MASt3R-metric')
    model = AsymmetricMASt3R.from_pretrained(str(path))
    model = model.to(DEVICE).eval()
    allowed = [(512, 384), (512, 336), (512, 288), (512, 256), (512, 160)]
    def infer(rgb, camera):
        h, w = rgb.shape[:2]
        image_w, image_h = min(allowed, key=lambda pair: abs(pair[0] / pair[1] - w / h))
        image = Image.fromarray(rgb).resize((image_w, image_h), Image.Resampling.BICUBIC)
        tensor = (to_tensor(image).to(DEVICE) * 2 - 1)[None]
        view = dict(img=tensor, true_shape=np.int32([[image_h, image_w]]), idx=0, instance='0')
        with torch.autocast('cuda', enabled=precision() == torch.float16):
            prediction, _ = model(view, dict(view, idx=1, instance='1'))
        return prediction['pts3d'][0, ..., 2]
    return infer

def deepfactors(predict_code=False):
    import json
    import tensorflow as tf

    tf.compat.v1.disable_eager_execution()
    devices = tf.config.list_physical_devices('GPU')
    if not devices:
        raise RuntimeError('TensorFlow did not expose the CUDA GPU')
    tf.config.experimental.set_memory_growth(devices[0], True)
    config = next(weights('DeepFactors').rglob('scannet256_32.cfg'))
    params = json.loads(config.read_text())
    frozen = next(weights('DeepFactors').rglob('scannet256_32_frozen.pb'))
    frozen_graph = tf.compat.v1.GraphDef()
    frozen_graph.ParseFromString(frozen.read_bytes())
    for node in frozen_graph.node:
        node.device = ''
    graph = tf.Graph()
    with graph.as_default(), tf.device('/GPU:0'):
        tf.import_graph_def(frozen_graph, name='')
    session_cfg = tf.compat.v1.ConfigProto(allow_soft_placement=True)
    session_cfg.gpu_options.allow_growth = True
    session = tf.compat.v1.Session(graph=graph, config=session_cfg)
    def tensor(name):
        return graph.get_tensor_by_name(name if ':' in name else name + ':0')
    image_node = tensor(params['input_names']['image'])
    code_node = tensor(params['input_names']['code'])
    depth_node = tensor(params['output_names']['depth_est'][0])
    code_node_output = tensor(params['output_names']['code_pred'][0]) if predict_code else None
    zero_code = np.zeros((1, params['code_size']), dtype=np.float32)
    verified = False
    def infer(rgb, camera):
        nonlocal verified
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        image = cv2.resize(image, (params['input_width'], params['input_height']))[None, ..., None]
        code = session.run(code_node_output, {image_node: image}) if predict_code else zero_code
        trace = tf.compat.v1.RunMetadata()
        options = None if verified else tf.compat.v1.RunOptions(trace_level=tf.compat.v1.RunOptions.FULL_TRACE)
        prox = session.run(depth_node, {image_node: image, code_node: code}, options=options, run_metadata=trace)
        if not verified:
            gpu_ops = [node.node_name for item in trace.step_stats.dev_stats if 'GPU:0' in item.device
                       for node in item.node_stats]
            if not any('conv' in name.lower() for name in gpu_ops):
                raise RuntimeError('No CUDA convolution in DeepFactors trace')
            print('TensorFlow GPU operations', len(gpu_ops))
            verified = True
        with np.errstate(divide='ignore', invalid='ignore'):
            return params['avg_dpt'] * (1 / prox - 1)
    return infer

def dav1(checkpoint):
    directory = repo('DAV1-inference')
    os.chdir(directory)
    from depth_anything.dpt import DepthAnything
    from depth_anything.util.transform import Resize, NormalizeImage, PrepareForNet
    from torchvision.transforms import Compose

    import json
    checkpoint_dir = weights(checkpoint)
    configuration = json.loads((checkpoint_dir / 'config.json').read_text())
    model = DepthAnything(configuration.get('config', configuration))
    model.load_state_dict(torch.load(checkpoint_dir / 'pytorch_model.bin', map_location='cpu', weights_only=True))
    model.to(DEVICE).eval()
    size = int(os.environ.get('DEPTH_INPUT_SIZE', 518))
    transform = Compose([Resize(size, size, resize_target=False, keep_aspect_ratio=True, ensure_multiple_of=14,
                                resize_method='lower_bound', image_interpolation_method=cv2.INTER_CUBIC),
                         NormalizeImage(mean=[.485, .456, .406], std=[.229, .224, .225]), PrepareForNet()])
    def infer(rgb, camera):
        image = transform({'image': rgb.astype(np.float32) / 255})['image']
        with torch.autocast('cuda', enabled=precision() == torch.float16):
            return model(torch.from_numpy(image).to(DEVICE)[None])
    return infer

def dav1_metric(domain):
    directory = repo('DAV1-inference') / 'metric_depth'
    os.chdir(directory)
    sys.path.insert(0, str(directory))
    from zoedepth.models.builder import build_model
    from zoedepth.utils.config import get_config

    initializer = directory / 'checkpoints/depth_anything_vitl14.pth'
    initializer.parent.mkdir(exist_ok=True)
    if not initializer.exists():
        initializer.symlink_to(weights('depth_anything_vitl14.pth'))
    context = 'nyu' if domain == 'indoor' else 'kitti'
    resource = f'local::{weights("depth_anything_metric_depth_"+domain+".pt")}'
    config = get_config('zoedepth', 'eval', context, pretrained_resource=resource)
    model = build_model(config).to(DEVICE).eval()
    def infer(rgb, camera):
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(DEVICE, torch.float32)[None] / 255
        with torch.autocast('cuda', enabled=precision() == torch.float16):
            return model.infer(tensor, with_flip_aug=True)
    return infer

def laina(domain):
    if domain == 'Make3D':
        from laina_matconvnet import load_make3d
        return load_make3d(weights('Laina-Make3D/Make3D_ResNet-UpProj.mat'), DEVICE)

    import tensorflow as tf
    from PIL import Image

    tf.compat.v1.disable_eager_execution()
    devices = tf.config.list_physical_devices('GPU')
    if not devices:
        raise RuntimeError('TensorFlow did not expose the CUDA GPU')
    tf.config.experimental.set_memory_growth(devices[0], True)
    model = next(weights('Laina-NYU').rglob('*.meta'))
    graph = tf.Graph()
    with graph.as_default():
        saver = tf.compat.v1.train.import_meta_graph(str(model), clear_devices=True)
    config = tf.compat.v1.ConfigProto(allow_soft_placement=True)
    config.gpu_options.allow_growth = True
    session = tf.compat.v1.Session(graph=graph, config=config)
    saver.restore(session, str(model.with_suffix('')))
    image_node = graph.get_tensor_by_name('Placeholder:0')
    prediction = graph.get_tensor_by_name('ConvPred/ConvPred:0')
    verified = False
    def infer(rgb, camera):
        nonlocal verified
        image = np.array(Image.fromarray(rgb).resize((304, 228), Image.Resampling.LANCZOS),
                         dtype=np.float32)[None]
        trace = tf.compat.v1.RunMetadata()
        opts = None if verified else tf.compat.v1.RunOptions(trace_level=tf.compat.v1.RunOptions.FULL_TRACE)
        depth = session.run(prediction, {image_node: image}, options=opts, run_metadata=trace)
        if not verified:
            gpu_ops = [node.node_name for item in trace.step_stats.dev_stats if 'GPU:0' in item.device
                       for node in item.node_stats]
            if not any('conv' in name.lower() for name in gpu_ops):
                raise RuntimeError('No CUDA convolution in Laina trace')
            print('TensorFlow GPU operations', len(gpu_ops))
            verified = True
        return depth
    return infer
