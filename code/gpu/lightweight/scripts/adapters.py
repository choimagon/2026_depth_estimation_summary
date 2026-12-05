"""Thin CUDA adapters for the authors' single-image inference paths."""
from dataclasses import replace
from pathlib import Path
import os
import sys

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device('cuda:0')


def repo(name, subfolder=''):
    path = ROOT/'models'/name/subfolder
    sys.path.insert(0, str(path))
    return path


def fd_depth(domain):
    sys.path.insert(0, str(ROOT/'vendor/torch-extras'))
    root = repo('FD-Depth')
    from datasets.base_dataset import DataType
    from networks.FDDepth import FDDepth
    from networks.model import modelConfig, ModelComponent
    from networks.FDDecoder import FDDecoder
    import yaml

    file = 'NYUV2.yaml' if domain == 'NYU' else 'KITTI.yaml'
    config = yaml.safe_load((root/'workspace/configs'/file).read_text())
    height, width = config['height'], config['width']
    # The two published encoder resolutions select the same kernel lists.
    # NYU's config is missing from that selector. Keep its original decoder and input size.
    encoder_height, encoder_width = (192, 640) if domain == 'NYU' else (height, width)
    cfg = modelConfig(model_name='FDDepth', device=DEVICE, height=encoder_height, width=encoder_width,
                      origin_height=config['original_height'], origin_width=config['original_width'],
                      min_depth=config['min_depth'], max_depth=config['max_depth'], init_depth=config['init_depth'])
    model = FDDepth(cfg, is_measure=False)
    if domain == 'NYU':
        encoder = model.models[ModelComponent.ENCODER]
        model.models[ModelComponent.DECODER] = FDDecoder(encoder.channels, height, width, config['init_depth'])
        model.config.height, model.config.width = height, width
    weights = root/'workspace/checkpoint'/domain/'FDDepth.pth'
    state = torch.load(weights, map_location='cpu', weights_only=True)
    state = {key: value for key, value in state.items() if not key.endswith(('.total_ops', '.total_params'))}
    model.load_state_dict(state, strict=True)
    model.eval().to(DEVICE)

    def infer(rgb, camera):
        image = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(image).permute(2, 0, 1).to(DEVICE, dtype=torch.float32)[None] / 255
        return model.get_metric_depth(model({DataType.Input:tensor}))
    infer.input_shape = (height, width)
    return infer


def depth_pro_2():
    sys.path.insert(0, str(ROOT/'vendor/torch-extras'))
    repo('DepthPro2', 'src')
    from depth_pro_2.model import INPUT_MULTIPLE, PRESETS, create_model_and_transforms

    preset = replace(PRESETS['depthpro2-s'],
                     checkpoint_uri=str(ROOT/'checkpoints/depthpro2-s-bgcc6f8bg3.pt'),
                     fov_checkpoint_uri=str(ROOT/'checkpoints/depthpro2-fov-ew55zg4kq7.pt'))
    model, transform = create_model_and_transforms(preset, device=DEVICE, precision=torch.float32)

    def infer(rgb, camera):
        infer.input_shape = tuple(side + (-side % INPUT_MULTIPLE) for side in rgb.shape[:2])
        return model.infer(transform(rgb))['depth']
    return infer


def zip_depth():
    repo('ZipDepth')
    from zipdepth.inference.predictor import DepthInference

    weights = ROOT/'models/ZipDepth/checkpoints/zipdepth_base.pth'
    runner = DepthInference(str(weights), device='cuda', use_half=False, input_size=384, warmup_iters=0)

    def infer(rgb, camera):
        infer.input_shape = runner._compute_target_size(*rgb.shape[:2])
        return runner.infer_image(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return infer


def create(entry):
    return globals()[entry['adapter']](*entry.get('args', []))


def flex_depth(size):
    from PIL import Image

    sys.path[:0] = [str(ROOT/'vendor/flex'), str(ROOT/'vendor/torch-extras')]
    root = repo('FlexDepth')
    from inference import load_model, predict
    from options import FlexdepthOptions

    weights = ROOT/'checkpoints/flexdepth/kitti'/f'flex_{size}'
    original_argv = sys.argv
    original_cwd = Path.cwd()
    try:
        sys.argv = ['inference.py', '--load_weights_folder', str(weights),
                    '--encoder_model_type', f'yolo11{size}-seg', '--decoder_model_type', f'flex{size}']
        options = FlexdepthOptions().parse()
        os.chdir(root)
        encoder, decoder, height, width = load_model(options, DEVICE)
    finally:
        sys.argv = original_argv
        os.chdir(original_cwd)

    def infer(rgb, camera):
        image = Image.fromarray(rgb).resize((width, height), Image.Resampling.LANCZOS)
        return predict(encoder, decoder, image, DEVICE)
    infer.input_shape = (height, width)
    return infer


def depth_art(variant):
    import numpy as np
    from torch.nn import functional as F

    sys.path.insert(0, str(ROOT/'vendor/torch-extras'))
    weights = ROOT/'checkpoints/depthart'
    if variant in ('relative', 'mobilenet'):
        repo('DepthART', 'relative')
        from infer_image import MEAN, STD, enable_optimized_scan, load_relative_model

        encoder, short = ('S', 's') if variant == 'relative' else ('MNV4-S', 'mnv4s')
        model, _ = load_relative_model(encoder, str(weights/f'relative/depthart_relative_{short}_448.pth'), DEVICE)
        if variant == 'relative':
            sys.path.insert(0, str(ROOT/'vendor/depthart'))
            if not enable_optimized_scan(model):
                raise RuntimeError('DepthART official CUDA Selective Scan was not loaded')

        def infer(rgb, camera):
            image = cv2.resize(rgb.astype(np.float32)/255, (448,448), interpolation=cv2.INTER_CUBIC)
            tensor = torch.from_numpy(((image-MEAN)/STD).transpose(2,0,1).copy())[None].to(DEVICE)
            return F.interpolate(model(tensor), rgb.shape[:2], mode='bilinear', align_corners=True)
        infer.input_shape = (448, 448)
        return infer

    sys.path.insert(0, str(ROOT/'vendor/depthart'))
    repo('DepthART', 'metric')
    from infer_image import enable_optimized_scan, load_model, preprocess

    model = load_model(str(weights/f'metric/depthart_metric_{variant}_s_448.pth'), 'S', variant, DEVICE)
    if not enable_optimized_scan():
        raise RuntimeError('DepthART official metric CUDA Selective Scan was not loaded')
    target_height, target_width = (480,640) if variant == 'indoor' else (448,448)

    def infer(rgb, camera):
        image, intrinsics = preprocess(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), camera, target_width, target_height)
        infer.input_shape = tuple(image.shape[-2:])
        return F.interpolate(model(image.to(DEVICE), intrinsics.to(DEVICE))[:,None], rgb.shape[:2],
                             mode='bilinear', align_corners=True)
    return infer


def distill_depth():
    from safetensors.torch import load_file
    from torch.nn import functional as F

    sys.path.insert(0, str(ROOT/'vendor/distill'))
    repo('DistillAnyDepth')
    from distillanydepth.depth_anything_v2.dpt import DepthAnythingV2

    model = DepthAnythingV2(encoder='vits', features=64, out_channels=[48,96,192,384])
    model.load_state_dict(load_file(str(ROOT/'checkpoints/distill/small/model.safetensors')), strict=True)
    model.to(DEVICE).eval()

    def infer(rgb, camera):
        tensor, original = model.image2tensor(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 518)
        infer.input_shape = tuple(tensor.shape[-2:])
        disparity, _ = model(tensor)
        return F.interpolate(disparity, original, mode='bilinear', align_corners=True)
    return infer


def delta_depth():
    from PIL import Image

    sys.path.insert(0, str(ROOT/'vendor/torch-extras'))
    root = repo('Delta', 'model')
    from config import config
    from models.student_model import StudentDepthModel
    from utils.transforms import get_eval_transforms

    shape = (config.IMG_HEIGHT, config.IMG_WIDTH)
    transform = get_eval_transforms(shape[1]/shape[0], shape)
    model = StudentDepthModel(pretrained=False)
    model.load_state_dict(torch.load(root/'checkpoints/Delta.pth', map_location='cpu', weights_only=True), strict=True)
    model.to(DEVICE).eval()

    def infer(rgb, camera):
        # Use the full benchmark field of view so the common mask can be scored.
        image = Image.fromarray(rgb).resize(shape[::-1], Image.Resampling.BILINEAR)
        return model(transform(image)[None].to(DEVICE))[0]
    infer.input_shape = shape
    return infer


def unik3d():
    sys.path[:0] = [str(ROOT/'vendor/torch-extras'), str(ROOT.parent/'depth_est_test/vendor/unidepth-deps')]
    repo('UniK3D')
    from unik3d.models import UniK3D

    model = UniK3D.from_pretrained(str(ROOT/'checkpoints/unik3d'), local_files_only=True, strict=True)
    model.resolution_level = 9
    model.interpolation_mode = 'bilinear'
    model.to(DEVICE).eval()

    def infer(rgb, camera):
        image = torch.from_numpy(rgb).permute(2,0,1)
        return model.infer(rgb=image, camera=None, rays=None, normalize=True)['depth']

    def input_shape(_, inputs):
        infer.input_shape = tuple(inputs[0].shape[-2:])
    model.pixel_encoder.register_forward_pre_hook(input_shape)
    return infer


def sailor_moon():
    root = repo('SailorMoon')
    from DepthAnythingV2.metric_depth.depth_anything_v2.dpt import DepthAnythingV2

    model = DepthAnythingV2(encoder='vits', features=64, out_channels=[48,96,192,384])
    weights = root/'DepthAnythingV2/checkpoints/depth_anything_v2_SailorMoon_vits.pth'
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    model.to(DEVICE).eval()

    def infer(rgb, camera):
        image = cv2.resize(rgb, (640,480), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(image).permute(2,0,1)[None].to(DEVICE, dtype=torch.float32)
        return model(tensor)
    infer.input_shape = (322, 434)
    return infer
