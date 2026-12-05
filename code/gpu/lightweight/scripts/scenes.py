"""Save representative RGB, GT, and aligned prediction after the timer stops."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image


def picture(rgb, path):
    image = Image.fromarray(rgb)
    image.thumbnail((960, 650), Image.Resampling.LANCZOS)
    temporary = path.with_name('.'+path.name)
    image.save(temporary)
    temporary.replace(path)


def paint(depth, low, high, support):
    quantized = np.zeros(depth.shape, dtype=np.uint8)
    quantized[support] = np.rint(255*np.clip(np.log(np.maximum(depth[support], low)/low)/np.log(high/low),0,1))
    rgb = cv2.applyColorMap(quantized, cv2.COLORMAP_VIRIDIS)[:, :, ::-1].copy()
    rgb[~support] = (190,191,191)
    return rgb


def save_scene(path, rgb, gt, prediction, score, kind):
    directory = path.parent
    directory.mkdir(parents=True, exist_ok=True)
    valid = np.isfinite(gt)&(gt>0)
    low, high = np.percentile(gt[valid], [2,98])
    high = max(high, low*1.01)
    if gt.shape != prediction.shape:
        prediction = cv2.resize(prediction, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
    disparity = prediction if kind=='invdepth' else 1/np.maximum(prediction,1e-4)
    aligned = 1/np.maximum(score['scale']*disparity+score['shift'],1/gt[valid].max())
    if not (directory/'rgb.jpg').exists():
        picture(rgb, directory/'rgb.jpg')
        picture(paint(gt,low,high,valid), directory/'gt.png')
    picture(paint(aligned,low,high,np.isfinite(aligned)&(aligned>0)),path.with_suffix('.png'))
