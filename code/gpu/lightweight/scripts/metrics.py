"""Compare positive optical-axis depth predictions against GT in metres."""
import cv2
import numpy as np

METRICS_PROTOCOL = "affine-inverse-gt-max-v1"
EPS = 1e-4
EDGE_LOG_JUMP = np.log(1.10)
EDGE_SHIFT = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

def errors(gt, depth):
    positive = depth > 0
    depth_for_ratio = np.where(positive, depth, 1)
    difference = depth - gt
    return [100 * np.mean(np.abs(difference) / gt),
            np.sqrt(np.mean(difference * difference)),
            np.mean(np.abs(difference)),
            100 * np.mean(positive & (np.maximum(gt / depth_for_ratio, depth_for_ratio / gt) < 1.25))]

def pair_edges(log_depth, valid):
    h = valid[:, :-1] & valid[:, 1:]
    v = valid[:-1, :] & valid[1:, :]
    eligible = int(h.sum() + v.sum())
    edge = np.zeros_like(valid)
    edge[:, :-1] |= h & (np.abs(log_depth[:, 1:] - log_depth[:, :-1]) >= EDGE_LOG_JUMP)
    edge[:-1, :] |= v & (np.abs(log_depth[1:, :] - log_depth[:-1, :]) >= EDGE_LOG_JUMP)
    return edge.astype(np.uint8), eligible

def evaluate(gt, prediction, kind):
    if gt.shape != prediction.shape:
        prediction = cv2.resize(prediction, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
    valid = np.isfinite(gt) & (gt > 0)
    target = gt[valid].astype(np.float64)
    values = prediction[valid].astype(np.float64)
    if not len(target) or np.any(~np.isfinite(values)):
        raise ValueError('empty GT or non-finite prediction on GT support')
    absolute = errors(target, values) if kind == 'metric' else None
    x = values if kind == 'invdepth' else 1 / np.maximum(values, EPS)
    y = 1 / target
    x_center = x - x.mean()
    variance = np.mean(x_center * x_center)
    scale = max(0., np.mean(x_center * (y - y.mean())) / variance) if variance > 0 else 0.
    shift = y.mean() - scale * x.mean()
    aligned_inverse = scale * x + shift
    # MoGe-2 Eq. 13 floors the aligned disparity before converting it back to depth.
    max_gt_depth = float(target.max())
    inverse_floor = 1 / max_gt_depth
    aligned_valid = 1 / np.maximum(aligned_inverse, inverse_floor)
    relative = errors(target, aligned_valid)
    edge = None
    gt_log = np.zeros_like(gt)
    gt_log[valid] = np.log(target)
    gt_edge, eligible = pair_edges(gt_log, valid)
    if eligible >= 1000:
        pred_log = np.zeros_like(gt)
        pred_log[valid] = np.log(aligned_valid)
        pred_edge, _ = pair_edges(pred_log, valid)
        edge = [int((pred_edge & cv2.dilate(gt_edge, EDGE_SHIFT)).sum()), int(pred_edge.sum()),
                int((gt_edge & cv2.dilate(pred_edge, EDGE_SHIFT)).sum()), int(gt_edge.sum())]
    return dict(absolute=absolute, relative=relative, edge=edge, valid=int(valid.sum()),
                pixels=gt.size, edge_pairs=eligible, scale=scale, shift=shift,
                aligned_range_clipped=int((aligned_inverse < inverse_floor).sum()),
                nonpositive_aligned=int((aligned_inverse <= 0).sum()),
                nonpositive_metric=int((values <= 0).sum()) if kind == 'metric' else None)
