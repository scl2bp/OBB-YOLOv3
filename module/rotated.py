# -*- coding: utf-8 -*-
"""Anchor-free rotated-box detector.

Clean-room implementation from published descriptions, not from third-party code:
- ProbIoU: Llerena et al., arXiv:2106.06072 (Gaussian boxes, Bhattacharyya and Hellinger distances).
- Positives inside the box and near its center, smallest-area tie break: Tian et al., FCOS, arXiv:1904.01355.
- Decoupled per-level head and IoU-weighted class targets: Ge et al., YOLOX, arXiv:2107.08430.
- Low-prior classification bias initialization: Lin et al., RetinaNet, arXiv:1708.02002.
- Exact rotated IoU as a regression loss: Zhou et al., arXiv:1908.03851; the convex-polygon intersection
  below is derived from elementary geometry (vertex collection, angular sort, shoelace area).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import DarknetBlock, _symmetry_aware_corner_losses, conv_bn
from .util import rectangular_corners

BOX_OUTPUTS = 5
DARKNET_CHANNELS = (32, 64, 128, 256, 512, 1024)
SIZE_LIMIT = 6.0


def corners_to_rboxes(corners):
    """Convert (..., 8) rectangle corners to (..., 5) center, width, height, and angle."""
    points = corners.reshape(*corners.shape[:-1], 4, 2)
    width_edges = (points[..., 1, :] - points[..., 0, :], points[..., 2, :] - points[..., 3, :])
    height_edges = (points[..., 3, :] - points[..., 0, :], points[..., 2, :] - points[..., 1, :])
    width = (width_edges[0].norm(dim=-1) + width_edges[1].norm(dim=-1)) / 2
    height = (height_edges[0].norm(dim=-1) + height_edges[1].norm(dim=-1)) / 2
    angle = torch.atan2(width_edges[0][..., 1], width_edges[0][..., 0])
    return torch.cat((points.mean(dim=-2), torch.stack((width, height, angle), dim=-1)), dim=-1)


def _gaussian_covariance(boxes, eps):
    cosine, sine = torch.cos(boxes[..., 4]), torch.sin(boxes[..., 4])
    rotation = torch.stack((torch.stack((cosine, -sine), dim=-1), torch.stack((sine, cosine), dim=-1)), dim=-2)
    # A uniform density over a w x h rectangle has variances w^2/12 and h^2/12 along its axes.
    variances = torch.diag_embed(boxes[..., 2:4].square() / 12 + eps)
    return rotation @ variances @ rotation.transpose(-1, -2)


def probiou(boxes1, boxes2, eps=1e-7):
    """Probabilistic IoU in [0, 1] between broadcastable (..., 5) rotated boxes."""
    covariance1 = _gaussian_covariance(boxes1, eps)
    covariance2 = _gaussian_covariance(boxes2, eps)
    covariance = (covariance1 + covariance2) / 2
    a, b, c = covariance[..., 0, 0], covariance[..., 1, 1], covariance[..., 0, 1]
    determinant = (a * b - c.square()).clamp(min=eps)
    determinant1 = torch.linalg.det(covariance1).clamp(min=eps)
    determinant2 = torch.linalg.det(covariance2).clamp(min=eps)
    dx = boxes1[..., 0] - boxes2[..., 0]
    dy = boxes1[..., 1] - boxes2[..., 1]
    mahalanobis = (b * dx.square() - 2 * c * dx * dy + a * dy.square()) / determinant
    bhattacharyya = mahalanobis / 8 + 0.5 * torch.log(determinant / (determinant1 * determinant2).sqrt())
    hellinger = (1 - torch.exp(-bhattacharyya.clamp(min=0, max=100)) + eps).sqrt()
    return 1 - hellinger


def _inside_rectangles(points, corners, eps):
    """Whether (N, K, 2) points lie in (N, 4, 2) rectangles given by consecutive corners."""
    origin = corners[:, None, 0]
    edges = (corners[:, None, 1] - origin, corners[:, None, 3] - origin)
    offsets = points - origin
    inside = torch.ones(points.shape[:2], dtype=torch.bool, device=points.device)
    for edge in edges:
        length = edge.square().sum(dim=-1)
        projection = (offsets * edge).sum(dim=-1)
        inside &= (projection >= -eps * length) & (projection <= (1 + eps) * length)
    return inside


def rotated_iou(boxes1, boxes2, eps=1e-6):
    """Exact, differentiable IoU between paired (N, 5) rotated rectangles.

    The intersection of two convex polygons is convex, and its vertices are the corners of each
    rectangle inside the other plus the crossings of their edges. Sorting those vertices by angle
    around their mean orders the polygon, and the shoelace formula gives its area.
    """
    corners1 = rectangular_corners(boxes1).reshape(-1, 4, 2)
    corners2 = rectangular_corners(boxes2).reshape(-1, 4, 2)
    starts1, directions1 = corners1[:, :, None], (corners1.roll(-1, dims=1) - corners1)[:, :, None]
    starts2, directions2 = corners2[:, None], (corners2.roll(-1, dims=1) - corners2)[:, None]
    gap = starts2 - starts1
    denominator = directions1[..., 0] * directions2[..., 1] - directions1[..., 1] * directions2[..., 0]
    scale = directions1.norm(dim=-1) * directions2.norm(dim=-1)
    crossing = denominator.abs() > eps * scale
    denominator = torch.where(crossing, denominator, torch.ones_like(denominator))
    along1 = (gap[..., 0] * directions2[..., 1] - gap[..., 1] * directions2[..., 0]) / denominator
    along2 = (gap[..., 0] * directions1[..., 1] - gap[..., 1] * directions1[..., 0]) / denominator
    crossing = crossing & (along1 >= 0) & (along1 <= 1) & (along2 >= 0) & (along2 <= 1)
    crossings = (starts1 + along1[..., None] * directions1).flatten(1, 2)

    vertices = torch.cat((corners1, corners2, crossings), dim=1)
    valid = torch.cat((
        _inside_rectangles(corners1, corners2, eps),
        _inside_rectangles(corners2, corners1, eps),
        crossing.flatten(1),
    ), dim=1)
    count = valid.sum(dim=1, keepdim=True)
    with torch.no_grad():
        center = (vertices * valid[..., None]).sum(dim=1, keepdim=True) / count.clamp(min=1)[..., None]
        relative = vertices - center
        angles = torch.atan2(relative[..., 1], relative[..., 0])
        order = torch.where(valid, angles, torch.full_like(angles, 4.0)).argsort(dim=1)
    ordered = vertices.gather(1, order[..., None].expand(-1, -1, 2)) - center
    ordered_valid = valid.gather(1, order)
    # Repeat the first vertex over invalid slots so they add zero area and close the polygon.
    ordered = torch.where(ordered_valid[..., None], ordered, ordered[:, :1])
    following = ordered.roll(-1, dims=1)
    area = 0.5 * (ordered[..., 0] * following[..., 1] - ordered[..., 1] * following[..., 0]).sum(dim=1).abs()
    intersection = torch.where(count.squeeze(1) >= 3, area, torch.zeros_like(area))
    area1 = boxes1[:, 2] * boxes1[:, 3]
    area2 = boxes2[:, 2] * boxes2[:, 3]
    return intersection / (area1 + area2 - intersection).clamp(min=eps)


def _level_grid(height, width, stride, dtype, device):
    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, dtype=dtype, device=device),
        torch.arange(width, dtype=dtype, device=device),
        indexing="ij",
    )
    cells = torch.stack((grid_x, grid_y), dim=-1).reshape(-1, 2)
    return cells, torch.full((len(cells),), stride, dtype=dtype, device=device)


def flatten_levels(raw_outputs, img_size):
    """Concatenate (B, C, H, W) level maps into (B, P, C) with matching cell indices and strides."""
    predictions, cells, strides = [], [], []
    for output in raw_outputs:
        batch, channels, height, width = output.shape
        level_cells, level_strides = _level_grid(height, width, img_size / height, output.dtype, output.device)
        predictions.append(output.reshape(batch, channels, -1).transpose(1, 2))
        cells.append(level_cells)
        strides.append(level_strides)
    return torch.cat(predictions, dim=1), torch.cat(cells), torch.cat(strides)


def decode_rboxes(predictions, cells, strides):
    """Decode raw (..., 5+) outputs to pixel-space center, width, height, and angle."""
    centers = (cells + 0.5 + predictions[..., :2]) * strides[..., None]
    sizes = predictions[..., 2:4].clamp(-SIZE_LIMIT, SIZE_LIMIT).exp() * strides[..., None]
    return torch.cat((centers, sizes, predictions[..., 4:5]), dim=-1)


def _level_size_ranges(strides, size_per_stride):
    levels = torch.unique(strides)
    upper = levels * size_per_stride
    upper[-1] = math.inf
    lower = torch.cat((upper.new_zeros(1), upper[:-1]))
    index = torch.searchsorted(levels, strides)
    return lower[index], upper[index]


@torch.no_grad()
def assign_targets(targets, cells, strides, img_size, center_radius=2.5, size_per_stride=4.0):
    """Assign each grid cell to at most one ground-truth rectangle.

    A cell is positive for a target at the level matching the target's longer side when the cell
    center lies inside the rotated box and within ``center_radius`` strides of its center, or when
    the cell contains the target center. Ambiguous cells go to the smallest target.
    Returns the positive mask (B, P), matched pixel-space boxes (B, P, 5), and classes (B, P).
    """
    batch, points = targets.shape[0], len(cells)
    valid = targets[..., :8].abs().sum(dim=-1) > 0
    count = int(valid.sum(dim=1).max().item()) if valid.numel() else 0
    positive = torch.zeros(batch, points, dtype=torch.bool, device=targets.device)
    matched_boxes = torch.zeros(batch, points, BOX_OUTPUTS, dtype=targets.dtype, device=targets.device)
    matched_classes = torch.zeros(batch, points, dtype=torch.long, device=targets.device)
    if count == 0:
        return positive, matched_boxes, matched_classes

    valid = valid[:, :count]
    boxes = corners_to_rboxes(targets[:, :count, :8] * img_size)
    classes = targets[:, :count, 10].long()
    centers, widths, heights, angles = boxes[..., :2], boxes[..., 2], boxes[..., 3], boxes[..., 4]
    lower, upper = _level_size_ranges(strides, size_per_stride)
    longest = torch.maximum(widths, heights)[:, None, :]
    in_level = (longest > lower[None, :, None]) & (longest <= upper[None, :, None]) & valid[:, None, :]

    offsets = ((cells + 0.5) * strides[:, None])[None, :, None, :] - centers[:, None, :, :]
    cosine, sine = torch.cos(angles)[:, None, :], torch.sin(angles)[:, None, :]
    along = offsets[..., 0] * cosine + offsets[..., 1] * sine
    across = -offsets[..., 0] * sine + offsets[..., 1] * cosine
    radius = center_radius * strides[None, :, None]
    inside = (along.abs() <= widths[:, None, :] / 2) & (across.abs() <= heights[:, None, :] / 2)
    near_center = (along.abs() <= radius) & (across.abs() <= radius)

    grid_extent = img_size / strides
    center_cells = (centers[:, None, :, :] / strides[None, :, None, None]).floor()
    center_cells = torch.minimum(center_cells.clamp(min=0), (grid_extent - 1)[None, :, None, None])
    contains_center = (center_cells == cells[None, :, None, :]).all(dim=-1)

    candidates = in_level & ((inside & near_center) | contains_center)
    areas = (widths * heights)[:, None, :].expand(-1, points, -1)
    cost = torch.where(candidates, areas, torch.full_like(areas, math.inf))
    best_cost, best_target = cost.min(dim=-1)
    positive = torch.isfinite(best_cost)
    matched_boxes = boxes.gather(1, best_target[..., None].expand(-1, -1, BOX_OUTPUTS))
    matched_classes = classes.gather(1, best_target)
    return positive, matched_boxes, matched_classes


class RotatedDetectionLoss(nn.Module):
    NAMES = ("iou", "riou", "corner", "obj", "cls", "positives")

    def __init__(
        self, num_classes, iou_weight=5.0, rotated_iou_weight=5.0, corner_weight=1.0, center_radius=2.5, size_per_stride=4.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.iou_weight = iou_weight
        self.rotated_iou_weight = rotated_iou_weight
        self.corner_weight = corner_weight
        self.center_radius = center_radius
        self.size_per_stride = size_per_stride

    def forward(self, raw_outputs, targets, img_size):
        predictions, cells, strides = flatten_levels(raw_outputs, img_size)
        positive, target_boxes, target_classes = assign_targets(
            targets.to(predictions.dtype), cells, strides, img_size, self.center_radius, self.size_per_stride,
        )
        positives = int(positive.sum().item())
        normalizer = max(positives, 1)
        objectness = predictions[..., BOX_OUTPUTS]
        loss_obj = F.binary_cross_entropy_with_logits(objectness, positive.to(objectness.dtype), reduction="sum") / normalizer
        if positives:
            batch_index, point_index = positive.nonzero(as_tuple=True)
            predicted = decode_rboxes(predictions[batch_index, point_index], cells[point_index], strides[point_index])
            matched = target_boxes[positive]
            overlap = probiou(predicted, matched)
            loss_iou = (1 - overlap).sum() / normalizer
            # ProbIoU ignores the angle of squares and circles; the exact IoU does not.
            exact = rotated_iou(predicted, matched)
            loss_rotated_iou = (1 - exact).sum() / normalizer
            scale = (matched[:, 2] * matched[:, 3]).clamp(min=1e-6).sqrt()[:, None]
            loss_corner = _symmetry_aware_corner_losses(
                rectangular_corners(predicted) / scale, rectangular_corners(matched) / scale,
            ).sum()
            class_targets = F.one_hot(target_classes[positive], self.num_classes).to(predictions.dtype)
            class_targets = class_targets * exact.detach().clamp(0, 1)[:, None]
            loss_cls = F.binary_cross_entropy_with_logits(
                predictions[batch_index, point_index, BOX_OUTPUTS + 1:], class_targets, reduction="sum",
            ) / normalizer
        else:
            loss_iou = loss_rotated_iou = loss_corner = loss_cls = predictions.sum() * 0
        loss = (
            self.iou_weight * loss_iou + self.rotated_iou_weight * loss_rotated_iou
            + self.corner_weight * loss_corner + loss_obj + loss_cls
        )
        return (
            loss, loss_iou.item(), loss_rotated_iou.item(), loss_corner.item(), loss_obj.item(), loss_cls.item(),
            float(positives),
        )


class _LevelHead(nn.Module):
    def __init__(self, in_channels, channels, num_classes, prior=0.01):
        super().__init__()
        self.stem = conv_bn(in_channels, channels, kernel=1, padding=0)
        self.box_branch = nn.Sequential(conv_bn(channels, channels), conv_bn(channels, channels))
        self.cls_branch = nn.Sequential(conv_bn(channels, channels), conv_bn(channels, channels))
        self.box_pred = nn.Conv2d(channels, BOX_OUTPUTS, kernel_size=1)
        self.obj_pred = nn.Conv2d(channels, 1, kernel_size=1)
        self.cls_pred = nn.Conv2d(channels, num_classes, kernel_size=1)
        prior_bias = -math.log((1 - prior) / prior)
        nn.init.normal_(self.box_pred.weight, std=0.01)
        nn.init.zeros_(self.box_pred.bias)
        nn.init.constant_(self.obj_pred.bias, prior_bias)
        nn.init.constant_(self.cls_pred.bias, prior_bias)

    def forward(self, x):
        x = self.stem(x)
        box_features = self.box_branch(x)
        return torch.cat((self.box_pred(box_features), self.obj_pred(box_features), self.cls_pred(self.cls_branch(x))), dim=1)


class RotatedDetector(nn.Module):
    """Darknet-style backbone, top-down feature pyramid, and anchor-free rotated-box heads.

    Raw outputs per level are (B, 5 + 1 + num_classes, H, W): center offsets from the cell center
    in strides, log width and height in strides, angle in radians, objectness, and class logits.
    """

    def __init__(self, num_classes, width=0.5, blocks=(1, 1, 2, 2, 1), neck_channels=128, head_channels=64):
        super().__init__()
        self.config = {
            "num_classes": num_classes,
            "width": width,
            "blocks": list(blocks),
            "neck_channels": neck_channels,
            "head_channels": head_channels,
        }
        channels = [max(8, int(round(value * width))) for value in DARKNET_CHANNELS]
        self.stem = conv_bn(3, channels[0])
        self.stages = nn.ModuleList(
            nn.Sequential(
                conv_bn(channels[index], channels[index + 1], stride=2),
                *[DarknetBlock(channels[index + 1]) for _ in range(count)],
            )
            for index, count in enumerate(blocks)
        )
        self.lateral = nn.ModuleList(conv_bn(value, neck_channels, kernel=1, padding=0) for value in channels[3:])
        self.smooth = nn.ModuleList(conv_bn(neck_channels, neck_channels) for _ in range(3))
        self.heads = nn.ModuleList(_LevelHead(neck_channels, head_channels, num_classes) for _ in range(3))
        self.criterion = RotatedDetectionLoss(num_classes)

    def forward_raw(self, x):
        features = []
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        c3, c4, c5 = features[2:]
        p5 = self.smooth[0](self.lateral[2](c5))
        p4 = self.smooth[1](self.lateral[1](c4) + F.interpolate(p5, scale_factor=2, mode="nearest"))
        p3 = self.smooth[2](self.lateral[0](c3) + F.interpolate(p4, scale_factor=2, mode="nearest"))
        return self.heads[0](p5), self.heads[1](p4), self.heads[2](p3)

    def decode(self, raw_outputs, img_size):
        predictions, cells, strides = flatten_levels(raw_outputs, img_size)
        boxes = decode_rboxes(predictions, cells, strides)
        scores = predictions[..., BOX_OUTPUTS:].sigmoid()
        return torch.cat((rectangular_corners(boxes), boxes[..., :2], scores), dim=-1)

    def forward(self, x, target=None):
        raw_outputs = self.forward_raw(x)
        if target is None:
            return self.decode(raw_outputs, x.shape[-1])
        return self.criterion(raw_outputs, target, x.shape[-1])
