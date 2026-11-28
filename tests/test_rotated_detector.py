import math

import pytest
import torch

from module.model import load_detector
from module.rotated import (
    RotatedDetector,
    assign_targets,
    corners_to_rboxes,
    flatten_levels,
    probiou,
    rotated_iou,
)
from module.util import rectangular_corners
from utils.utils import _polygon_iou, non_max_suppression

IMG_SIZE = 128


def _grid(img_size: int = IMG_SIZE):
    outputs = [torch.zeros(1, 10, img_size // stride, img_size // stride) for stride in (32, 16, 8)]
    _, cells, strides = flatten_levels(outputs, img_size)
    return cells, strides


def _target_rows(*boxes: tuple[float, float, float, float, float, int], rows: int = 6) -> torch.Tensor:
    targets = torch.zeros(1, rows, 11)
    for index, (cx, cy, w, h, angle, class_id) in enumerate(boxes):
        corners = rectangular_corners(torch.tensor([[cx, cy, w, h, angle]]))[0] / IMG_SIZE
        targets[0, index, :8] = corners
        targets[0, index, 8:10] = torch.tensor([cx, cy]) / IMG_SIZE
        targets[0, index, 10] = class_id
    return targets


def test_probiou_matches_identity_symmetry_and_distance() -> None:
    box = torch.tensor([30.0, 40.0, 20.0, 8.0, 0.4])
    assert probiou(box, box).item() > 0.999
    other = box + torch.tensor([3.0, -2.0, 4.0, 1.0, 0.2])
    torch.testing.assert_close(probiou(box, other), probiou(other, box))
    far = box + torch.tensor([200.0, 0.0, 0.0, 0.0, 0.0])
    assert probiou(box, far).item() < 1e-3
    overlaps = [probiou(box, box + torch.tensor([shift, 0.0, 0.0, 0.0, 0.0])).item() for shift in (0, 2, 4, 8, 16)]
    assert overlaps == sorted(overlaps, reverse=True)


def test_probiou_is_invariant_to_equivalent_rectangle_parameterizations() -> None:
    rect = torch.tensor([10.0, 20.0, 12.0, 5.0, 0.3])
    swapped = torch.tensor([10.0, 20.0, 5.0, 12.0, 0.3 + math.pi / 2])
    flipped = rect + torch.tensor([0.0, 0.0, 0.0, 0.0, math.pi])
    square = torch.tensor([10.0, 20.0, 8.0, 8.0, 0.0])
    assert probiou(rect, swapped).item() > 0.999
    assert probiou(rect, flipped).item() > 0.999
    assert probiou(square, square + torch.tensor([0.0, 0.0, 0.0, 0.0, 0.7])).item() > 0.999


def test_probiou_gradients_are_finite_including_exact_match() -> None:
    predicted = torch.tensor([[30.0, 40.0, 20.0, 8.0, 0.4], [31.0, 38.0, 18.0, 9.0, 0.6]], requires_grad=True)
    target = torch.tensor([[30.0, 40.0, 20.0, 8.0, 0.4], [30.0, 40.0, 20.0, 8.0, 0.4]])
    (1 - probiou(predicted, target)).sum().backward()
    assert torch.isfinite(predicted.grad).all()
    assert predicted.grad[1].abs().sum() > 0


def test_rotated_iou_matches_polygon_intersection_reference() -> None:
    generator = torch.Generator().manual_seed(0)
    first = torch.cat((
        torch.rand(64, 2, generator=generator) * 40 + 30,
        torch.rand(64, 2, generator=generator) * 30 + 4,
        (torch.rand(64, 1, generator=generator) - 0.5) * 2 * math.pi,
    ), dim=1)
    second = first + torch.cat((
        (torch.rand(64, 2, generator=generator) - 0.5) * 30,
        (torch.rand(64, 2, generator=generator) - 0.5) * 8,
        (torch.rand(64, 1, generator=generator) - 0.5) * 2,
    ), dim=1)
    special = torch.tensor([
        [[50.0, 50.0, 20.0, 10.0, 0.3], [50.0, 50.0, 20.0, 10.0, 0.3]],
        [[50.0, 50.0, 20.0, 10.0, 0.3], [50.0, 50.0, 10.0, 20.0, 0.3 + math.pi / 2]],
        [[50.0, 50.0, 20.0, 10.0, 0.3], [150.0, 50.0, 20.0, 10.0, 0.3]],
        [[50.0, 50.0, 30.0, 30.0, 0.0], [52.0, 49.0, 6.0, 4.0, 1.0]],
        [[50.0, 50.0, 20.0, 20.0, 0.0], [60.0, 50.0, 20.0, 20.0, 0.0]],
    ])
    first = torch.cat((first, special[:, 0]))
    second = torch.cat((second, special[:, 1]))
    expected = torch.tensor([
        _polygon_iou(a.tolist(), b.tolist())
        for a, b in zip(rectangular_corners(first), rectangular_corners(second))
    ])
    torch.testing.assert_close(rotated_iou(first, second), expected, atol=1e-4, rtol=0)
    torch.testing.assert_close(rotated_iou(special[:, 0], special[:, 1]), torch.tensor([1.0, 1.0, 0.0, 24 / 900, 1 / 3]), atol=1e-4, rtol=0)


def test_rotated_iou_sees_square_rotation_and_has_finite_gradients() -> None:
    square = torch.tensor([[40.0, 40.0, 20.0, 20.0, 0.0]])
    turned = torch.tensor([[40.0, 40.0, 20.0, 20.0, math.pi / 8]], requires_grad=True)
    assert probiou(turned, square).item() > 0.999
    assert rotated_iou(turned, square).item() < 0.9
    (1 - rotated_iou(turned, square)).sum().backward()
    assert torch.isfinite(turned.grad).all() and turned.grad[0, 4] > 0

    predicted = torch.tensor([
        [40.0, 40.0, 20.0, 10.0, 0.2], [40.0, 40.0, 20.0, 10.0, 0.0], [90.0, 40.0, 20.0, 10.0, 0.0], [41.0, 39.0, 18.0, 12.0, 0.1],
    ], requires_grad=True)
    target = torch.tensor([[40.0, 40.0, 20.0, 10.0, 0.2], [40.0, 40.0, 20.0, 10.0, math.pi / 2], [40.0, 40.0, 20.0, 10.0, 0.0], [40.0, 40.0, 20.0, 10.0, 0.0]])
    (1 - rotated_iou(predicted, target)).sum().backward()
    assert torch.isfinite(predicted.grad).all()
    assert predicted.grad[3].abs().sum() > 0


def test_corners_round_trip_to_rotated_boxes() -> None:
    boxes = torch.tensor([[30.0, 40.0, 20.0, 8.0, 0.4], [70.0, 20.0, 6.0, 15.0, -1.1]])
    recovered = corners_to_rboxes(rectangular_corners(boxes))
    torch.testing.assert_close(recovered[:, :4], boxes[:, :4], atol=1e-4, rtol=0)
    torch.testing.assert_close(torch.cos(recovered[:, 4] - boxes[:, 4]), torch.ones(2), atol=1e-5, rtol=0)


def test_assignment_uses_cells_inside_box_at_size_matched_level() -> None:
    cells, strides = _grid()
    targets = _target_rows((60.0, 60.0, 24.0, 10.0, 0.3, 1), (40.0, 90.0, 50.0, 20.0, 0.0, 3))
    positive, boxes, classes = assign_targets(targets, cells, strides, IMG_SIZE)

    small = positive[0] & (classes[0] == 1)
    large = positive[0] & (classes[0] == 3)
    assert small.sum() > 1 and large.sum() > 1
    assert torch.all(strides[small] == 8)
    assert torch.all(strides[large] == 16)
    centers = (cells + 0.5) * strides[:, None]
    offsets = centers[small] - torch.tensor([60.0, 60.0])
    along = offsets[:, 0] * math.cos(0.3) + offsets[:, 1] * math.sin(0.3)
    across = -offsets[:, 0] * math.sin(0.3) + offsets[:, 1] * math.cos(0.3)
    inside = (along.abs() <= 12 + 1e-4) & (across.abs() <= 5 + 1e-4)
    contains_center = (cells[small] == torch.tensor([7.0, 7.0])).all(dim=1)
    assert torch.all(inside | contains_center)
    torch.testing.assert_close(boxes[0, small][:, :2], torch.tensor([[60.0, 60.0]]).expand(int(small.sum()), 2), atol=1e-4, rtol=0)


def test_assignment_keeps_tiny_objects_and_prefers_smaller_overlapping_box() -> None:
    cells, strides = _grid()
    tiny = _target_rows((61.0, 61.0, 2.0, 2.0, 0.0, 2))
    positive, _, _ = assign_targets(tiny, cells, strides, IMG_SIZE)
    assert positive.sum() == 1

    nested = _target_rows((60.0, 60.0, 30.0, 30.0, 0.0, 0), (60.0, 60.0, 10.0, 10.0, 0.0, 2))
    positive, _, classes = assign_targets(nested, cells, strides, IMG_SIZE)
    center_cell = torch.nonzero((strides == 8) & (cells == torch.tensor([7.0, 7.0])).all(dim=1))[0, 0]
    assert positive[0, center_cell] and classes[0, center_cell] == 2
    assert (positive[0] & (classes[0] == 0)).sum() > 0


def test_assignment_ignores_padding_rows_and_empty_images() -> None:
    cells, strides = _grid()
    positive, _, _ = assign_targets(torch.zeros(2, 5, 11), cells, strides, IMG_SIZE)
    assert not positive.any()


def test_detector_outputs_and_zero_head_decoding() -> None:
    model = RotatedDetector(4, width=0.25, blocks=(1, 1, 1, 1, 1), neck_channels=32, head_channels=16).eval()
    raw = model.forward_raw(torch.zeros(2, 3, IMG_SIZE, IMG_SIZE))
    assert [tuple(output.shape) for output in raw] == [(2, 10, 4, 4), (2, 10, 8, 8), (2, 10, 16, 16)]

    zero = [torch.zeros_like(output) for output in raw]
    decoded = model.decode(zero, IMG_SIZE)
    assert decoded.shape == (2, 16 + 64 + 256, 15)
    first_fine = 16 + 64
    expected = torch.tensor([0.0, 0.0, 8.0, 0.0, 8.0, 8.0, 0.0, 8.0, 4.0, 4.0])
    torch.testing.assert_close(decoded[0, first_fine, :10], expected)
    torch.testing.assert_close(decoded[0, 0, 8:10], torch.tensor([16.0, 16.0]))


def test_detector_loss_is_finite_with_and_without_objects() -> None:
    torch.manual_seed(0)
    model = RotatedDetector(4, width=0.25, blocks=(1, 1, 1, 1, 1), neck_channels=32, head_channels=16)
    images = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
    targets = torch.zeros(2, 6, 11)
    targets[:1] = _target_rows((60.0, 60.0, 24.0, 10.0, 0.3, 1), (30.0, 30.0, 12.0, 12.0, 0.0, 0))
    loss, *components = model(images, targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert components[-1] > 2
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)

    model.zero_grad()
    empty_loss, *_ = model(images, torch.zeros(2, 6, 11))
    empty_loss.backward()
    assert torch.isfinite(empty_loss)


def test_detector_memorizes_a_single_image() -> None:
    torch.manual_seed(0)
    model = RotatedDetector(4, width=0.25, blocks=(1, 1, 1, 1, 1), neck_channels=32, head_channels=16)
    images = torch.randn(1, 3, 64, 64)
    targets = torch.zeros(1, 4, 11)
    for index, (cx, cy, w, h, angle, class_id) in enumerate(((20.0, 20.0, 16.0, 8.0, 0.5, 1), (44.0, 40.0, 10.0, 10.0, 0.0, 2))):
        targets[0, index, :8] = rectangular_corners(torch.tensor([[cx, cy, w, h, angle]]))[0] / 64
        targets[0, index, 10] = class_id
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(60):
        optimizer.zero_grad()
        loss, iou_loss, *_ = model(images, targets)
        loss.backward()
        optimizer.step()
        first = first if first is not None else loss.item()
    assert loss.item() < first * 0.5
    assert iou_loss < 0.5


def test_load_detector_restores_rotated_checkpoint() -> None:
    model = RotatedDetector(4, width=0.25, blocks=(1, 1, 1, 1, 1), neck_channels=32, head_channels=16).eval()
    checkpoint = {"architecture": "rotated", "model_config": model.config, "weights": model.state_dict()}
    restored, preserve_rectangles = load_detector(checkpoint, IMG_SIZE, None, 4)
    restored.eval()
    images = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    assert preserve_rectangles
    torch.testing.assert_close(restored(images), model(images))
    with pytest.raises(ValueError, match="Unsupported detector architecture"):
        load_detector({"architecture": "unknown"}, IMG_SIZE, None, 4)


def test_non_max_suppression_caps_detections_per_image() -> None:
    rows = []
    for index, score in enumerate((0.9, 0.5, 0.8, 0.6)):
        x = 20.0 * index
        rows.append([x, 0, x + 10, 0, x + 10, 10, x, 10, x + 5, 5, score, 1.0, 0.0])
    detections = non_max_suppression(torch.tensor([rows]), 2, conf_thres=0.1, nms_thres=0.4, max_det=2)[0]
    assert len(detections) == 2
    torch.testing.assert_close(detections[:, 8], torch.tensor([0.9, 0.8]))
