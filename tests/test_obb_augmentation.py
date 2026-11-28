import numpy as np
import pytest
from PIL import Image

from datasets import augmentation


def _box(x1, y1, x2, y2):
    return np.array([[
        x1, y1, x2, y1, x2, y2, x1, y2,
        (x1 + x2) / 2, (y1 + y2) / 2, 1,
    ]], dtype=np.float64)


def _force_crop(monkeypatch):
    monkeypatch.setattr(augmentation.random, "uniform", lambda low, high: 0.9 if high == 1.0 else 1.0)
    monkeypatch.setattr(augmentation.random, "random", lambda: 0.75)
    monkeypatch.setattr(augmentation.random, "randint", lambda low, high: high)


def test_flips_can_leave_image_and_boxes_unchanged(monkeypatch):
    pixels = np.arange(100 * 100 * 3, dtype=np.uint8).reshape(100, 100, 3)
    image = Image.fromarray(pixels)
    boxes = _box(10, 10, 20, 20)
    monkeypatch.setattr(augmentation.random, "random", lambda: 0.75)

    flipped_image, flipped_boxes = augmentation.random_flip(image.copy(), boxes.copy())
    flipped_image, flipped_boxes = augmentation.random_flip_updown(flipped_image, flipped_boxes)

    np.testing.assert_array_equal(np.asarray(flipped_image), pixels)
    np.testing.assert_allclose(flipped_boxes, boxes)


def test_transpose_moves_pixels_and_boxes_together(monkeypatch):
    image = Image.new("RGB", (100, 60), "black")
    image.paste((255, 0, 0), (10, 5, 40, 15))
    boxes = np.array([[10, 5, 40, 5, 40, 15, 10, 15, 25, 10, 1]], dtype=np.float64)
    monkeypatch.setattr(augmentation.random, "random", lambda: 0.25)

    transposed, transposed_boxes = augmentation.random_transpose(image, boxes)

    assert transposed.size == (60, 100)
    np.testing.assert_allclose(transposed_boxes, [[5, 10, 5, 40, 15, 40, 15, 10, 10, 25, 1]])
    red = np.argwhere(np.asarray(transposed)[..., 0] == 255)
    assert red[:, 1].min() == 5 and red[:, 1].max() == 14
    assert red[:, 0].min() == 10 and red[:, 0].max() == 39
    np.testing.assert_allclose(boxes[0, :2], [10, 5])


def test_channel_permutation_reorders_rgb(monkeypatch):
    image = Image.new("RGB", (4, 4), (10, 20, 30))
    monkeypatch.setattr(augmentation.random, "shuffle", lambda order: order.reverse())
    assert augmentation.random_channel_permutation(image).getpixel((0, 0)) == (30, 20, 10)
    monkeypatch.setattr(augmentation.random, "shuffle", lambda order: None)
    assert augmentation.random_channel_permutation(image).getpixel((0, 0)) == (10, 20, 30)


def test_square_padding_preserves_rotated_box_geometry():
    image = Image.new("RGB", (100, 60), "white")
    boxes = np.array([[30, 20, 50, 30, 40, 50, 20, 40, 35, 35, 1]], dtype=np.float64)

    padded, padded_boxes = augmentation.pad_to_square(image, boxes)
    resized, resized_boxes = augmentation.resize(padded, padded_boxes, (128, 128))
    points = resized_boxes[0, :8].numpy().reshape(4, 2)
    edges = np.roll(points, -1, axis=0) - points

    assert padded.size == (100, 100)
    assert padded.getpixel((0, 0)) == (128, 128, 128)
    assert resized.size == (128, 128)
    assert abs(np.dot(edges[0], edges[1])) < 1e-3
    np.testing.assert_allclose(boxes[0, :8], [30, 20, 50, 30, 40, 50, 20, 40])


@pytest.mark.parametrize(
    ("flip", "expected"),
    [
        (augmentation.random_flip, [70, 20, 90, 20, 90, 40, 70, 40]),
        (augmentation.random_flip_updown, [10, 60, 30, 60, 30, 80, 10, 80]),
    ],
)
def test_flips_preserve_canonical_vertex_winding(monkeypatch, flip, expected):
    monkeypatch.setattr(augmentation.random, "random", lambda: 0.25)

    _, boxes = flip(Image.new("RGB", (100, 100)), _box(10, 20, 30, 40))

    np.testing.assert_allclose(boxes[0, :8], expected)


def test_crop_drops_fully_outside_boxes_without_clipping_inside_boxes(monkeypatch):
    _force_crop(monkeypatch)
    image = Image.new("RGB", (100, 100))
    boxes = np.concatenate((_box(0, 20, 4, 25), _box(20, 20, 40, 40)))

    cropped_image, cropped_boxes = augmentation.random_crop(image, boxes)

    assert cropped_image.size == (95, 95)
    assert len(cropped_boxes) == 1
    np.testing.assert_allclose(cropped_boxes[0, :8], [15, 15, 35, 15, 35, 35, 15, 35])


def test_crop_falls_back_to_full_image_for_partially_cropped_boxes(monkeypatch):
    _force_crop(monkeypatch)
    image = Image.new("RGB", (100, 100))
    boxes = _box(2, 20, 12, 30)

    cropped_image, cropped_boxes = augmentation.random_crop(image, boxes)

    assert cropped_image.size == image.size
    np.testing.assert_allclose(cropped_boxes, boxes)


def test_crop_keeps_boxes_that_already_cross_the_image_border(monkeypatch):
    _force_crop(monkeypatch)
    image = Image.new("RGB", (100, 100))
    boxes = _box(90, 90, 110, 110)

    cropped_image, cropped_boxes = augmentation.random_crop(image, boxes)

    assert cropped_image.size == (95, 95)
    np.testing.assert_allclose(cropped_boxes[0, :8], [85, 85, 105, 85, 105, 105, 85, 105])


def test_crop_fallback_keeps_border_crossing_boxes_it_would_cut(monkeypatch):
    _force_crop(monkeypatch)
    image = Image.new("RGB", (100, 100))
    boxes = _box(-10, 20, 10, 30)

    cropped_image, cropped_boxes = augmentation.random_crop(image, boxes)

    assert cropped_image.size == image.size
    np.testing.assert_allclose(cropped_boxes, boxes)