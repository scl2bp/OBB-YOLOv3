import pytest
import torch

from module.layers import _symmetry_aware_corner_losses, loss_layer
from module.util import get_target, predict_transform, prediction_attributes, rectangular_corners


def _square_target(center: float, size: float, class_id: int) -> list[float]:
    half_size = size / 2
    x1, y1 = center - half_size, center - half_size
    x2, y2 = center + half_size, center + half_size
    return [x1, y1, x2, y1, x2, y2, x1, y2, center, center, class_id]


def test_prediction_attributes_are_explicit_and_validate_encoding() -> None:
    assert prediction_attributes(4, "rect") == 10
    assert prediction_attributes(4, "corners") == 15
    with pytest.raises(ValueError, match="Unsupported box encoding"):
        prediction_attributes(4, "unknown")


def test_rectangular_corners_are_orthogonal_and_rotation_periodic() -> None:
    boxes = torch.tensor([[10.0, 20.0, 8.0, 4.0, 0.7]], requires_grad=True)
    points = rectangular_corners(boxes).reshape(-1, 4, 2)
    edges = points.roll(-1, dims=1) - points

    torch.testing.assert_close((edges[:, 0] * edges[:, 1]).sum(dim=-1), torch.zeros(1), atol=1e-5, rtol=0)
    torch.testing.assert_close(edges[:, 0].norm(dim=-1), torch.tensor([8.0]))
    torch.testing.assert_close(edges[:, 1].norm(dim=-1), torch.tensor([4.0]))
    rotated = rectangular_corners(boxes.detach() + torch.tensor([[0.0, 0.0, 0.0, 0.0, torch.pi]]))
    torch.testing.assert_close(rotated.reshape(-1, 4, 2), points.detach().roll(2, dims=1), atol=1e-5, rtol=0)
    points.square().sum().backward()
    assert boxes.grad is not None and torch.isfinite(boxes.grad).all()


def test_corner_loss_is_invariant_to_equivalent_vertex_orders() -> None:
    box = torch.tensor([[10.0, 20.0, 8.0, 4.0, 0.7]])
    points = rectangular_corners(box).reshape(-1, 4, 2)
    for shift in range(4):
        for flipped in (False, True):
            target = points.roll(shift, dims=1)
            if flipped:
                target = target.flip(dims=(1,))
            assert _symmetry_aware_corner_losses(points.flatten(1), target.flatten(1)).sum().item() == 0

    shifted = (points + 1).flatten(1).requires_grad_()
    loss = _symmetry_aware_corner_losses(shifted, points.flatten(1)).sum()
    loss.backward()
    assert loss.item() > 0
    assert shifted.grad is not None and torch.isfinite(shifted.grad).all()


@pytest.mark.parametrize("grid_size", [4, 8, 16])
def test_rectangular_head_decodes_to_pixel_corners(grid_size: int) -> None:
    anchors = ((24, 16), (15, 21), (11, 11))
    features = torch.zeros((1, 30, grid_size, grid_size))
    decoded = predict_transform(features, 128, anchors, 4, box_encoding="rect")
    center = 128 / grid_size / 2
    expected = torch.tensor([center - 12, center - 8, center + 12, center - 8,
                             center + 12, center + 8, center - 12, center + 8,
                             center, center, 0.5, 0.5, 0.5, 0.5, 0.5])

    assert decoded.shape == (1, grid_size * grid_size * 3, 15)
    torch.testing.assert_close(decoded[0, 0], expected)


@pytest.mark.parametrize("has_target", [False, True])
def test_rectangular_head_loss_has_finite_gradients(has_target: bool) -> None:
    features = torch.zeros((1, 30, 4, 4), requires_grad=True)
    targets = torch.tensor([[_square_target(0.3, 0.2, 1)]]) if has_target else torch.zeros((1, 1, 11))
    layer = loss_layer(((1, 1), (2, 2), (3, 3)), 16, 4, box_encoding="rect")

    losses = layer(features, targets)
    losses[0].backward()

    assert torch.isfinite(losses[0])
    assert torch.isfinite(torch.tensor(losses[1:])).all()
    assert sum(losses[1:]) == pytest.approx(losses[0].item())
    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert features.grad.abs().sum() > 0


@pytest.mark.parametrize("grid_size", [4, 8, 16])
def test_target_corners_round_trip_to_image_pixels(grid_size: int) -> None:
    target = torch.tensor([[[
        0.31, 0.30, 0.49, 0.39, 0.43, 0.51, 0.25, 0.42,
        0.37, 0.405, 1,
    ]]], dtype=torch.float32)
    anchors = ((24, 16), (15, 21), (11, 11))
    stride = 128 / grid_size
    scaled_anchors = [(width / stride, height / stride) for width, height in anchors]
    encoded = get_target(target, scaled_anchors, grid_size, 0.5, 4)
    batch, anchor, row, column = encoded[0].nonzero()[0].tolist()
    features = torch.zeros((1, 45, grid_size, grid_size))
    for channel, values in enumerate(encoded[4:12]):
        features[batch, anchor * 15 + channel, row, column] = values[batch, anchor, row, column]
    for channel, values in enumerate(encoded[2:4], start=8):
        features[batch, anchor * 15 + channel, row, column] = torch.logit(values[batch, anchor, row, column])

    decoded = predict_transform(features, 128, anchors, 4)
    index = (row * grid_size + column) * len(anchors) + anchor

    torch.testing.assert_close(decoded[0, index, :10], target[0, 0, :10] * 128)


def test_same_cell_targets_use_free_anchor_slots_instead_of_overwriting() -> None:
    targets = torch.zeros((1, 2, 11), dtype=torch.float32)
    targets[0, 0] = torch.tensor(_square_target(0.3, 0.2, 0))
    targets[0, 1] = torch.tensor(_square_target(0.3, 0.2, 1))

    obj_mask, _, _, _, _, _, _, _, _, _, _, _, _, classes = get_target(
        targets,
        anchors=((1, 1), (2, 2), (3, 3)),
        g_dim=4,
        ignore_threshold=0.5,
        num_classes=4,
    )

    assert obj_mask[0, :, 1, 1].sum().item() == 2
    assert classes[0, 0, 1, 1].item() == 0
    assert classes[0, 1, 1, 1].item() == 1


def test_target_is_assigned_to_only_its_best_matching_scale() -> None:
    target = torch.tensor([[_square_target(0.3, 0.2, 0)]], dtype=torch.float32)
    anchor_groups = (
        ((2, 2), (2, 2), (2, 2)),
        ((1, 1), (1, 1), (1, 1)),
        ((0.5, 0.5), (0.5, 0.5), (0.5, 0.5)),
    )

    assignments = [
        get_target(
            target,
            anchors=anchor_groups[head_index],
            g_dim=4,
            ignore_threshold=0.5,
            num_classes=4,
            anchor_groups=anchor_groups,
            head_index=head_index,
        )[0].sum().item()
        for head_index in range(len(anchor_groups))
    ]

    assert assignments == [0, 1, 0]


def test_anchor_matching_is_independent_of_head_stride() -> None:
    target = torch.tensor([[_square_target(0.5, 7.3 / 128, 0)]], dtype=torch.float32)
    pixel_anchor_groups = (
        ((10, 10), (10, 10), (10, 10)),
        ((5, 5), (5, 5), (5, 5)),
        ((2, 2), (2, 2), (2, 2)),
    )
    assignments = []
    for head_index, stride in enumerate((32, 16, 8)):
        anchor_groups = [
            [(width / stride, height / stride) for width, height in group]
            for group in pixel_anchor_groups
        ]
        assignments.append(get_target(
            target,
            anchors=anchor_groups[head_index],
            g_dim=128 // stride,
            ignore_threshold=0.5,
            num_classes=4,
            anchor_groups=anchor_groups,
            head_index=head_index,
        )[0].sum().item())

    assert assignments == [1, 0, 0]


def test_loss_is_finite_when_a_head_has_no_positive_targets() -> None:
    features = torch.zeros((1, 45, 4, 4), requires_grad=True)
    targets = torch.zeros((1, 1, 11))
    layer = loss_layer(((1, 1), (2, 2), (3, 3)), 16, 4)

    losses = layer(features, targets)
    losses[0].backward()

    assert torch.isfinite(losses[0]).item()
    assert torch.isfinite(torch.tensor(losses[1:])).all()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
    assert features.grad.abs().sum() > 0


def test_loss_is_finite_when_all_anchor_slots_are_positive() -> None:
    features = torch.zeros((1, 45, 1, 1), requires_grad=True)
    targets = torch.tensor([[_square_target(0.5, 0.2, class_id) for class_id in range(3)]])
    layer = loss_layer(((1, 1), (1, 1), (1, 1)), 4, 4)

    losses = layer(features, targets)
    losses[0].backward()

    assert torch.isfinite(losses[0]).item()
    assert torch.isfinite(torch.tensor(losses[1:])).all()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
    assert features.grad.abs().sum() > 0


def test_class_loss_matches_independent_sigmoid_scores() -> None:
    features = torch.zeros((1, 45, 4, 4), requires_grad=True)
    targets = torch.tensor([[_square_target(0.3, 0.2, 1)]])
    layer = loss_layer(((1, 1), (2, 2), (3, 3)), 16, 4)

    losses = layer(features, targets)

    assert losses[-1] == pytest.approx(torch.log(torch.tensor(2.0)).item())