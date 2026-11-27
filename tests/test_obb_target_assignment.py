import torch

from module.util import get_target


def _square_target(center: float, size: float, class_id: int) -> list[float]:
    half_size = size / 2
    x1, y1 = center - half_size, center - half_size
    x2, y2 = center + half_size, center + half_size
    return [x1, y1, x2, y1, x2, y2, x1, y2, center, center, class_id]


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