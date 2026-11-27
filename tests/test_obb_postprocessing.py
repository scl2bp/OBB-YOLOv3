import pytest
import torch

from utils.utils import non_max_suppression


def _prediction(boxes, objectness=0.9, class_scores=(0.1, 0.1, 0.1, 0.9)):
    rows = [
        [*box, 0.5, 0.5, objectness, *class_scores]
        for box in boxes
    ]
    return torch.tensor([rows], dtype=torch.float32)


def test_non_max_suppression_uses_all_class_scores_after_objectness() -> None:
    box = [0, 0, 10, 0, 10, 10, 0, 10]

    detections = non_max_suppression(_prediction([box]), 4, conf_thres=0.5)[0]

    assert detections is not None
    assert detections[0, 10].item() == 3
    assert detections[0, 8].item() == pytest.approx(0.9)
    assert detections[0, 9].item() == pytest.approx(0.9)
    assert detections.shape[1] == 15


def test_non_max_suppression_thresholds_combined_object_and_class_score() -> None:
    box = [0, 0, 10, 0, 10, 10, 0, 10]

    detections = non_max_suppression(
        _prediction([box], objectness=0.8, class_scores=(0.2, 0.1, 0.1, 0.1)),
        4,
        conf_thres=0.3,
    )

    assert detections == [None]


def test_rotated_nms_keeps_low_polygon_iou_boxes_with_overlapping_envelopes() -> None:
    boxes = [
        [10, 5, 15, 10, 10, 15, 5, 10],
        [16, 5, 21, 10, 16, 15, 11, 10],
    ]

    detections = non_max_suppression(_prediction(boxes), 4, conf_thres=0.5, nms_thres=0.1)[0]

    assert detections is not None
    assert detections.shape[0] == 2