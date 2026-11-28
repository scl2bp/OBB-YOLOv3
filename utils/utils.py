# -*- coding: utf-8 -*-

# -*- coding: utf-8 -*-
"""
Created on Wed Jul 25 16:49:30 2018

@author: 60236
"""

import numpy as np
import torch
import cv2


def load_classes(path):
    """
    Loads class labels at 'path'
    """
    fp = open(path, "r")
    names = fp.read().split("\n")[:-1]
    return names

def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm2d') != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)

def change_box_order(boxes, order):
    '''Change box order between (xmin,ymin,xmax,ymax) and (xcenter,ycenter,width,height).

    Args:
      boxes: (tensor) bounding boxes, sized [N,4].
      order: (str) either 'xyxy2xywh' or 'xywh2xyxy'.
      boxes: (tensor) bounding boxes, sized [N,8]

    Returns:
      (tensor) converted bounding boxes, sized [N,4].
    '''
    assert order in ['xyxy2xywh','xywh2xyxy','xiyi2xyxy']
    
    if order == 'xyxy2xywh':
        a = boxes[:,:2]
        b = boxes[:,2:]
        return torch.cat([(a+b)/2,b-a+1], 1)
    elif order == 'xywh2xyxy':
        a = boxes[:,:2]
        b = boxes[:,2:]
        return torch.cat([a-b/2,a+b/2], 1)
    else:
        num_ = boxes.shape[0]
        tmp = torch.zeros(num_,4)
        for i in range(num_):
            cur_8bit = boxes[i].cpu().numpy().reshape(-1,2)
            boxes_xywh = cv2.boundingRect(cur_8bit)
#            boxes_xywh = torch.from_numpy(boxes_xywh)
            tmp[i][0] = boxes_xywh[0]
            tmp[i][1] = boxes_xywh[1]
            tmp[i][2] = boxes_xywh[0] + boxes_xywh[2]
            tmp[i][3] = boxes_xywh[1] + boxes_xywh[3]
        return tmp

def bbox_iou(box1, box2, x1y1x2y2=True):
    """
    Returns the IoU of two bounding boxes
    """
    if not x1y1x2y2:
        # Transform from center and width to exact coordinates
        b1_x1, b1_x2 = box1[:, 0] - box1[:, 2] / 2, box1[:, 0] + box1[:, 2] / 2
        b1_y1, b1_y2 = box1[:, 1] - box1[:, 3] / 2, box1[:, 1] + box1[:, 3] / 2
        b2_x1, b2_x2 = box2[:, 0] - box2[:, 2] / 2, box2[:, 0] + box2[:, 2] / 2
        b2_y1, b2_y2 = box2[:, 1] - box2[:, 3] / 2, box2[:, 1] + box2[:, 3] / 2
    else:
        # Get the coordinates of bounding boxes
        b1_x1, b1_y1, b1_x2, b1_y2 = box1[:,0], box1[:,1], box1[:,2], box1[:,3]
        b2_x1, b2_y1, b2_x2, b2_y2 = box2[:,0], box2[:,1], box2[:,2], box2[:,3]

    # get the corrdinates of the intersection rectangle
    inter_rect_x1 =  torch.max(b1_x1, b2_x1)
    inter_rect_y1 =  torch.max(b1_y1, b2_y1)
    inter_rect_x2 =  torch.min(b1_x2, b2_x2)
    inter_rect_y2 =  torch.min(b1_y2, b2_y2)
    # Intersection area
    inter_area =    torch.clamp(inter_rect_x2 - inter_rect_x1 + 1, min=0) * \
                    torch.clamp(inter_rect_y2 - inter_rect_y1 + 1, min=0)
    # Union Area
    b1_area = (b1_x2 - b1_x1 + 1) * (b1_y2 - b1_y1 + 1)
    b2_area = (b2_x2 - b2_x1 + 1) * (b2_y2 - b2_y1 + 1)

    iou = inter_area / (b1_area + b2_area - inter_area + 1e-16)
    return iou
    
def bbox_iou_numpy(box1, box2):
    """Computes IoU between bounding boxes.
    Parameters
    ----------
    box1 : ndarray
        (N, 4) shaped array with bboxes
    box2 : ndarray
        (M, 4) shaped array with bboxes
    Returns
    -------
    : ndarray
        (N, M) shaped array with IoUs
    """
    area = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])

    iw = np.minimum(np.expand_dims(box1[:, 2], axis=1), box2[:, 2]) - np.maximum(
        np.expand_dims(box1[:, 0], 1), box2[:, 0]
    )
    ih = np.minimum(np.expand_dims(box1[:, 3], axis=1), box2[:, 3]) - np.maximum(
        np.expand_dims(box1[:, 1], 1), box2[:, 1]
    )

    iw = np.maximum(iw, 0)
    ih = np.maximum(ih, 0)

    ua = np.expand_dims((box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1]), axis=1) + area - iw * ih

    ua = np.maximum(ua, np.finfo(float).eps)

    intersection = iw * ih

    return intersection / ua

def _polygon_iou(box1, box2):
    if torch.is_tensor(box1):
        box1 = box1.detach().cpu().numpy()
    if torch.is_tensor(box2):
        box2 = box2.detach().cpu().numpy()
    polygon1 = cv2.convexHull(np.asarray(box1, dtype=np.float32).reshape(-1, 1, 2))
    polygon2 = cv2.convexHull(np.asarray(box2, dtype=np.float32).reshape(-1, 1, 2))
    area1 = cv2.contourArea(polygon1)
    area2 = cv2.contourArea(polygon2)
    if area1 <= 0 or area2 <= 0:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(polygon1, polygon2)
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0.0


def non_max_suppression(prediction, num_classes, conf_thres=0.5, nms_thres=0.4, max_det=None):
    output = [None] * len(prediction)

    for image_i, image_pred in enumerate(prediction):
        class_scores = image_pred[:, 11:11 + num_classes]
        class_conf, class_pred = torch.max(class_scores, 1, keepdim=True)
        scores = image_pred[:, 10:11] * class_conf
        conf_mask = scores[:, 0] >= conf_thres
        if not conf_mask.any():
            continue

        detections = torch.cat((
            image_pred[conf_mask, :8],
            image_pred[conf_mask, 10:11],
            class_conf[conf_mask].float(),
            class_pred[conf_mask].float(),
        ), 1)

        for class_id in detections[:, 10].unique():
            detections_class = detections[detections[:, 10] == class_id]
            combined_scores = detections_class[:, 8] * detections_class[:, 9]
            detections_class = detections_class[torch.argsort(combined_scores, descending=True)]

            keep_indices = list(range(detections_class.size(0)))
            max_detections = []
            while keep_indices:
                selected_index = keep_indices.pop(0)
                selected = detections_class[selected_index]
                max_detections.append(selected.unsqueeze(0))
                keep_indices = [
                    index for index in keep_indices
                    if _polygon_iou(selected[:8], detections_class[index, :8]) < nms_thres
                ]

            detections_class = torch.cat(max_detections)
            boxes_4bit = change_box_order(detections_class[:, :8], order='xiyi2xyxy')
            detections_class = torch.cat((detections_class, boxes_4bit.to(detections_class.device)), 1)
            output[image_i] = (
                detections_class
                if output[image_i] is None
                else torch.cat((output[image_i], detections_class))
            )
        if max_det is not None and output[image_i] is not None and len(output[image_i]) > max_det:
            scores = output[image_i][:, 8] * output[image_i][:, 9]
            output[image_i] = output[image_i][torch.argsort(scores, descending=True)[:max_det]]
    return output
        


def compute_ap(recall, precision):
    """ Compute the average precision, given the recall and precision curves.
    Code originally from https://github.com/rbgirshick/py-faster-rcnn.
    # Arguments
        recall:    The recall curve (list).
        precision: The precision curve (list).
    # Returns
        The average precision as computed in py-faster-rcnn.
    """
    # correct AP calculation
    # first append sentinel values at the end
    mrec = np.concatenate(([0.], recall, [1.]))
    mpre = np.concatenate(([0.], precision, [0.]))
    
    # compute the precision envelope
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

    # to calculate area under PR curve, look for points
    # where X axis (recall) changes value
    i = np.where(mrec[1:] != mrec[:-1])[0]

    # and sum (\Delta recall) * prec
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    return ap