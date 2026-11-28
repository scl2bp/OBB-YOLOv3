# -*- coding: utf-8 -*-
import torch
import numpy as np

def prediction_attributes(num_classes, box_encoding="corners"):
    attributes = {"corners": 11, "rect": 6}
    if box_encoding not in attributes:
        raise ValueError(f"Unsupported box encoding: {box_encoding}")
    return attributes[box_encoding] + num_classes

def rectangular_corners(boxes):
    center = boxes[..., :2]
    cosine = torch.cos(boxes[..., 4])
    sine = torch.sin(boxes[..., 4])
    width = boxes[..., 2:3] * torch.stack((cosine, sine), dim=-1) / 2
    height = boxes[..., 3:4] * torch.stack((-sine, cosine), dim=-1) / 2
    return torch.stack((
        center - width - height,
        center + width - height,
        center + width + height,
        center - width + height,
    ), dim=-2).flatten(start_dim=-2)

def predict_transform(fms, inp_dim, anchors, num_classes, cuda=False, box_encoding="corners"):

    if box_encoding == "rect":
        stride = inp_dim / fms.size(2)
        batch_size = fms.size(0)
        grid_size = fms.size(2)
        num_anchors = len(anchors)
        attributes = prediction_attributes(num_classes, box_encoding)
        prediction = fms.reshape(batch_size, num_anchors, attributes, grid_size, grid_size)
        prediction = prediction.permute(0, 3, 4, 1, 2).reshape(batch_size, -1, attributes)
        grid_y, grid_x = torch.meshgrid(
            torch.arange(grid_size, dtype=fms.dtype, device=fms.device),
            torch.arange(grid_size, dtype=fms.dtype, device=fms.device),
            indexing="ij",
        )
        grid = torch.stack((grid_x, grid_y), dim=-1).reshape(-1, 1, 2)
        grid = grid.expand(-1, num_anchors, -1).reshape(1, -1, 2)
        anchor_sizes = torch.as_tensor(anchors, dtype=fms.dtype, device=fms.device)
        anchor_sizes = anchor_sizes.repeat(grid_size * grid_size, 1).unsqueeze(0)
        centers = (prediction[..., :2].sigmoid() + grid) * stride
        sizes = prediction[..., 2:4].clamp(-8, 8).exp() * anchor_sizes
        boxes = torch.cat((centers, sizes, prediction[..., 4:5]), dim=-1)
        return torch.cat((rectangular_corners(boxes), centers, prediction[..., 5:].sigmoid()), dim=-1)
    if box_encoding != "corners":
        raise ValueError(f"Unsupported box encoding: {box_encoding}")

    stride = inp_dim / fms.size(2)
    batch_size = fms.size(0)
    bbox_attrs = prediction_attributes(num_classes, box_encoding)
    grid_size = fms.size(2)
    anchors = [(a[0]/stride, a[1]/stride) for a in anchors]
    num_anchors = len(anchors)                 
  
    prediction = fms.view(batch_size, bbox_attrs*num_anchors,-1)
    prediction = prediction.transpose(1,2).contiguous()
    prediction = prediction.view(batch_size, -1, bbox_attrs)  
    
    #Sigmoid the  centre_X, centre_Y. and object confidencce  ##0-7  10 conf
    prediction[:,:,8] = torch.sigmoid(prediction[:,:,8])  #?,507
    prediction[:,:,9] = torch.sigmoid(prediction[:,:,9])
    prediction[:,:,10] = torch.sigmoid(prediction[:,:,10])
    
    #Add the center offsets
    grid_len = np.arange(grid_size)
    a, b = np.meshgrid(grid_len,grid_len)
    
    x_offset = torch.as_tensor(a, dtype=fms.dtype, device=fms.device).view(-1,1)
    y_offset = torch.as_tensor(b, dtype=fms.dtype, device=fms.device).view(-1,1) 
   
    x_y_offset = torch.cat((x_offset, y_offset), 1).repeat(1,num_anchors).view(-1,2).unsqueeze(0) 
   
    #log space transform height and the width
    anchors = torch.as_tensor(anchors, dtype=fms.dtype, device=fms.device).repeat(1,4)
    anchors = anchors.repeat(grid_size*grid_size,1).unsqueeze(0)
    
    prediction[...,8:10] += x_y_offset  
    #prediction[...,0:8] = torch.exp(prediction[:,:,0:8])*anchors
    prediction[...,0:8] = prediction[:,:,0:8] * anchors + x_y_offset.repeat(1,1,4)
    #Softmax the class scores
    prediction[...,11: 11 + num_classes] = torch.sigmoid((prediction[:,:, 11 : 11 + num_classes]))
    prediction[...,:10] *= stride 
    
    return prediction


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
    inter_area =    torch.clamp(inter_rect_x2 - inter_rect_x1, min=0) * \
                    torch.clamp(inter_rect_y2 - inter_rect_y1, min=0)
    # Union Area
    b1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    b2_area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)

    iou = inter_area / (b1_area + b2_area - inter_area + 1e-16)
    return iou

def get_target( target, anchors, g_dim, ignore_threshold, num_classes, anchor_groups=None, head_index=0):
    '''
        target:   ?, 50,11
        anchors: scaled anchors.   / stride
        g_dim:  feature map size 13,26,52
        
        return :
            
    
    '''
    bs = target.size(0)
    nA = len(anchors)
    num_classes = num_classes
    
    device = target.device
    obj_mask  = torch.zeros(bs, nA, g_dim, g_dim, dtype=torch.bool, device=device)
    noobj_mask  = torch.ones(bs, nA, g_dim, g_dim, dtype=torch.bool, device=device)
    
    
    tx = torch.zeros(bs, nA, g_dim, g_dim, device=device)
    ty = torch.zeros(bs, nA, g_dim, g_dim, device=device)
    tx1 = torch.zeros(bs, nA, g_dim, g_dim, device=device)
    ty1 = torch.zeros(bs, nA, g_dim, g_dim, device=device)
    tx2 = torch.zeros(bs, nA, g_dim, g_dim, device=device)
    ty2 = torch.zeros(bs, nA, g_dim, g_dim, device=device)
    tx3 = torch.zeros(bs, nA, g_dim, g_dim, device=device)
    ty3 = torch.zeros(bs, nA, g_dim, g_dim, device=device)
    tx4 = torch.zeros(bs, nA, g_dim, g_dim, device=device)
    ty4 = torch.zeros(bs, nA, g_dim, g_dim, device=device)
    tconf = torch.zeros(bs, nA, g_dim, g_dim, device=device)
    #tcls = torch.zeros(bs, nA, g_dim, g_dim, num_classes)
    tcls = torch.zeros(bs, nA, g_dim, g_dim, device=device)
    
    for b in range(bs):
        for t in range(target.shape[1]):
            if target[b, t].sum() == 0:
                break
            # Convert to position relative to box
            gx1 = target[b, t, 0].item() * g_dim
            gy1 = target[b, t, 1].item() * g_dim
            gx2 = target[b, t, 2].item() * g_dim
            gy2 = target[b, t, 3].item() * g_dim
            gx3 = target[b, t, 4].item() * g_dim
            gy3 = target[b, t, 5].item() * g_dim
            gx4 = target[b, t, 6].item() * g_dim
            gy4 = target[b, t, 7].item() * g_dim
            gx = target[b, t, 8].item() * g_dim
            gy = target[b, t, 9].item() * g_dim
            # Get grid box indices
            gi = int(gx)
            gj = int(gy)
            
            gw = max(target[b,t,[0,2,4,6]]).item() * g_dim - min(target[b,t,[0,2,4,6]]).item() * g_dim
            gh = max(target[b,t,[1,3,5,7]]).item() * g_dim - min(target[b,t,[1,3,5,7]]).item() * g_dim
            # Get shape of gt box
            gt_box = torch.tensor([0, 0, gw, gh], dtype=torch.float32, device=device).unsqueeze(0)
            # Get shape of anchor box
            anchor_shapes = torch.cat((
                torch.zeros(nA, 2, device=device),
                torch.as_tensor(anchors, dtype=torch.float32, device=device),
            ), 1)
            # Calculate iou between gt and anchor shapes
            anch_ious = bbox_iou(gt_box, anchor_shapes)

            if anchor_groups is not None:
                all_anchor_shapes = torch.cat((
                    torch.zeros(sum(len(group) for group in anchor_groups), 2, device=device),
                    torch.as_tensor(
                        [anchor for group in anchor_groups for anchor in group],
                        dtype=torch.float32,
                        device=device,
                    ),
                ), 1)
                all_anchor_ious = bbox_iou(gt_box, all_anchor_shapes)
                best_scale = int(torch.argmax(all_anchor_ious).item()) // nA
                if best_scale != head_index:
                    continue

            # Prefer the best anchor that has not already been assigned in this cell.
            anchor_order = torch.argsort(anch_ious, descending=True)
            best_n = int(anchor_order[0].item())
            for anchor_index in anchor_order:
                candidate = int(anchor_index.item())
                if not obj_mask[b, candidate, gj, gi].item():
                    best_n = candidate
                    break
    
            obj_mask[b, best_n, gj, gi] = 1
            noobj_mask[b, best_n, gj, gi] = 0
            noobj_mask[b, anch_ious > ignore_threshold, gj, gi] = 0
            
            
            # Coordinates
            tx[b, best_n, gj, gi] = gx - gi
            ty[b, best_n, gj, gi] = gy - gj

            tx1[b, best_n, gj, gi] = (gx1 - gi) / anchors[best_n][0]
            ty1[b, best_n, gj, gi] = (gy1 - gj) / anchors[best_n][1]
            tx2[b, best_n, gj, gi] = (gx2 - gi) / anchors[best_n][0]
            ty2[b, best_n, gj, gi] = (gy2 - gj) / anchors[best_n][1]
            tx3[b, best_n, gj, gi] = (gx3 - gi) / anchors[best_n][0]
            ty3[b, best_n, gj, gi] = (gy3 - gj) / anchors[best_n][1]
            tx4[b, best_n, gj, gi] = (gx4 - gi) / anchors[best_n][0]
            ty4[b, best_n, gj, gi] = (gy4 - gj) / anchors[best_n][1]
            
            # object
            tconf[b, best_n, gj, gi] = 1
            tcls[b, best_n, gj, gi] = int(target[b, t, 10])
            
    return obj_mask, noobj_mask, tx, ty, tx1, ty1, tx2, ty2,tx3, ty3,tx4, ty4, tconf, tcls   