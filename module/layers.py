# -*- coding: utf-8 -*-

# -*- coding: utf-8 -*-
"""
Created on Wed Jul 25 16:47:03 2018

@author: 60236
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .util import predict_transform, get_target, prediction_attributes, rectangular_corners

def _masked_loss(loss_fn, predictions, targets, mask):
    selected = predictions[mask]
    if selected.numel() == 0:
        return selected.sum()
    return loss_fn(selected, targets[mask])

def _symmetry_aware_corner_losses(predictions, targets):
    if predictions.numel() == 0:
        return predictions.sum().expand(8)
    predicted_points = predictions.reshape(-1, 4, 2)
    target_points = targets.reshape(-1, 4, 2)
    variants = [target_points.roll(shift, dims=1) for shift in range(4)]
    variants += [points.flip(dims=(1,)) for points in variants]
    distances = [
        F.smooth_l1_loss(predicted_points, points, reduction="none")
        for points in variants
    ]
    distances = torch.stack(distances, dim=1)
    best = distances.sum(dim=(2, 3)).argmin(dim=1)
    return distances[torch.arange(len(best), device=best.device), best].mean(dim=0).reshape(8)

class conv_bn(nn.Module):
    def __init__(self,in_planes, planes, kernel=3, stride=1, padding=1,bias=False):
        super().__init__()
        self.conv = nn.Conv2d(in_planes,planes,kernel_size=kernel,stride=stride,padding=padding,bias=bias)
        self.bn = nn.BatchNorm2d(planes, momentum=0.01, eps=1e-05, affine=True)
    def forward(self,x):
        return F.leaky_relu(self.bn(self.conv(x)), negative_slope=0.1, inplace=True)
    
    
class DarknetBlock(nn.Module):  
    def __init__(self,in_planes):
        super().__init__()
        mid_ch = in_planes // 2
        self.conv1 = conv_bn(in_planes,mid_ch, kernel=1,stride=1,padding=0)
        self.conv2 = conv_bn(mid_ch,in_planes,kernel=3,stride=1,padding=1)
    def forward(self,x):
        out = self.conv1(x)
        out = self.conv2(out)
        return out + x
    
class detect_layer(nn.Module):
    def __init__(self,anchors, input_dim, num_classes,use_cuda=True,box_encoding="corners"):
        super(detect_layer,self).__init__()
        self.anchors = anchors
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.use_cuda = use_cuda
        self.box_encoding = box_encoding
    def forward(self, x,y,z):
        prediction_x = predict_transform(x, self.input_dim, self.anchors[0], self.num_classes, self.use_cuda, self.box_encoding)
        prediction_y = predict_transform(y, self.input_dim, self.anchors[1], self.num_classes, self.use_cuda, self.box_encoding)
        prediction_z = predict_transform(z, self.input_dim, self.anchors[2], self.num_classes, self.use_cuda, self.box_encoding)
        prediction = torch.cat((prediction_x, prediction_y, prediction_z), 1) #1,10647,85
        return prediction
    
class loss_layer(nn.Module):
    def __init__(self, anchors, img_size, num_classes, anchor_groups=None, head_index=0, box_encoding="corners"):
        super(loss_layer, self).__init__()
        self.anchors = anchors
        self.num_anchors = len(anchors)
        self.num_classes = num_classes
        self.anchor_groups = anchor_groups
        self.head_index = head_index
        self.box_encoding = box_encoding
        self.bbox_attrs = prediction_attributes(num_classes, box_encoding)
        
        self.ignore_threshold = 0.5
        self.lambda_xy = 1.
        self.lambda_coors = 3.
        self.lambda_conf = 5.0
        self.lambda_cls = 1.0

        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCELoss()
        self.class_loss = nn.BCEWithLogitsLoss()
        self.smmoth_l1_loss = nn.SmoothL1Loss()
        
        self.img_size = img_size
        
    def forward(self, fms, targets):
        if self.box_encoding == "rect":
            return self._forward_rect(fms, targets)
        bs = fms.size(0)
        fm_size = fms.size(2)
        stride = self.img_size / fm_size
        scaled_anchors = [(a_w / stride, a_h / stride) for a_w, a_h in self.anchors]
       
        prediction = fms.view(bs,  self.num_anchors, 
                                self.bbox_attrs, fm_size, fm_size).permute(0, 1, 3, 4, 2).contiguous()
        
        # Get outputs
        x = torch.sigmoid(prediction[..., 8])          # Center x
        y = torch.sigmoid(prediction[..., 9])          # Center y
        
        x1 = prediction[..., 0]
        y1 = prediction[..., 1]
        x2 = prediction[..., 2]
        y2 = prediction[..., 3]
        x3 = prediction[..., 4]
        y3 = prediction[..., 5]
        x4 = prediction[..., 6]
        y4 = prediction[..., 7]

        conf = torch.sigmoid(prediction[..., 10])       # Conf
        pred_cls = prediction[..., 11:] # Cls pred.
        
      
            #  build target
        scaled_anchor_groups = [
            [(anchor_width / stride, anchor_height / stride) for anchor_width, anchor_height in group]
            for group in self.anchor_groups
        ] if self.anchor_groups is not None else None
        obj_mask, noobj_mask, tx, ty, tx1, ty1, tx2, ty2,tx3, ty3,tx4, ty4, tconf, tcls = get_target(
            targets,
            scaled_anchors,
            fm_size,
            self.ignore_threshold,
            self.num_classes,
            anchor_groups=scaled_anchor_groups,
            head_index=self.head_index,
        )
      
        device = fms.device
        tx, ty = tx.to(device), ty.to(device)
        tx1, ty1, tx2, ty2, tx3, ty3, tx4, ty4 = (
            tx1.to(device), ty1.to(device), tx2.to(device), ty2.to(device),
            tx3.to(device), ty3.to(device), tx4.to(device), ty4.to(device)
        )
        tconf, tcls = tconf.to(device), tcls.long().to(device)
                                          

        loss_x = _masked_loss(self.mse_loss, x, tx, obj_mask) * self.lambda_xy
        loss_y = _masked_loss(self.mse_loss, y, ty, obj_mask) * self.lambda_xy
        
        
        loss_x1 = _masked_loss(self.smmoth_l1_loss, x1, tx1, obj_mask) * self.lambda_coors
        loss_y1 = _masked_loss(self.smmoth_l1_loss, y1, ty1, obj_mask) * self.lambda_coors
        loss_x2 = _masked_loss(self.smmoth_l1_loss, x2, tx2, obj_mask) * self.lambda_coors
        loss_y2 = _masked_loss(self.smmoth_l1_loss, y2, ty2, obj_mask) * self.lambda_coors
        loss_x3 = _masked_loss(self.smmoth_l1_loss, x3, tx3, obj_mask) * self.lambda_coors
        loss_y3 = _masked_loss(self.smmoth_l1_loss, y3, ty3, obj_mask) * self.lambda_coors
        loss_x4 = _masked_loss(self.smmoth_l1_loss, x4, tx4, obj_mask) * self.lambda_coors
        loss_y4 = _masked_loss(self.smmoth_l1_loss, y4, ty4, obj_mask) * self.lambda_coors
        
        loss_conf = _masked_loss(self.bce_loss, conf, tconf, obj_mask) +\
                _masked_loss(self.bce_loss, conf, tconf, noobj_mask)
        
        class_targets = F.one_hot(tcls, num_classes=self.num_classes).to(dtype=pred_cls.dtype)
        loss_cls = _masked_loss(self.class_loss, pred_cls, class_targets, obj_mask) * self.lambda_cls
        
        loss = loss_x  + loss_y  + loss_x1  + loss_y1 + loss_x2 + loss_y2 + loss_x3 + loss_y3 + loss_x4 + loss_y4 + loss_conf  + loss_cls 

        return tuple((loss, loss_x.item(), loss_y.item(), loss_x1.item(),\
                loss_y1.item(), loss_x2.item(),loss_y2.item(),loss_x3.item(),loss_y3.item(),loss_x4.item(), loss_y4.item(), loss_conf.item(), loss_cls.item() ))

    def _forward_rect(self, fms, targets):
        batch_size = fms.size(0)
        grid_size = fms.size(2)
        stride = self.img_size / grid_size
        scaled_anchors = [(width / stride, height / stride) for width, height in self.anchors]
        scaled_groups = [
            [(width / stride, height / stride) for width, height in group]
            for group in self.anchor_groups
        ] if self.anchor_groups is not None else None
        prediction = fms.reshape(batch_size, self.num_anchors, self.bbox_attrs, grid_size, grid_size)
        prediction = prediction.permute(0, 1, 3, 4, 2).contiguous()
        obj_mask, noobj_mask, tx, ty, *encoded = get_target(
            targets, scaled_anchors, grid_size, self.ignore_threshold, self.num_classes,
            anchor_groups=scaled_groups, head_index=self.head_index,
        )
        corner_targets = torch.stack(encoded[:8], dim=-1)[obj_mask]
        confidence_targets, class_targets = encoded[8:]
        positive = prediction[obj_mask]
        anchor_sizes = torch.as_tensor(scaled_anchors, dtype=fms.dtype, device=fms.device)
        anchor_sizes = anchor_sizes[obj_mask.nonzero(as_tuple=True)[1]]
        centers = positive[:, :2].sigmoid()
        sizes = positive[:, 2:4].clamp(-8, 8).exp() * anchor_sizes
        boxes = torch.cat((centers, sizes, positive[:, 4:5]), dim=-1)
        predicted_corners = rectangular_corners(boxes)
        target_corners = corner_targets * anchor_sizes.repeat(1, 4)
        scale = anchor_sizes.prod(dim=-1, keepdim=True).sqrt()
        loss_corners = _symmetry_aware_corner_losses(predicted_corners / scale, target_corners / scale) * self.lambda_coors
        loss_box = loss_corners.sum()
        loss_x = _masked_loss(self.mse_loss, prediction[..., 0].sigmoid(), tx, obj_mask) * self.lambda_xy
        loss_y = _masked_loss(self.mse_loss, prediction[..., 1].sigmoid(), ty, obj_mask) * self.lambda_xy
        confidence = prediction[..., 5].sigmoid()
        loss_conf = _masked_loss(self.bce_loss, confidence, confidence_targets, obj_mask) + \
            _masked_loss(self.bce_loss, confidence, confidence_targets, noobj_mask)
        class_targets = F.one_hot(class_targets.long(), num_classes=self.num_classes).to(dtype=fms.dtype)
        loss_cls = _masked_loss(self.class_loss, prediction[..., 6:], class_targets, obj_mask) * self.lambda_cls
        loss = loss_box + loss_x + loss_y + loss_conf + loss_cls
        return (loss, loss_x.item(), loss_y.item(), *loss_corners.detach().tolist(), loss_conf.item(), loss_cls.item())
        
        


