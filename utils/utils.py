'''Contains utility functions used by train/eval code.
'''
import torch
from torchvision.utils import make_grid
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import cv2

def dice_loss(pred, target, eps=1e-6):
    # pred: (N, C, H, W) after softmax
    pred = torch.softmax(pred, dim=1)
    N, C, H, W = pred.shape
    pred = pred.permute(0, 2, 3, 1).reshape(-1, C)  # (N*H*W, C)
    target = target.view(-1).long()                        # (N*H*W,)
    target_onehot = F.one_hot(target, num_classes=C).float()

    inter = torch.sum(pred * target_onehot)
    union = torch.sum(pred) + torch.sum(target_onehot)
    return 1 - (2 * inter + eps) / (union + eps)


def rgb_to_binary(img):
    # Convert to grayscale
    gray = np.dot(img[..., :3], [0.2989, 0.5870, 0.1140])

    # Apply threshold to convert to binary
    binary = np.where(gray > 1, 1, 0)

    return binary

def flowToColor(flow, normalize=True, info=None, flow_mag_max=None):
    """Convert flow to viewable image, using color hue to encode flow vector orientation, and color saturation to
    encode vector length. This is similar to the OpenCV tutorial on dense optical flow, except that they map vector
    length to the value plane of the HSV color model, instead of the saturation plane, as we do here.
    Args:
        flow: optical flow
        normalize: Normalize flow to 0..255
        info: Text to superimpose on image (typically, the epe for the predicted flow)
        flow_mag_max: Max flow to map to 255
    Returns:
        img: viewable representation of the dense optical flow in RGB format
        flow_avg: optionally, also return average flow magnitude
    Ref:
        - OpenCV 3.0.0-dev documentation » OpenCV-Python Tutorials » Video Analysis »
        https://docs.opencv.org/3.0-beta/doc/py_tutorials/py_video/py_lucas_kanade/py_lucas_kanade.html
    """
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    flow_magnitude, flow_angle = cv2.cartToPolar(flow[..., 0].astype(np.float32), flow[..., 1].astype(np.float32))

    # A couple times, we've gotten NaNs out of the above...
    nans = np.isnan(flow_magnitude)
    if np.any(nans):
        nans = np.where(nans)
        flow_magnitude[nans] = 0.

    # Normalize
    hsv[..., 0] = flow_angle * 180 / np.pi / 2
    if normalize is True:
        if flow_mag_max is None:
            hsv[..., 1] = cv2.normalize(flow_magnitude, None, 0, 255, cv2.NORM_MINMAX)
        else:
            hsv[..., 1] = flow_magnitude * 255 / flow_mag_max
    else:
        hsv[..., 1] = flow_magnitude
    hsv[..., 2] = 255
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # Add text to the image, if requested
    if info is not None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, info, (20, 20), font, 0.8, (0, 0, 0), 2, cv2.LINE_AA)

    return img

def flow_to_rgb(flows):
    '''converts a refractive flow array into an RGB image tensor.
        Note that if you want to convert a .flo file to an RGB image tensor,
        you need to use function flow_loader first.
    '''

    if torch.is_tensor(flows):
        flows = flows.numpy()
    if len(flows.shape) == 4:
        if flows.shape[1] == 2:
            flows = flows.transpose((0, 2, 3, 1))

        B, H, W, _ = flows.shape

        img_list = []

        for index in range(B):
            rgb = flowToColor(flows[index])
            img_list.append(rgb)

        rgb_img = torch.tensor(np.stack(img_list), dtype=torch.uint8).permute((0, 3, 1, 2))

    elif len(flows.shape) == 3:
        if flows.shape[0] == 2:
            flows = flows.transpose((1, 2, 0))
        H, W, _ = flows.shape
        rgb = flowToColor(flows)

        rgb_img = torch.tensor(rgb, dtype=torch.uint8).permute((2, 0, 1))

    else:
        raise ValueError("Incorrect flow shape :{}".format(flows.shape))

    return rgb_img


def label_to_rgb(label):
    '''Output RGB visualizations of the outlines' labels

    The labels of outlines have 3 classes: Background, Depth Outlines, Surface Normal Outlines which are mapped to
    Red, Green and Blue respectively.

    Args:
        label (torch.Tensor): Shape: (batchSize, 1, height, width). Each pixel contains an int with value of class.

    Returns:
        torch.Tensor: Shape (no. of images, 3, height, width): RGB representation of the labels
    '''
    if len(label.shape) == 4:
        # Shape: (batchSize, 1, height, width)
        rgbArray = torch.zeros((label.shape[0], 3, label.shape[2], label.shape[3]), dtype=torch.float)
        rgbArray[:, 0, :, :][label[:, 0, :, :] == 0] = 255
        rgbArray[:, 1, :, :][label[:, 0, :, :] == 1] = 255
        rgbArray[:, 2, :, :][label[:, 0, :, :] == 2] = 255
    if len(label.shape) == 3:
        # Shape: (1, height, width)
        rgbArray = torch.zeros((3, label.shape[1], label.shape[2]), dtype=torch.float)
        rgbArray[0, :, :][label[0, :, :] == 0] = 255
        rgbArray[1, :, :][label[0, :, :] == 1] = 255
        rgbArray[2, :, :][label[0, :, :] == 2] = 255

    return rgbArray


def create_grid_image(inputs, outputs,out_flow, labels, flow,max_num_images_to_save=3):
    '''Make a grid of images for display purposes
    Size of grid is (3, N, 3), where each coloum belongs to input, output, label resp

    Args:
        inputs (Tensor): Batch Tensor of shape (B x C x H x W)
        outputs (Tensor): Batch Tensor of shape (B x H x W)
        labels (Tensor): Batch Tensor of shape (B x C x H x W)
        max_num_images_to_save (int, optional): Defaults to 3. Out of the given tensors, chooses a
            max number of imaged to put in grid

    Returns:
        numpy.ndarray: A numpy array with of input images arranged in a grid
    '''

    img_tensor = inputs[:max_num_images_to_save]
    r = torch.clamp(img_tensor[:, 0], 0.0, 1.0)  # 获取R通道
    g = torch.clamp(img_tensor[:, 1], 0.0, 1.0)  # 获取G通道
    b = torch.clamp(img_tensor[:, 2], 0.0, 1.0)  # 获取B通道

    # 转换并赋值回去
    img_tensor[:, 0] = torch.round(r * 255)
    img_tensor[:, 1] = torch.round(g * 255)
    img_tensor[:, 2] = torch.round(b * 255)

# 转换为 uint8 类型
    img_tensor = img_tensor.to(torch.uint8)
    output_tensor = torch.unsqueeze(torch.max(outputs[:max_num_images_to_save], 1)[1].float(), 1)
    output_tensor_rgb = label_to_rgb(output_tensor)
    label_tensor = labels[:max_num_images_to_save]
    label_tensor_rgb = label_to_rgb(label_tensor)

    flow_tensor = flow[:max_num_images_to_save]
    out_flow_tensor = out_flow[:max_num_images_to_save]

    images = torch.cat((img_tensor, output_tensor_rgb,out_flow_tensor, label_tensor_rgb,flow_tensor), dim=3)
    grid_image = make_grid(images, 1, normalize=True, scale_each=True)

    return grid_image


def cross_entropy2d(logit, target, ignore_index=255, weight=None, batch_average=False):
    """
    The loss is

    .. math::
        \sum_{i=1}^{\\infty} x_{i}

        `(minibatch, C, d_1, d_2, ..., d_K)`

    Args:
        logit (Tensor): Output of network
        target (Tensor): Ground Truth
        ignore_index (int, optional): Defaults to 255. The pixels with this labels do not contribute to loss
        weight (List, optional): Defaults to None. Weight assigned to each class
        batch_average (bool, optional): Defaults to True. Whether to consider the loss of each element in the batch.

    Returns:
        Float: The value of loss.
    """

    n, c, h, w = logit.shape
    target = target.squeeze(1)

    if weight is None:
        criterion = nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_index, reduction='mean')
    else:
        criterion = nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_index, reduction='mean')

    loss = criterion(logit, target.long())

    if batch_average:
        loss /= n

    dice=dice_loss(logit, target)

    return loss+dice


def FocalLoss(logit, target, weight, gamma=2, alpha=0.5, ignore_index=255, size_average=True, batch_average=True):
    
    n, c, h, w = logit.shape
    target = target.squeeze(1)
    criterion = nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_index,
                                    reduction='sum')

    logpt = -criterion(logit, target.long())
    pt = torch.exp(logpt)
    if alpha is not None:
        logpt *= alpha
    loss = -((1 - pt) ** gamma) * logpt

    if batch_average:
        loss /= n

    return loss

def get_iou(pred, gt, n_classes=21):
    total_iou = 0.0
    per_class_iou = [0] * n_classes
    num_images_per_class = [0] * n_classes
    for i in range(len(pred)):
        pred_tmp = pred[i]
        gt_tmp = gt[i]

        intersect = [0] * n_classes
        union = [0] * n_classes
        iou_per_class = [0] * n_classes
        for j in range(n_classes):
            pred_inds = pred_tmp == j
            target_inds = gt_tmp == j

            intersect[j] += (pred_inds & target_inds).sum().item()
            union[j] += (pred_inds | target_inds).sum().item()

            if union[j] == 0:
                iou_per_class[j]=-1  # 或者 -1，表示该类没出现
            else:
                iou_per_class[j]= intersect[j] / union[j]
            '''
            match = (pred_tmp == j).type(torch.uint8) + (gt_tmp == j).type(torch.uint8)

            it = torch.sum(match == 2).item()
            un = torch.sum(match > 0).item()

            intersect[j] += it
            union[j] += un

            if union[j] == 0:
                iou_per_class[j] = -1

            else:
                iou_per_class[j] = intersect[j] / union[j]
                # print('IoU for class %d is %f'%(j, iou_per_class[j]))
         '''
        iou = []
        for k in range(n_classes):
            if union[k] == 0:
                continue
            iou.append(intersect[k] / union[k])

        for k in range(n_classes):
            if iou_per_class[k] == -1:
                continue
            else:
                per_class_iou[k] += iou_per_class[k]
                num_images_per_class[k] += 1

        img_iou = (sum(iou) / len(iou))
        total_iou += img_iou
    # print('class iou:', per_class_iou)
    # print('images per class:', num_images_per_class)
    return total_iou, per_class_iou, num_images_per_class


def lr_poly(base_lr, iter_, max_iter=100, power=0.9):
    return base_lr * ((1 - float(iter_) / max_iter) ** power)


def img_clip(img):
    if len(img.shape) == 3:
        h, w, c = img.shape
        if h == w:
            clipped_img = img
        elif h > w:
            clip_size = h - w
            clipped_img = img[clip_size//2: h - clip_size//2, :, :]
        else:
            clip_size = w - h
            clipped_img = img[:, clip_size//2: w - clip_size//2, :]
    else:
        h, w = img.shape
        if h == w:
            clipped_img = img
        elif h > w:
            clip_size = h - w
            clipped_img = img[clip_size//2: h - clip_size//2, :]
        else:
            clip_size = w - h
            clipped_img = img[:, clip_size//2: w - clip_size//2]

    return clipped_img