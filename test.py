import argparse
import os
import cv2
import numpy as np
import torch
import oyaml
from attrdict import AttrDict
from imgaug import augmenters as iaa
from modeling import deeplab
from utils import utils  # 复用原代码中的工具函数（如flow_to_rgb、图像后处理等）
from torch.utils.data import DataLoader
import dataloader
from tqdm import tqdm
from torchvision.utils import save_image

def load_config(config_path):
    """加载配置文件（复用训练代码的配置逻辑）"""
    with open(config_path) as fd:
        config_yaml = oyaml.safe_load(fd)
    return AttrDict(config_yaml), config_yaml


def build_model(config, checkpoint_path, device):
    """构建模型并加载训练好的权重"""
    # 1. 初始化模型（与训练时的模型结构完全一致）
    if config.train.model == 'deeplab_xception':
        model = deeplab.DeepLab(
            num_classes=config.train.numClasses,
            backbone='xception',
            sync_bn=True,
            freeze_bn=False
        )
    elif config.train.model == 'deeplab_resnet':
        model = deeplab.DeepLab(
            num_classes=config.train.numClasses,
            backbone='resnet',
            sync_bn=True,
            freeze_bn=False
        )
    elif config.train.model == 'drn':
        model = deeplab.DeepLab(
            num_classes=config.train.numClasses,
            backbone='drn',
            sync_bn=True,
            freeze_bn=False
        )
    else:
        raise ValueError(f"不支持的模型类型: {config.train.model}")

    # 2. 加载 checkpoint（支持训练时保存的多种权重格式）
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    # 去掉所有键的 'module.' 前缀
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v  # 去掉前7个字符（'module.'）
        else:
            new_state_dict[k] = v
    # 再加载处理后的权重
    model.load_state_dict(new_state_dict, strict=False)

    # 3. 适配多GPU/单GPU（与训练时一致）
    if torch.cuda.device_count() > 1 and device.type == 'cuda':
        model = torch.nn.DataParallel(model)
    model = model.to(device)
    model.eval()  # 切换到评估模式（禁用Dropout、BatchNorm固定等）
    print(f"模型加载完成！使用设备: {device}")
    return model

# ======================================================
# 初始化
# ======================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
save_dir = os.path.join("/home/dsj/code/RFTrans/pytorch_networks_modify/seg_flow/", "test_results")
os.makedirs(save_dir, exist_ok=True)
config, _ = load_config("/home/dsj/code/RFTrans/pytorch_networks_modify/seg_flow/config/config.yaml")
# 加载模型
checkpoint_path = "/home/dsj/code/RFTrans/pytorch_networks_modify/seg_flow/logs-deeplab/exp-002/checkpoints/checkpoint-epoch-0495.pth"
model = build_model(config,checkpoint_path, device)
model = model.to(device)
model.eval()


# 加载测试集
db_val_list=[]
augs_test = iaa.Sequential([
    iaa.Resize({
        "height": config.train.imgHeight,
        "width": config.train.imgWidth
    }, interpolation='nearest'),
])
if config.test.dataset is not None:
    for dataset in config.test.dataset:
        if dataset.images:
            db = dataloader.RGBImageDataset(input_dir=dataset.images,
                                                   transform=augs_test,
                                                  )

            train_size = int( len(db))
            db = torch.utils.data.Subset(db, range(train_size))
            db_val_list.append(db)

if db_val_list:
    db_val = torch.utils.data.ConcatDataset(db_val_list)

if db_val_list:
    assert (config.train.validationBatchSize <= len(db_val)), \
        ('validationBatchSize ({}) cannot be more than the ' +
         'number of images in validation dataset: {}').format(config.train.validationBatchSize, len(db_val))

    validationLoader = DataLoader(db_val,
                                  batch_size=config.train.validationBatchSize,
                                  shuffle=True,
                                  num_workers=config.train.numWorkers,
                                  drop_last=True)

# ======================================================
# 推理循环
# ======================================================
total_iou = 0.0
with torch.no_grad():
    for idx, sample_batched in enumerate(tqdm(validationLoader)):
        inputs = sample_batched

        # Forward pass of the mini-batch
        inputs = inputs.to(device)
       
        # 前向推理
        outputs, outputs_flow = model.forward(inputs)
        predictions = torch.max(outputs, 1)[1]
        
    outputs_flow_rgb=utils.flow_to_rgb(outputs_flow.detach().cpu())
    grid_image = utils.create_grid_image_test(inputs.detach().cpu(),
                                                outputs.detach().cpu(),
                                                outputs_flow_rgb,
                                                max_num_images_to_save=10)
    save_image(grid_image, "grid_result.png")