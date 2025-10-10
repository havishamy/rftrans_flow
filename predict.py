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


def preprocess_image(image_path, config):
    """图像预处理（与训练时的验证集预处理逻辑一致）"""
    # 1. 读取图像（RGB格式）
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法读取图像: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # BGR -> RGB
    original_shape = image.shape  # 保存原始尺寸（用于后续恢复）

    # 2. 图像增强（与训练时的augs_test完全一致，避免分布偏移）
    augs_test = iaa.Sequential([
        iaa.Resize({
            "height": config.train.imgHeight,
            "width": config.train.imgWidth
        }, interpolation='nearest'),
    ])
    image_aug = augs_test.augment_image(image)

    # 3. 格式转换（HWC -> CHW，归一化，转Tensor）
    image_tensor = torch.from_numpy(image_aug.transpose(2, 0, 1)).float()  # HWC -> CHW
    image_tensor = image_tensor.unsqueeze(0)  # 增加batch维度（1, C, H, W）

    return image_tensor, original_shape, image_aug


def postprocess_result(pred_output, flow_output, original_shape, config):
    """结果后处理（恢复原始尺寸、生成可视化结果）"""
    # 1. 分割结果后处理： argmax取类别，恢复原始尺寸
    pred_mask = torch.argmax(pred_output, dim=1).squeeze(0).cpu().numpy()  # (H, W)
    # 恢复到图像原始尺寸（使用最近邻插值，与预处理一致）
    pred_mask = utils.label_to_rgb(pred_mask)
    pred_mask_original = cv2.resize(
        pred_mask,
        (original_shape[1], original_shape[0]),  # (W, H) 对应cv2.resize的dsize
        interpolation=cv2.INTER_NEAREST
    )

    # 2. 光流结果后处理：转RGB可视化（复用原代码的flow_to_rgb函数）
    flow_rgb = utils.flow_to_rgb(flow_output.squeeze(0).cpu())  # (H, W, 3)
    # 恢复到原始尺寸
    flow_rgb_original = cv2.resize(
        flow_rgb.numpy().transpose(1,2,0),
        (original_shape[1], original_shape[0]),
        interpolation=cv2.INTER_LINEAR
    )

    # 3. 生成类别颜色映射（如果需要可视化分割结果）
    # 可根据你的类别数量自定义颜色（示例：3类，背景+类别1+类别2）
    color_map = np.array([
        [0, 0, 0],       # 背景：黑色
        [255, 0, 0],     # 类别1：红色
        [0, 255, 0]      # 类别2：绿色
    ], dtype=np.uint8)
    if config.train.numClasses > len(color_map):
        raise ValueError(f"颜色映射数量不足，需至少{config.train.numClasses}类")
    pred_mask_rgb = color_map[pred_mask_original]  # (H, W, 3)

    return pred_mask_original, pred_mask_rgb, flow_rgb_original


def predict_single_image(model, image_path, config, device, save_dir):
    """单张图像预测流程：加载图像→预处理→推理→后处理→保存结果"""
    # 1. 图像预处理
    image_tensor, original_shape, image_aug = preprocess_image(image_path, config)
    image_tensor = image_tensor.to(device)

    # 2. 模型推理（禁用梯度计算，加快速度）
    with torch.no_grad():
        pred_output, flow_output = model.forward(image_tensor)  # (1, num_classes, H, W), (1, 2, H, W)

    # 3. 结果后处理
    pred_mask, pred_mask_rgb, flow_rgb = postprocess_result(
        pred_output, flow_output, original_shape, config
    )

    # 4. 保存结果（原图、分割可视化、光流可视化、原始分割掩码）
    os.makedirs(save_dir, exist_ok=True)
    image_name = os.path.basename(image_path).split('.')[0]  # 提取图像名（不含后缀）

    # 保存原图（RGB转BGR适配cv2）
    original_image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    cv2.imwrite(os.path.join(save_dir, f"{image_name}_original.jpg"), cv2.cvtColor(original_image, cv2.COLOR_RGB2BGR))

    # 保存分割结果可视化
    cv2.imwrite(os.path.join(save_dir, f"{image_name}_seg_mask.jpg"), cv2.cvtColor(pred_mask_rgb, cv2.COLOR_RGB2BGR))

    # 保存光流结果可视化
    cv2.imwrite(os.path.join(save_dir, f"{image_name}_flow_rgb.jpg"), cv2.cvtColor(flow_rgb, cv2.COLOR_RGB2BGR))

    # 保存原始分割掩码（方便后续定量分析）
    np.save(os.path.join(save_dir, f"{image_name}_seg_mask.npy"), pred_mask)

    print(f"单张图像预测完成！结果保存至: {os.path.join(save_dir, f'{image_name}_*.jpg')}")
    return pred_mask, flow_rgb


def batch_predict(model, image_dir, config, device, save_dir):
    """批量图像预测：遍历文件夹下所有图像并执行预测"""
    # 支持的图像格式（可根据需求扩展）
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_paths = [
        os.path.join(image_dir, f)
        for f in os.listdir(image_dir)
        if os.path.splitext(f)[1].lower() in image_extensions
    ]

    if len(image_paths) == 0:
        print(f"在{image_dir}中未找到任何图像文件")
        return

    # 遍历所有图像执行预测
    for idx, image_path in enumerate(image_paths, 1):
        print(f"批量预测：{idx}/{len(image_paths)} - 处理图像: {image_path}")
        predict_single_image(model, image_path, config, device, save_dir)
    print(f"批量预测完成！所有结果保存至: {save_dir}")


def main():
    """预测主函数：解析参数→加载配置→构建模型→执行预测"""
    # 1. 解析命令行参数（支持指定配置文件、checkpoint、图像路径/文件夹、保存目录）
    parser = argparse.ArgumentParser(description='Run prediction of flow2normal model')
    parser.add_argument(
        '-c', '--configFile',
        default="/home/dsj/code/RFTrans/pytorch_networks_modify/seg_flow/config/config.yaml",
        help='Path to config yaml file (e.g., config/config.yaml)'
    )
    parser.add_argument(
        '-ckpt', '--checkpoint',
        default="/home/dsj/code/RFTrans/pytorch_networks_modify/seg_flow/logs-deeplab/exp-002/checkpoints/checkpoint-epoch-0495.pth",
        help='Path to trained model checkpoint (e.g., checkpoints/checkpoint-epoch-0010.pth)'
    )
    parser.add_argument(
        '-i', '--imageInput',
        default="/home/dsj/dataset/rftrans/data/train/RGB/rgb_6.png",
        help='Path to input image (single) or image directory (batch) (e.g., ./test.jpg or ./test_images/)'
    )
    parser.add_argument(
        '-o', '--outputDir',
        default='./predict_results',
        help='Directory to save prediction results (default: ./predict_results)'
    )
    args = parser.parse_args()

    # 2. 初始化设备（优先GPU，无GPU则用CPU）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 3. 加载配置文件
    config, _ = load_config(args.configFile)

    # 4. 构建并加载模型
    model = build_model(config, args.checkpoint, device)

    # 5. 执行预测（判断输入是单张图像还是文件夹）
    if os.path.isfile(args.imageInput):
        # 单张图像预测
        predict_single_image(model, args.imageInput, config, device, args.outputDir)
    elif os.path.isdir(args.imageInput):
        # 批量图像预测
        batch_predict(model, args.imageInput, config, device, args.outputDir)
    else:
        raise ValueError(f"输入路径无效: {args.imageInput}（需是单张图像或文件夹）")


if __name__ == '__main__':
    # 固定随机种子（保证预测结果可复现）
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    main()