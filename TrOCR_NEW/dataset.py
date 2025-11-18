import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
from config import MAX_LENGTH, TRAIN_LABELS_PATH, TRAIN_IMAGES_DIR, VAL_LABELS_PATH, VAL_IMAGES_DIR


def get_base_transform():
    """
    基础图像预处理（训练和推理共用）
    与TrOCR预训练时的处理保持一致
    """
    return transforms.Compose([
        transforms.Resize((384, 384), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=0.5, std=0.5)  # 归一化到[-1, 1]
    ])


def get_augment_transform():
    """
    带数据增强的预处理（仅用于训练集）
    在基础处理上增加数据增强操作
    """
    base_transform = get_base_transform()
    return transforms.Compose([
        transforms.RandomAffine(degrees=5, translate=(0.05, 0.05)),  # 小角度旋转和平移
        transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=0.3),  # 随机锐化
        transforms.RandomAutocontrast(p=0.3),  # 随机自动对比度
        *base_transform.transforms  # 拼接基础预处理
    ])


class OCRDataset(Dataset):
    def __init__(self, data_type, processor, augment=False):
        """
        初始化OCR数据集
        :param data_type: 数据类型，'train'表示训练集，'val'表示验证集
        :param processor: TrOCRProcessor实例，用于图像和文本处理
        :param augment: 是否启用数据增强（仅对训练集有效）
        """
        # 根据数据类型选择对应的标签和图像路径
        if data_type == 'train':
            self.labels_path = TRAIN_LABELS_PATH
            self.images_dir = TRAIN_IMAGES_DIR
        elif data_type == 'val':
            self.labels_path = VAL_LABELS_PATH
            self.images_dir = VAL_IMAGES_DIR
        else:
            raise ValueError("data_type must be 'train' or 'val'")

        # 加载标签数据
        with open(self.labels_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

        self.processor = processor
        self.augment = augment and (data_type == 'train')  # 仅训练集启用增强
        self.transform = self._get_transforms()

    def _get_transforms(self):
        """选择预处理方式（带增强/基础处理）"""
        if self.augment:
            return get_augment_transform()
        else:
            return get_base_transform()

    def __len__(self):
        """返回数据集大小"""
        return len(self.data)

    def __getitem__(self, idx):
        """获取单个样本"""
        item = self.data[idx]
        image_filename = item['file_name']
        text = item['text']

        # 加载图像
        image_path = os.path.join(self.images_dir, image_filename)
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            raise RuntimeError(f"无法加载图像 {image_path}: {str(e)}")

        # 图像预处理
        pixel_values = self.transform(image)

        # 文本处理（转换为token并处理padding）
        labels = self.processor.tokenizer(
            text,
            padding='max_length',
            max_length=MAX_LENGTH,
            truncation=True,
            return_tensors='pt'
        ).input_ids.squeeze(0)  # 移除batch维度

        # 将pad token替换为-100，使模型在计算损失时忽略
        labels = labels.where(labels != self.processor.tokenizer.pad_token_id, torch.tensor(-100))

        return {
            'pixel_values': pixel_values,
            'labels': labels,
            'text': text,  # 保留原始文本用于评估
            'file_name': image_filename  # 保留文件名用于错误分析
        }
