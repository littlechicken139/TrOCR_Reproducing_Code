import os
import torch
from PIL import Image
from config import MODEL_SAVE_DIR
from model import load_trocr_model
from dataset import get_base_transform  # 复用数据集的基础预处理
from utils import get_device, load_latest_model


def predict_single_image(model, processor, image_path, device):
    """
    对单张图片进行OCR识别
    参数:
        model: 加载好的TrOCR模型
        processor: 对应的处理器
        image_path: 图片路径
        device: 计算设备
    返回:
        识别出的文本
    """
    # 验证图片路径有效性
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图片文件不存在: {image_path}")

    # 加载并预处理图片
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        raise RuntimeError(f"无法打开图片: {str(e)}")

    # 使用与训练时一致的预处理
    transform = get_base_transform()
    pixel_values = transform(image).unsqueeze(0).to(device)  # 增加batch维度

    # 模型推理
    model.eval()
    with torch.no_grad():
        generated_ids = model.generate(
            pixel_values,
            num_beams=4,  # 可根据需要调整beam search大小
            max_length=128
        )

    # 解码结果
    pred_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return pred_text


def main():
    # --------------------------
    # 可配置变量（根据需要修改）
    # --------------------------
    # 模型路径：默认使用最新训练的模型，也可指定具体路径如 "models/model_epoch_3_cer_0.1234"
    model_path = None  # 设置为None将自动加载最新模型

    # 要识别的图片路径
    image_path = r"C:\Users\Virgil\Desktop\test_image.jpg"  # 替换为你的图片路径

    # --------------------------
    # 推理过程
    # --------------------------
    try:
        # 选择计算设备
        device, device_name = get_device()
        print(f"使用计算设备: {device_name}")

        # 确定模型路径
        if model_path is None:
            model_path = load_latest_model()
            if model_path is None:
                print("未找到训练好的模型，请先训练模型或指定模型路径！")
                return
            print(f"自动加载最新模型: {model_path}")
        else:
            if not os.path.exists(model_path):
                print(f"指定的模型路径不存在: {model_path}")
                return
            print(f"使用指定模型: {model_path}")

        # 加载模型和处理器
        print("正在加载模型...")
        model, processor = load_trocr_model(use_local_weights=True)
        model.to(device)

        # 执行推理
        print(f"正在识别图片: {image_path}")
        result = predict_single_image(model, processor, image_path, device)

        # 输出结果
        print("\n" + "=" * 50)
        print(f"识别结果: {result}")
        print("=" * 50)

    except Exception as e:
        print(f"推理过程出错: {str(e)}")


if __name__ == "__main__":
    main()
