import os
import torch
import json
from torch.utils.data import DataLoader
from tqdm import tqdm
from jiwer import cer, wer
from config import *
from dataset import OCRDataset
from model import load_trocr_model
from utils import set_logger

def compute_metrics(true_texts, pred_texts):
    """
    修复WER计算的格式问题，正确处理中文文本
    """
    # 计算字符错误率（CER）- 直接使用字符串
    character_error_rate = cer(true_texts, pred_texts)

    # 计算词错误率（WER）- 中文按单字分割，通过自定义分词函数实现
    def chinese_tokenizer(text):
        """将中文文本按单字分割，返回空格分隔的字符串（jiwer要求的格式）"""
        return " ".join(list(text))  # 例如："你好" → "你 好"

    # 对真实文本和预测文本应用中文分词
    true_tokenized = [chinese_tokenizer(text) for text in true_texts]
    pred_tokenized = [chinese_tokenizer(text) for text in pred_texts]

    # 计算WER
    word_error_rate = wer(true_tokenized, pred_tokenized)

    return {
        "cer": character_error_rate,
        "wer": word_error_rate
    }


# 以下为其余代码（保持不变）
def save_evaluation_results(metrics, examples, save_path):
    results = {
        "metrics": metrics,
        "error_examples": examples
    }

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def main():
    # 初始化日志
    logger = set_logger()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"使用设备: {device}")

    # 加载最新模型
    model_dirs = [d for d in os.listdir(MODEL_SAVE_DIR) if os.path.isdir(os.path.join(MODEL_SAVE_DIR, d))]
    if not model_dirs:
        logger.error("未找到训练好的模型，请先训练模型！")
        return

    # 按epoch编号排序，选择最新模型
    latest_model = max(model_dirs, key=lambda x: int(x.split("_")[-1]))
    model_path = os.path.join(MODEL_SAVE_DIR, latest_model)
    logger.info(f"加载评估模型: {model_path}")

    # 加载模型和处理器
    model, processor = load_trocr_model(use_local_weights=True)
    model.to(device)
    model.eval()  # 切换到评估模式

    # 加载验证集（可改为测试集）
    logger.info(f"加载验证集数据: {VAL_DIR}")
    val_dataset = OCRDataset(
        data_type="val",
        processor=processor,
        augment=False  # 评估时不使用数据增强
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,  # 评估时不打乱顺序
        num_workers=2,
        pin_memory=True if device == "cuda" else False
    )
    logger.info(f"验证集样本数量: {len(val_dataset)}")

    # 执行评估
    all_true_texts = []
    all_pred_texts = []
    all_filenames = []

    with torch.no_grad():  # 关闭梯度计算，节省内存
        for batch in tqdm(val_loader, desc="评估进度"):
            # 准备输入
            pixel_values = batch["pixel_values"].to(device)
            true_texts = batch["text"]
            filenames = batch["file_name"]

            # 模型预测
            generated_ids = model.generate(
                pixel_values,
                num_beams=NUM_BEAMS,
                max_length=MAX_LENGTH
            )

            # 解码预测结果
            pred_texts = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True  # 去除特殊符号（如[CLS]、[SEP]）
            )

            # 收集结果
            all_true_texts.extend(true_texts)
            all_pred_texts.extend(pred_texts)
            all_filenames.extend(filenames)

    # 计算评估指标
    metrics = compute_metrics(all_true_texts, all_pred_texts)
    logger.info(f"\n===== 评估指标 =====")
    logger.info(f"字符错误率（CER）: {metrics['cer']:.4f} (越低越好)")
    logger.info(f"词错误率（WER）: {metrics['wer']:.4f} (越低越好)")

    # 收集错误案例（用于分析）
    error_examples = []
    for true, pred, filename in zip(all_true_texts, all_pred_texts, all_filenames):
        if true != pred:
            error_examples.append({
                "file_name": filename,
                "true_text": true,
                "pred_text": pred
            })

    logger.info(f"错误样本数量: {len(error_examples)}/{len(all_true_texts)}")

    # 保存评估结果
    save_path = os.path.join(LOG_DIR, f"evaluation_results_{latest_model}.json")
    save_evaluation_results(metrics, error_examples, save_path)
    logger.info(f"评估结果已保存至: {save_path}")


if __name__ == "__main__":
    main()
