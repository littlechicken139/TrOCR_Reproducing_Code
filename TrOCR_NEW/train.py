import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import time
from config import *
from dataset import OCRDataset
from model import load_trocr_model
from utils import set_logger, get_device, save_model, time_since
from evaluate import compute_metrics


def train_one_epoch(model, train_loader, optimizer, device, logger):
    """训练单个epoch（显式指定损失函数）"""
    model.train()  # 切换到训练模式
    total_loss = 0.0
    batch_count = 0

    # 显式定义损失函数，与官方一致的交叉熵损失
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)  # 忽略-100（pad token）

    # 遍历训练集
    for batch in tqdm(train_loader, desc="训练中"):
        # 准备输入数据
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)  # 形状: (batch_size, max_length)

        # 清零梯度
        optimizer.zero_grad()

        # 前向传播（获取解码器输出logits）
        outputs = model(pixel_values=pixel_values, labels=labels)
        logits = outputs.logits  # 形状: (batch_size, max_length, vocab_size)

        # 计算损失（需调整形状以匹配CrossEntropyLoss的要求）
        # logits需展平为 (batch_size * max_length, vocab_size)
        # labels需展平为 (batch_size * max_length, vocab_size)
        loss = criterion(
            logits.view(-1, logits.size(-1)),  # 展平logits
            labels.view(-1)  # 展平labels
        )

        # 反向传播和参数更新
        loss.backward()
        optimizer.step()

        # 累计损失
        total_loss += loss.item()
        batch_count += 1

        # 每100个batch打印一次损失
        if batch_count % 100 == 0:
            avg_batch_loss = total_loss / batch_count
            logger.info(f"Batch {batch_count}, 平均损失: {avg_batch_loss:.4f}")

    # 计算整个epoch的平均损失
    avg_epoch_loss = total_loss / len(train_loader)
    return avg_epoch_loss


def validate(model, val_loader, processor, device, logger):
    """在验证集上评估模型"""
    model.eval()  # 切换到评估模式
    all_true_texts = []
    all_pred_texts = []

    with torch.no_grad():  # 关闭梯度计算
        for batch in tqdm(val_loader, desc="验证中"):
            # 准备输入数据
            pixel_values = batch["pixel_values"].to(device)
            true_texts = batch["text"]

            # 模型预测
            generated_ids = model.generate(
                pixel_values,
                num_beams=NUM_BEAMS,
                max_length=MAX_LENGTH
            )

            # 解码预测结果
            pred_texts = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )

            # 收集结果
            all_true_texts.extend(true_texts)
            all_pred_texts.extend(pred_texts)

    # 计算评估指标
    metrics = compute_metrics(all_true_texts, all_pred_texts)
    return metrics, all_true_texts, all_pred_texts


def main():
    # 初始化日志
    logger = set_logger()
    start_time = time.time()
    logger.info("===== 开始TrOCR模型训练 =====")

    # 选择计算设备
    device, device_name = get_device()
    logger.info(f"使用计算设备: {device_name}")

    # 加载模型和处理器
    logger.info(f"加载预训练模型: {PRETRAINED_MODEL_PATH}")
    model, processor = load_trocr_model(use_local_weights=True)
    model.to(device)
    logger.info(f"模型结构: {model.__class__.__name__}")

    # 加载数据集
    logger.info(f"加载训练集: {TRAIN_DIR}")
    train_dataset = OCRDataset(
        data_type="train",
        processor=processor,
        augment=True  # 训练集启用数据增强
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True if device.type != "cpu" else False
    )

    logger.info(f"加载验证集: {VAL_DIR}")
    val_dataset = OCRDataset(
        data_type="val",
        processor=processor,
        augment=False  # 验证集不启用数据增强
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True if device.type != "cpu" else False
    )

    logger.info(f"训练集样本数: {len(train_dataset)}, 验证集样本数: {len(val_dataset)}")
    logger.info(f"批处理大小: {BATCH_SIZE}, 训练轮次: {NUM_EPOCHS}")

    # 初始化优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # 训练参数跟踪
    best_cer = float("inf")  # 最佳CER（字符错误率）
    early_stop_counter = 0  # 早停计数器

    # 开始训练循环
    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start_time = time.time()
        logger.info(f"\n===== 第 {epoch}/{NUM_EPOCHS} 轮训练 =====")

        # 训练一个epoch
        train_loss = train_one_epoch(model, train_loader, optimizer, device, logger)
        logger.info(f"第 {epoch} 轮训练损失: {train_loss:.4f}")

        # 在验证集上评估
        val_metrics, true_texts, pred_texts = validate(model, val_loader, processor, device, logger)
        logger.info(f"第 {epoch} 轮验证指标 - CER: {val_metrics['cer']:.4f}, WER: {val_metrics['wer']:.4f}")

        # 保存最佳模型
        if val_metrics["cer"] < best_cer:
            best_cer = val_metrics["cer"]
            save_model(model, processor, epoch, val_metrics, logger)
            early_stop_counter = 0  # 重置早停计数器
            logger.info(f"更新最佳模型，当前最佳CER: {best_cer:.4f}")
        else:
            early_stop_counter += 1
            logger.info(f"早停计数器: {early_stop_counter}/{PATIENCE}")

        # 检查早停条件
        if early_stop_counter >= PATIENCE:
            logger.info(f"早停触发：连续 {PATIENCE} 轮验证指标未提升")
            break

        # 打印本轮耗时
        epoch_time = time_since(epoch_start_time)
        logger.info(f"第 {epoch} 轮耗时: {epoch_time}")

    # 训练总结
    total_time = time_since(start_time)
    logger.info("\n===== 训练完成 =====")
    logger.info(f"总训练时间: {total_time}")
    logger.info(f"最佳验证CER: {best_cer:.4f}")


if __name__ == "__main__":
    main()
