import os
import logging
import time
import torch
from datetime import datetime
from config import LOG_DIR, MODEL_SAVE_DIR


def set_logger():
    """
    配置日志系统，同时输出到控制台和文件
    返回一个logger实例，用于记录训练/评估过程
    """
    # 确保日志目录存在
    os.makedirs(LOG_DIR, exist_ok=True)

    # 日志文件名（包含时间戳，避免重复）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(LOG_DIR, f"trocr_{timestamp}.log")

    # 创建logger
    logger = logging.getLogger("trocr")
    logger.setLevel(logging.INFO)  # 日志级别：INFO及以上
    logger.handlers = []  # 清空已有handler，避免重复输出

    # 格式化日志：时间 - 级别 - 消息
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    # 控制台handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件handler
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def get_device():
    """
    自动选择可用设备（GPU优先，无GPU则用CPU）
    返回设备对象和设备名称
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
        return device, f"cuda ({device_name})"
    elif torch.backends.mps.is_available():  # 支持Apple M系列芯片
        device = torch.device("mps")
        return device, "mps (Apple Silicon)"
    else:
        device = torch.device("cpu")
        return device, "cpu"


def save_model(model, processor, epoch, metrics, logger=None):
    """
    保存模型和处理器到指定目录
    参数:
        model: 训练好的模型
        processor: 对应的处理器
        epoch: 当前训练轮次
        metrics: 评估指标字典（用于命名文件）
        logger: 日志实例（可选）
    返回:
        保存路径
    """
    # 生成模型保存目录（包含轮次和关键指标）
    cer = metrics.get("cer", 0)
    model_dir = os.path.join(MODEL_SAVE_DIR, f"model_epoch_{epoch}_cer_{cer:.4f}")
    os.makedirs(model_dir, exist_ok=True)

    # 保存模型和处理器
    model.save_pretrained(model_dir)
    processor.save_pretrained(model_dir)

    # 记录日志
    if logger:
        logger.info(f"模型已保存至: {model_dir}")
    else:
        print(f"模型已保存至: {model_dir}")

    return model_dir


def load_latest_model():
    """
    加载最新保存的模型目录
    返回:
        最新模型的路径，如果没有则返回None
    """
    if not os.path.exists(MODEL_SAVE_DIR):
        return None

    # 列出所有模型目录，按创建时间排序
    model_dirs = [
        d for d in os.listdir(MODEL_SAVE_DIR)
        if os.path.isdir(os.path.join(MODEL_SAVE_DIR, d))
    ]

    if not model_dirs:
        return None

    # 按目录名中的轮次排序（假设目录名包含"epoch_X"）
    def get_epoch(dir_name):
        try:
            # 从目录名中提取epoch数字（如"model_epoch_3_cer_0.123" → 3）
            return int(dir_name.split("epoch_")[1].split("_")[0])
        except:
            # 无法提取时用创建时间排序
            return os.path.getctime(os.path.join(MODEL_SAVE_DIR, dir_name))

    model_dirs.sort(key=get_epoch, reverse=True)
    latest_dir = os.path.join(MODEL_SAVE_DIR, model_dirs[0])
    return latest_dir


def time_since(start_time):
    """
    计算从start_time到现在的时间差，格式化输出
    参数:
        start_time: 起始时间（time.time()返回的值）
    返回:
        格式化的时间字符串（如"0h 15m 30s"）
    """
    elapsed_time = time.time() - start_time
    hours = int(elapsed_time // 3600)
    minutes = int((elapsed_time % 3600) // 60)
    seconds = int(elapsed_time % 60)
    return f"{hours}h {minutes}m {seconds}s"
