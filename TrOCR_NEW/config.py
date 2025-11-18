import os

# -------------------------- 基础路径配置 --------------------------
# 项目根目录（自动获取当前文件所在目录，避免硬编码）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 预训练模型权重路径（本地trocr-base-printed路径）
PRETRAINED_MODEL_PATH = r"C:\Users\Virgil\Desktop\TrOCR\trocr-base-printed"

# 数据集根目录
# DATASET_ROOT = r"C:\Users\Virgil\Desktop\TrOCR\EngDataset"
DATASET_ROOT = r"C:\Users\Virgil\Desktop\TrOCR-project\EngDataset"


# -------------------------- 训练/验证集路径 --------------------------
# 训练集路径
TRAIN_DIR = os.path.join(DATASET_ROOT, "train")
TRAIN_IMAGES_DIR = os.path.join(TRAIN_DIR, "images")  # 训练图像文件夹
TRAIN_LABELS_PATH = os.path.join(TRAIN_DIR, "labels.json")  # 训练标签文件

# 验证集路径
VAL_DIR = os.path.join(DATASET_ROOT, "val")
VAL_IMAGES_DIR = os.path.join(VAL_DIR, "images")  # 验证图像文件夹
VAL_LABELS_PATH = os.path.join(VAL_DIR, "labels.json")  # 验证标签文件

# -------------------------- 输出路径配置 --------------------------
# 训练好的模型保存路径
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "models")  # 项目内models文件夹

# 日志保存路径（训练日志、评估报告等）
LOG_DIR = os.path.join(BASE_DIR, "logs")  # 项目内logs文件夹

# -------------------------- 模型配置 --------------------------
# 文本最大长度（需与数据集最长文本匹配，你的数据集中文本较短，128足够）
MAX_LENGTH = 128

# Beam Search参数（生成文本时的搜索宽度，官方推荐4）
NUM_BEAMS = 4

# -------------------------- 训练超参数 --------------------------
BATCH_SIZE = 8  # 批次大小（根据GPU显存调整，显存不足可改4）
LEARNING_RATE = 5e-5  # 学习率（与TrOCR官方保持一致）
NUM_EPOCHS = 10  # 训练轮数
WEIGHT_DECAY = 0.01  # 权重衰减（防止过拟合）
PATIENCE = 3  # 早停耐心值（连续3轮无提升则停止）

# -------------------------- 自动创建目录 --------------------------
# 确保模型保存目录和日志目录存在（不存在则自动创建）
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)