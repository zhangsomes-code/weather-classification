"""全局配置：路径、类别、超参集中管理。所有脚本统一从这里读取。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "resources" / "trains"
RESULTS_DIR = ROOT / "results"
CHECKPOINT = RESULTS_DIR / "model_best.pth"
ONNX_PATH = RESULTS_DIR / "model.onnx"

# ImageFolder 按目录名排序得到顺序；训练与推理必须一致
CLASSES = ["cloudy", "rainy", "snowy", "sunny"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224

# 训练默认超参
SEED = 66
EPOCHS = 30
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-3
EARLY_STOP = 12
MIXUP_ALPHA = 0.2
LABEL_SMOOTHING = 0.1
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# 解冻节点与对应学习率（epoch 从 0 计）
UNFREEZE_SCHEDULE = {3: (8, 5e-4), 6: (16, 2e-4), 9: (0, 1e-4)}
