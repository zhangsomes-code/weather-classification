# 天气图像分类（EfficientNet-B3）

四分类：cloudy / rainy / snowy / sunny。EfficientNet-B3 迁移学习 + 渐进解冻 + Mixup + 类别权重 + TTA。

## 目录结构

```
.
├── config.py              集中配置（路径、类别、超参）
├── model.py               模型定义 + 权重加载（训练/推理共用）
├── train_improved.py      训练入口
├── predict_improved.py    推理入口（单图/批量/命令行/API 底层）
├── check_data.py          数据集质量检查
├── api_example.py         FastAPI 服务示例
├── requirements.txt
├── LICENSE
├── resources/trains/      数据集（按类别分目录）
└── results/
    ├── model_best.pth     当前最佳权重（旧格式 state_dict，脚本兼容读取）
    ├── training_log.csv   训练日志（训练后生成）
    ├── training_curves.png
    ├── test_metrics.json  测试集指标
    ├── confusion_matrix.png
    └── model.onnx         可选导出
```

## 安装

```bash
pip install -r requirements.txt
```

`onnx` / `onnxscript` 仅在 `--export-onnx` 时需要；当前环境未安装，安装后可导出 ONNX。

## 检查数据

```bash
python check_data.py
python check_data.py --json results/data_quality_report.json
```

检查内容：图片能否打开、尺寸是否统一、格式、MD5 重复图、各类数量。只报告不修改文件。

## 训练

```bash
python train_improved.py                      # 默认 30 epoch，70/15/15 划分
python train_improved.py --no-mixup --export-onnx
python train_improved.py --resume results/model_best.pth
```

主要改动点：

- 划分 train/val/test 三集（分层抽样），**测试集只在训练结束后用一次**；
- 类别权重只用训练集统计，避免数据泄漏；
- 修复渐进解冻时学习率被 `scheduler.step()` 覆盖的 bug（同步 `base_lrs`）；
- 固定随机种子（Python / NumPy / torch / CUDA / cuDNN）；
- checkpoint 保存元数据（类别顺序、epoch、指标、归一化参数、超参）；
- 输出训练日志、loss/F1 曲线、测试集分类报告与混淆矩阵。

训练参数见 `python train_improved.py -h`。

## 推理

```bash
# 单图
python predict_improved.py --image path/to/img.jpg

# 批量（递归扫描，保存 CSV）
python predict_improved.py --dir path/to/images --output results/preds.csv

# 代码调用
from predict_improved import predict, predict_with_confidence
predict(cv2.imread("img.jpg"))                       # "sunny"（旧接口）
predict_with_confidence(cv2.imread("img.jpg"))       # {label, confidence, probs}
```

推理脚本改进：命令行入口、批量预测、置信度与 top-k、类别名从 checkpoint 读取（不再硬编码）、TTA 增强为 4 视图、模型只加载一次。

## HTTP 服务

```bash
uvicorn api_example:app --reload
curl -F "file=@test.jpg" http://127.0.0.1:8000/predict
```

## 数据集来源

数据集来自原始项目 `D:/pythonproject/111`，类别与数量：cloudy 2184、rainy 446、snowy 403、sunny 1966（共 4999）。
**来源与授权信息缺失**，公开仓库前请确认图片版权，并在 LICENSE 中补充数据条款。

## 备注

- `results/model_best.pth` 当前是旧格式（纯 state_dict），`model.py::load_checkpoint` 同时兼容旧格式和新格式。
- 重新训练会覆盖 `model_best.pth` 为新格式（含元数据），旧脚本仍可读取其 `model_state_dict` 需用新脚本。
- 类别顺序由 `ImageFolder` 目录名排序决定：`cloudy, rainy, snowy, sunny`，训练与推理必须一致。
