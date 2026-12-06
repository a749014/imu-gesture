# ResNet-1D IMU 手势识别（修正版训练成果包）

本压缩包包含新数据训练得到的模型权重、完整训练/预测代码、训练日志、实验指标、混淆矩阵、曲线和实验报告。

## 下载说明
为避免压缩包过大导致下载失败，本轻量包**没有重复包含原始数据文件 `features(3).zip`**（该文件约 61 MB）。请保留你上传的新数据原文件；如需重新训练，将 `features(3).zip` 放入项目的 `data/` 文件夹。

## 文件内容
- `train.py`：ResNet-1D 训练脚本
- `imu_model.py`：模型结构与特征读取/预处理
- `predict.py`：预测脚本
- `results/best_resnet1d_imu.pth`：本次最佳模型权重
- `results/`：训练日志、指标、预测结果、Loss/Accuracy 曲线、混淆矩阵
- `experiment_report.md`：实验报告
- `docs/`：数据特征说明与数据检查记录

## 安装依赖
```bash
pip install -r requirements.txt
```

## 重新训练
先创建 `data` 文件夹并放入 `features(3).zip`，然后运行：
```bash
python train.py --data "data/features(3).zip" --output results
```

## 使用已训练模型预测
将同结构的新特征 ZIP 放在本机可访问的位置，然后运行：
```bash
python predict.py --model results/best_resnet1d_imu.pth --data "new_features.zip" --row 0
```

## 本次实验结果
- 样本数：2,373；类别数：10（MovementId 1–10）
- 训练/验证/测试：1,661 / 356 / 356
- 测试集准确率：98.31%
- 测试集 Macro-F1：98.32%
- 方向类别按新数据标签原样训练，未人工交换类别或翻转方向。

注意：当前预测输入为已提取特征 CSV 组成的 ZIP/目录，不是未经处理的原始 IMU 传感器序列。数据不含 subject ID，因此本次为样本级分层随机测试。
