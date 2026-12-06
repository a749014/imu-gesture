# 单个 MiniRocket：筛选少量物理输入通道

先用浏览器打开 **report.html**，或查看 **RESULTS.txt**。

本次输入只保留 4 条时序通道：

- lin_acc_x：x 轴线性加速度；
- lin_acc_z：z 轴线性加速度；
- lin_acc_mag：线性加速度模长；
- angle_rel_z：z 轴相对姿态角。

部署只需要 **models/minirocket.joblib**：单个 MiniRocket 变换器和单个岭分类头。输入不是全部特征，没有多个模型拼接或投票。

MiniRocket 内部输出 9996 维 PPV 编码，这是算法内部的编码维度，与只选 4 条物理输入通道不矛盾。

## 安装与预测

本次使用 Python 3.12.14。解压你原来的数据压缩包得到 features 目录，在本项目目录运行：

```bash
python -m pip install -r requirements.txt
python code/warmup.py
python code/predict.py --model models/minirocket.joblib --features-dir /你的路径/features --output predictions.csv
```

路径含空格时加引号。预测脚本只读取选定信号所在文件中的对应列，以及用于定位活动范围的 active_mask / loss_mask；掩码不作为分类通道。

首次启动 Numba 会编译并缓存函数，耗时比后续调用长。报告中的单条推理耗时为预热后的时间，不含第一次编译、磁盘读写、信号采集或原始清洗。

最终模型在评估结束后使用全部 2373 条数据重训。用当前这批数据运行它，属于已见数据预测，不能用得到的高准确率声称新的独立测试。

## 从 Python 调用单窗口或小批量预测

```python
import sys
sys.path.insert(0, 'code')
import joblib
from numba import set_num_threads
from predict import predict_window

set_num_threads(1)
bundle = joblib.load('models/minirocket.joblib')
# signals 字典应包含上述 4 个名称，每个值的形状为 (N, 400)。
# active_mask 和 loss_mask 形状均为 (N, 400)。
# loss_mask=1 是人工补零点，不是蓝牙丢包标记。
labels = predict_window(bundle, signals, active_mask, loss_mask)
```

输出是 1–10 的 MovementId，目前没有可靠的动作名称对照表。传入信号须与现有工程的清洗、去重力、相对角计算、200 Hz 网格和 400 点窗口保持一致。加速度单位 g，角度单位 deg。这不是原始串口采集或清洗程序。

## 筛选与训练

```bash
python code/select_train.py --data /你的路径/features
python code/make_report.py
```

复现会覆盖 results 和 models，建议在项目副本中运行。

筛选步骤：先分别评估 20 条单通道；按整体宏平均 F1 和各类召回率构造候选池；逐步加入验证效果互补的信号，最多 4 条；用完整编码预算做 5 折复核；先冻结选择，再评估上一轮相同的留出集。MiniRocket 偏置与标准化均只拟合每折训练数据。

选通道时比较的是“不同物理输入通道各自及组合后的分类效果”，没有把 global_scalars 等无时间顺序的统计列误当作序列时间点。

## 文件

- models/minirocket.joblib：唯一部署模型。
- results/selected_input_channels.csv：选定通道与单独使用时的效果。
- results/single_channel_ranking.csv：20 条单通道排名，以及对各手势的召回率。
- results/all_channel_trials.csv：本轮全部单通道、组合和复核成绩。
- results/frozen_selection.json：留出评估前冻结的选择。
- results/heldout_predictions.csv：留出样本原行号、类别与预测。
- results/split_manifest.csv：数据划分与代理连续段编号。
- code/minirocket_multivariate.py：作者原版 MiniRocket 多变量实现，未修改。
- code/MINIROCKET_LICENSE：原作者 GPL-3.0 许可证。
- results/implementation_provenance.json：来源 URL、源码 SHA-256 和依赖版本。

训练脚本会另存一个开发集评估阶段的模型用于核对结果；交付包仅含最后的一个部署模型。原始 CSV 不重复打包。

## 结果限制

沿用上一轮的 515 条留出集作对照，不是新采集的独立验证。文件缺少真实人员、批次和同源动作编号；相邻同标签连续段只是代理分组，不能保证真正跨批次或跨人。后续应补充新批次数据，并保存 subject_id、session_id、source_gesture_id。

报告图表生成使用 Noto Sans CJK 字体。缺少中文字体时可安装该字体或修改 make_report.py 的字体设置，不影响模型预测。
