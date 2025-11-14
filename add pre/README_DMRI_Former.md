DMRI-Former — 项目说明（与当前代码同步）

概述
- 这个仓库是基于示例数据的轻量化“逆参数预测”骨架：目标是根据静态工艺，预测推荐的电流密度（current）和电镀时间（time）。
- 当前实现假定每行输入为独立样本（无时序关系）。

关键实现（当前代码真实状态）
- 数据管线 (`data_process.py`)
  - `数据清洗：处理特殊字符、空格、零值等，同时计算面积area\厚径比ar，清洗后的data.csv数据写入clean_data.csv。
  （手动改将clean_data.csv分为了train_data.csv用于训练验证和inf_data.csv用于推测,

- 数据管线 (`data_pipeline.py`)
  - `PlatingTorchDataset`：读取 CSV、按列抽取静态特征与目标列、对静态特征做标准化，并保存 `static_scaler.pkl` 以便推理时复现预处理。

- 模型 (`model.py`)
  - `SimpleDMRI_Former`：轻量化实现，输入为标准化后的静态特征向量。
  - 模型结构概览：静态特征线性投影 -> 非线性变换 ->（可选 Transformer 层）-> 预测头：输出逆参数（current,time）

- 训练脚本 (`train_full.py`)
  - 使用 PyTorch + AdamW，带 CosineAnnealingLR 学习率调度。
  - 当前训练损失组合：参数回归（MSE） + 厚度回归（L1） + 一个 focal-style 的回归加权项（实现为 `focal_regression_loss`）。
  - 输出：checkpoint 保存到 `./checkpoints`（包含带时间戳的文件名）。

- 预测脚本(`inference.py`)
  - 用于推理单样本

- 批量预测脚本(`infer_f_gata.py`)
  -可批量推理`inf_data.csv`里面的数据，并保存到`./checkpoint`的对应时间按文件夹下的`output_data.csv`

- 所需python库(`requirement.py`)



数据字段（建议）
- 建议 CSV 包含：
  - 批次/几何：`length, width, area面积, thickness, aperture,ar厚径比, pre_current板电电流, pre_tim板电电流, target_via,time`
  - 训练目标： `current ` 作为模型要预测的逆参数(训练时作为 target)



