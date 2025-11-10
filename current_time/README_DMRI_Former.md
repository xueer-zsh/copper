CTP / DMRI-Former — 项目说明（与当前代码同步）

概述
- 这个仓库是基于示例数据的轻量化“逆参数预测”骨架：目标是根据静态工艺 / 几何 / 化学特征，预测推荐的电流密度（current）和电镀时间（time），并同时预测 via/top 厚度作为辅助回归任务以提高稳健性。
- 当前实现假定每行输入为独立样本（无时序关系）。

关键实现（当前代码真实状态）
- 数据管线 (`data_pipeline.py`)
  - `PlatingTorchDataset`：读取 CSV、按列抽取静态特征与目标列、对静态特征做标准化，并保存 `static_scaler.pkl` 以便推理时复现预处理。
  - `generate_synthetic_csv(path, n)`：生成示例合成数据（含 `line_width`, `line_pitch` 等字段），便于 smoke test。

- 模型 (`model.py`)
  - `SimpleDMRI_Former`：轻量化实现，输入为标准化后的静态特征向量。
  - 模型结构概览：静态特征线性投影 -> 非线性变换 ->（可选 Transformer 层）-> 两个预测头：一个输出逆参数（current,time），一个输出厚度预测（via/top）。

- 训练脚本 (`train_full.py`)
  - 使用 PyTorch + AdamW，带 CosineAnnealingLR 学习率调度。
  - 当前训练损失组合：参数回归（MSE） + 厚度回归（L1） + 一个 focal-style 的回归加权项（实现为 `focal_regression_loss`）。
  - 输出：checkpoint 保存到 `./checkpoints`（包含带时间戳的文件名）。

- 优化器骨架 (`optimizer.py`)
  - 提供一个 NSGA-II 风格的骨架 / 随机搜索占位实现，用于把训练模型封装为目标函数以做逆向多目标搜索（例如在不同目标间做 trade-off）。

数据字段（建议）
- 建议 CSV 包含：
  - 批次/几何：`batch_id, length, width, thickness, aperture, line_width, line_pitch,target_via,time`
  - 化学/环境：`cu, h2so4, cl, env_temp, env_humidity, power_ripple, additive_cv`
  - 训练目标： `current ` 作为模型要预测的逆参数（训练时作为 target）

如何快速运行（PowerShell）
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_full.py --csv data_synth.csv --epochs 1 --batch_size 32
```

物理引导（Faraday）— 说明与建议
- 背景：法拉第定律可作为镀层厚度的近似参考：
  镀层厚度 ≈ 电流密度 × 时间 × 电流效率 × 0.02394
- 当前代码库（如上）**尚未**把该物理公式作为训练损失的一部分（即训练脚本默认不包含 Faraday-loss）。如果你想让模型“刻意参考”法拉第定律以提高物理一致性：
  - 可以把一个可选的物理损失项加入 `train_full.py`，形式为 MSE(current*time*efficiency*0.02394, measured_via_thickness)，并通过 CLI 参数控制效率（efficiency）与该项权重（phys_weight）。
  - 优点：在样本噪声大或数据不足时，物理项能约束模型在合理物理范围内；缺点：法拉第是近似（忽略副反应、传质限制、效率变化等），若权重过高可能强制模型偏向不完全正确的物理估计。

可解释性与扩展建议
- 注意力 / 特征交互：当前实现为一个轻量回归模型；如果需要额外的可解释性，可以：
  - 把模型扩展为特征級 attention（把每个特征当 token 做交互），并在推理时导出 attention maps；或
  - 在训练后使用 SHAP / permutation importance 做离线可解释性分析。

- NSGA-II 优化器：`optimizer.py` 提供骨架，建议把训练好的模型包装为目标函数后运行真实的多目标优化示例来找 Pareto-front。

后续
1. 立刻把 Faraday-loss 加入 `train_full.py`（带 CLI 参数 `--efficiency`、`--phys_weight`），并运行 1-epoch smoke test 验证；
2. 添加推理 helper `inference.py`：加载 `static_scaler.pkl`、读取 CSV 行、预处理并返回模型预测（包括可选的 Faraday 参考值）；
3. 加入 attention 导出脚本 `analysis/export_attention.py`（若模型升级为 feature-attention）。


