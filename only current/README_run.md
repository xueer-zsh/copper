快速 smoke test 说明

1. 创建 venv 并激活（PowerShell）

```powershell
cd c:\Users\ShanaZhang\vs
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. 训练30轮（可自行修改）

```powershell
python train_full.py --csv train_data.csv --epochs 30 --batch_size 32
```

3. 单推理

```powershell
方式一：命令行脚本（推荐）
python inference.py --exp_dir .\checkpoints\20251110_162142 --features 313736.8 1.2 0 4 3.0 70 28.3
(参数顺序：area thickness length ar time target_via，以空格间隔)

可选：指定不同的模型文件名
python inference.py --exp_dir .\checkpoints\20251110_162142 --model_filename dmrl_former_smoke_.pth --features 313736.8 1.2 0.4 3.0 70 28.3


4. 批量推理保存(./checkpoints/20251031_140859下的权重是当前最好的)
```powershell

python .\infer_f_gata.py --input_csv .\inf_data.csv --exp_dir .\checkpoints\20251110_162142 --output_csv output_data.csv --no_backup

5.数据清洗
```powershell
python .\data_process.py --source_data data.csv --clean_data clean_data.csv