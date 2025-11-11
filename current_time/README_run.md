快速 smoke test 说明

1. 创建 venv 并激活（PowerShell）

```powershell
cd 代码文件夹
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. 训练30轮（可自行修改）

```powershell
python train_full.py --csv train_data.csv --epochs 30 --batch_size 32
```

3. 推理(预测)

```powershell
# 方式一：命令行脚本（推荐）
python inference.py --exp_dir .\checkpoints\20251111——093331 --features 313736.8 1.2 0.4 3.0 28.3      
(参数顺序：area thickness length ar target_via，以空格间隔)
 
# 可选：指定不同的模型文件名
python inference.py --exp_dir .\checkpoints\20251111——093331 --model_filename dmrl_former_smoke_.pth --features 313736.8 1.2 0.4 3.0 28.3

4. 批量处理
```powershell

python .\infer_f_gata.py --input_csv .\inf_data2.csv --exp_dir .\checkpoints\20251111——093331 --output_csv .\final_data.csv --no_backup


5.数据清洗
```powershell
python .\data_process.py --source_data data.csv --clean_data clean_data.csv