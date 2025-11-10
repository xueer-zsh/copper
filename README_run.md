快速 smoke test 说明

1. 创建 venv 并激活（PowerShell）

```powershell
cd c:\Users\ShanaZhang\vs
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. 生成合成数据并训练 1 轮

```powershell
python synthesize_data.py
python train_full.py --csv data_synth.csv --epochs 1 --batch_size 32
```

3. 推理

```powershell
# 方式一：命令行脚本（推荐）
python inference.py --exp_dir .\checkpoints\20251031_112559 --features 313736.8 1.2 0 4 3.0 70 28.3
# 可选：指定不同的模型文件名
# python inference.py --exp_dir .\checkpoints\20251031_112559 --model_filename dmrl_former_smoke_.pth --features 313736.8 1.2 0.4 3.0 70 28.3

# 方式二：一行 -c（可选）
# python -c "from inference import predict_params; print(predict_params([313736.8,1.2,0.4,3.0,70,28.3], r'.\\checkpoints\\20251031_112559'))"
```
4. 批量推理保存
```powershell
python .\infer_f_data.py -- input_csv .\inf_data.csv --exp_dir .\checkpoints\20251031_112559 --final_csv .\final_data.csv --no_backup
