import pandas as pd

# 加载数据集
df = pd.read_csv('.\data2.csv')

# 将 out_textValue 列按 / 分割成多列，若缺少数据则用零代替
split_data = df['out_textValue'].str.split('/', expand=True).fillna(0)
print(split_data.shape)
# 给新列命名
split_data.columns = ['width', 'length']

# 将新列与原数据合并
df = pd.concat([df, split_data], axis=1)

# 将结果保存为新的 CSV 文件
csv_path = '.\data2f.csv'
df.to_csv(csv_path)