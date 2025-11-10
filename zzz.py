import pandas as pd
import numpy as np

# 创建一个DataFrame
df = pd.DataFrame([[4, 9]] * 3, columns=['A', 'B'])
print("Original DataFrame:")
print(df.shape)

# 应用一个函数来计算每一列的总和
column_sums = df.apply(np.sum, axis=0)

# 应用一个函数来计算每一行的总和
row_sums = df.apply(np.sum, axis=0)
print("Column sums:")
print(column_sums)
