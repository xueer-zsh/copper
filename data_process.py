import pandas as pd
import numpy as np

            
# 路径处理（避免转义警告，跨平台兼容）
input_csv = "./data.csv"
output_csv = "./dataf2.csv"  # 覆盖原文件，如需保留原文件可改为 "./data_processed.csv"

# 读取CSV（自动适配中文编码，解决解码错误）
try:
    df = pd.read_csv(input_csv, encoding='gbk')
except UnicodeDecodeError:
    try:
        df = pd.read_csv(input_csv, encoding='gb2312')
    except UnicodeDecodeError:
        df = pd.read_csv(input_csv, encoding='utf-8')

# 记录原始数据行数（方便核对删除情况）
original_rows = len(df)
print(f"原始数据总行数：{original_rows} 行（每行7个值）")




# 数值清洗：处理诸如 '24/22'、空格、逗号等字符串，转换为数值；
# 目标列中的非法值样本将被丢弃，静态列中的缺失将用中位数填充。
def process_value(x):
    # 处理单个元素
    try:
        # 如果是数值，直接返回
        if isinstance(x, (int, float, np.number)):
            return float(x)
        # 如果是字符串，处理特殊格式
        elif isinstance(x, str):
            s = x.strip().replace(',', '')  # 去除空格和逗号
            if '/' in s:
                # 分割并取有效部分计算平均值
                parts = [p.strip() for p in s.split('/') if p.strip()]
                valid_parts = []
                for p in parts:
                    try:
                        valid_parts.append(float(p))
                    except:
                        continue
                if valid_parts:  # 确保有有效数值
                    return sum(valid_parts) / len(valid_parts)
            # 尝试直接转数值
            return pd.to_numeric(s, errors='coerce')
        else:
            return np.nan  # 其他类型返回NaN
    except:
        return np.nan

# 对每列应用处理函数
for c in df.columns:
    df[c] = df[c].apply(process_value)
            
# 第一步：删除含空值/无值的行（NaN、空字符串等）
df_before_zero = df.copy()
df = df.dropna(how='any')  # 只要任意一列无值（NaN），就删除整行
deleted_nan_rows = len(df_before_zero) - len(df)
print(f"已删除含空值/无值的行：{deleted_nan_rows} 行")

# 第二步：删除含零值的行（只要任意一列有0，就删除整行）
df_before_zero = df.copy()
df = df[(df != 0).all(axis=1)]  # 所有列都不为0才保留
deleted_zero_rows = len(df_before_zero) - len(df)
print(f"已删除含零值的行：{deleted_zero_rows} 行")

# 统计
remaining_rows = len(df)
total_deleted = original_rows - remaining_rows
print(f"总计删除行数：{total_deleted} 行（空值行 {deleted_nan_rows} 行 + 零值行 {deleted_zero_rows} 行）")
print(f"剩余有效数据行数：{remaining_rows} 行（每行7个值均非空、非0）")

if remaining_rows == 0:
    raise ValueError("删除空值行和零值行后无剩余数据！请检查原始CSV文件的数据质量。")

# 检查（确保计算时数据完整）
required_cols = ['width','length','thickness', 'aperture']
if not set(required_cols).issubset(df.columns):
    missing = [col for col in required_cols if col not in df.columns]
    raise ValueError(f"CSV文件缺少必要列：{missing}，无法计算'area','ar'列")

df['area'] = (df['width'] * df['length']).round(5)
df['ar'] = (df['thickness'] / df['aperture']).round(5)

#将'ar'列移动到合适位置,将'ar'列插入到'aperture'列之后（符合需求位置）
width_idx = df.columns.get_loc('width')
aperture_idx = df.columns.get_loc('aperture')
new_columns = df.columns[:width_idx+1].tolist() + ['area'] + df.columns[width_idx+1:aperture_idx+1].tolist() + ['ar']+ df.columns[aperture_idx+1:-2].tolist()
print(f"'ar'列新位置索引：{aperture_idx + 1}")
print(f"'area'列新位置索引：{width_idx + 2}")
df = df.reindex(columns=new_columns)
print(f"新列顺序：{new_columns}")

# 保存处理后的CSV（使用UTF-8编码，兼容性更好）
df.to_csv(output_csv, index=False, encoding='utf-8')

print(f"\n✅ 处理完成！")
print(f"📁 输出文件：{output_csv}")
print(f"📊 最终数据：{remaining_rows} 行（每行9个值：原7列 + 新增’area’'ar'列）")
print(f"📈 'area'列统计信息：\n{df['area'].describe()}")
print(f"📈 'ar'列统计信息：\n{df['ar'].describe()}")