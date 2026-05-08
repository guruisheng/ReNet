import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import re

# --- 1. 读取与清洗数据 ---
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, 'summary_table.xlsx')

# 输出文件夹
OUTPUT_DIR = os.path.join(script_dir, 'line_charts_output')
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

try:
    # 读取 Excel
    df = pd.read_excel(file_path, engine='openpyxl')

    # 修正列名
    if 'Unnamed: 1' in df.columns:
        df.rename(columns={'Unnamed: 1': 'Method'}, inplace=True)
    if '采样节点数' in df.columns:
        df.rename(columns={'采样节点数': 'number_of_sampling_nodes'}, inplace=True)

    # 数据清洗
    df['number_of_sampling_nodes'] = df['number_of_sampling_nodes'].astype(str).str.strip()
    df['number_of_sampling_nodes'].replace('nan', np.nan, inplace=True)
    df['number_of_sampling_nodes'] = df['number_of_sampling_nodes'].ffill()
    df['Method'] = df['Method'].astype(str).str.strip()
    df = df[df['Method'] != 'nan']

    print("数据读取成功！")

except Exception as e:
    print(f"读取失败: {e}")
    exit()


# --- 2. 解析数据的函数 ---
def parse_mean_std(value_str):
    if not isinstance(value_str, str):
        return 0.0, 0.0
    match = re.search(r"(\d+\.?\d*)\s*±\s*(\d+\.?\d*)", value_str)
    if match:
        return float(match.group(1)), float(match.group(2))
    match_single = re.search(r"(\d+\.?\d*)", value_str)
    if match_single:
        return float(match_single.group(1)), 0.0
    return 0.0, 0.0


# --- 3. 配置颜色与线型映射 ---
all_methods = df['Method'].unique()
styles = {}

for m in all_methods:
    if "ReNet" in m or "Ours" in m:
        styles[m] = {'color': '#E41A1C', 'marker': 'o', 'linestyle': '-'}  # 深红，有连线
    elif "ResInf" in m:
        styles[m] = {'color': '#4DAF4A', 'marker': 's', 'linestyle': 'None'}  # 绿色，无连线
    elif "JGM" in m:
        styles[m] = {'color': '#377EB8', 'marker': '^', 'linestyle': '-'}  # 蓝色，有连线
    elif "GBB" in m:
        styles[m] = {'color': '#984EA3', 'marker': 'D', 'linestyle': 'None'}  # 紫色，无连线
    else:
        styles[m] = {'color': '#999999', 'marker': 'v', 'linestyle': ':'}


# --- 全局排序逻辑：1. ReNet, 2. JGM, 3. GBB, 4. ResInf ---
def method_sort_key(x):
    if "ReNet" in x or "Ours" in x: return 0
    if "JGM" in x: return 1
    if "GBB" in x: return 2
    if "ResInf" in x: return 3
    return 4


# --- 4. 绘图配置 ---
metrics = ['Graph Accuracy', 'Graph F1', 'Graph MCC']
sampling_groups = df['number_of_sampling_nodes'].unique()

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['font.size'] = 16

# X轴标签格式化
formatted_labels = []
for label in sampling_groups:
    try:
        val = float(label)
        formatted_labels.append(f"{int(val * 100)}%")
    except ValueError:
        formatted_labels.append(label)

x_positions = np.arange(len(sampling_groups))

# --- 5. 动态折线绘图逻辑 ---
legend_handles = {}

for metric in metrics:
    plt.figure(figsize=(8, 6))
    ax = plt.gca()

    # 应用新的排序逻辑
    sorted_methods = sorted(all_methods, key=method_sort_key)

    jgm_last_data = None
    gbb_first_data = None

    for method in sorted_methods:
        method_data = df[df['Method'] == method]

        x_vals = []
        y_means = []
        y_stds = []

        for x_idx, group_name in enumerate(sampling_groups):
            row = method_data[method_data['number_of_sampling_nodes'] == group_name]
            if not row.empty:
                val_str = str(row[metric].values[0])
                mean, std = parse_mean_std(val_str)
                if mean > 0:
                    x_vals.append(x_idx)
                    y_means.append(mean)
                    y_stds.append(std)

        if not x_vals:
            continue

        x_vals = np.array(x_vals)
        y_means = np.array(y_means)
        y_stds = np.array(y_stds)
        style = styles.get(method, {'color': '#999999', 'marker': 'o', 'linestyle': '-'})

        # 绘制主线
        line, = ax.plot(x_vals, y_means,
                        color=style['color'],
                        label=method,
                        marker=style['marker'],
                        linestyle=style['linestyle'],
                        linewidth=2.5,
                        markersize=8,
                        zorder=3)

        # 绘制误差区域或误差棒
        if len(x_vals) >= 2 and style['linestyle'] != 'None':
            ax.fill_between(x_vals, y_means - y_stds, y_means + y_stds,
                            color=style['color'],
                            alpha=0.15, zorder=2)
        else:
            ax.errorbar(x_vals, y_means, yerr=y_stds,
                        color=style['color'], fmt='none',
                        capsize=5, elinewidth=2, alpha=0.6, zorder=2)

        # 提取数据用于桥接
        if method == "JGM":
            jgm_last_data = (x_vals[-1], y_means[-1], y_stds[-1])
        elif method == "GBB":
            gbb_first_data = (x_vals[0], y_means[0], y_stds[0])

        # 收集图例
        if method not in legend_handles:
            legend_handles[method] = line

    # ================== 桥接 JGM 和 GBB ==================
    if jgm_last_data and gbb_first_data:
        bridge_x = [jgm_last_data[0], gbb_first_data[0]]
        bridge_y_mean = [jgm_last_data[1], gbb_first_data[1]]
        bridge_y_lower = [jgm_last_data[1] - jgm_last_data[2], gbb_first_data[1] - gbb_first_data[2]]
        bridge_y_upper = [jgm_last_data[1] + jgm_last_data[2], gbb_first_data[1] + gbb_first_data[2]]
        bridge_color = styles.get('JGM', {}).get('color', '#92C1DE')

        ax.plot(bridge_x, bridge_y_mean, color=bridge_color, linestyle='-.', linewidth=2.5, zorder=2)
        ax.fill_between(bridge_x, bridge_y_lower, bridge_y_upper, color=bridge_color, alpha=0.15, zorder=1)
    # =====================================================

    # 图表装饰
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)

    plt.xticks(x_positions[::2], [formatted_labels[i] for i in range(0, len(formatted_labels), 2)], fontsize=13)
    plt.yticks(fontsize=13)
    ax.set_ylabel("F1-score (graphs)", fontsize=15)
    ax.set_xlabel("Number of sampling nodes", fontsize=15)

    plt.tight_layout()

    # 保存图表
    filename = f"{metric.replace(' ', '_')}_line.tiff"
    save_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(save_path, dpi=1200, bbox_inches='tight', format='tiff', pil_kwargs={"compression": None})
    print(f"已保存折线图: {save_path}")

    plt.close()

# ==============================================================================
# 6. 单独绘制并保存图例 (垂直排列)
# ==============================================================================
# 使用新的排序函数 method_sort_key 来控制图例顺序
sorted_legend_keys = sorted(legend_handles.keys(), key=method_sort_key)
handles_list = [legend_handles[k] for k in sorted_legend_keys]
labels_list = sorted_legend_keys

# 创建图例画板：竖向排列，调整高宽比例
fig_legend = plt.figure(figsize=(2, 3))

# ncol=1 使得图例竖向排列
plt.legend(handles_list, labels_list, loc='center', ncol=1, frameon=False, fontsize=16)
plt.axis('off')

# 保存单独的图例文件
legend_save_path = os.path.join(OUTPUT_DIR, "standalone_legend_line.tiff")
fig_legend.savefig(legend_save_path, dpi=1200, bbox_inches='tight', format='tiff', pil_kwargs={"compression": None})
plt.close(fig_legend)

print("\n--- 处理完成 ---")
print(f"各指标折线图表及竖版单独图例已保存至: {OUTPUT_DIR}")




