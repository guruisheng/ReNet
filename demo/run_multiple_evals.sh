#!/bin/bash

#================================================================
# 1. 配置
#================================================================

# --- 要运行的独立实验次数 ---
N_RUNS=50

# --- Python 脚本名称 ---
PYTHON_SCRIPT="resilience_inf.py"




# --- 固定的参数 (这些必须与你加载的模型和数据相匹配) ---
MODEL_PATH="./tested_model_epoch_99.pt"
TEST_DATA_DIR="./test_dataset"
MECH=1
GPU_ID=1




# --- 输出配置 ---
# 用于存储每次运行的完整日志
OUTPUT_LOG_DIR="evaluation_logs_$(date +%Y%m%d_%H%M%S)"
# 用于存储解析后的关键指标 (CSV格式)
AGGREGATE_RESULTS_FILE="${OUTPUT_LOG_DIR}/all_metrics_with_jgm.csv"

#================================================================
# 2. 脚本执行
#================================================================

# 检查 Python 脚本是否存在
if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "错误: Python 脚本 '$PYTHON_SCRIPT' 未找到！"
    exit 1
fi

# 创建日志目录
mkdir -p "$OUTPUT_LOG_DIR"
echo "将保存 $N_RUNS 次运行的日志到: $OUTPUT_LOG_DIR"

# 初始化 CSV 聚合文件并写入表头
# (v3: 扩展了 JGM 指标的表头)
echo "run_seed,node_acc,node_f1_macro,node_f1_0,node_f1_1,node_rmse_thr,node_mae_thr,node_rmse_xeff,node_mae_xeff,graph_acc_model,graph_f1_model,graph_mcc_model,graph_acc_gbb,graph_f1_gbb,graph_mcc_gbb,graph_acc_jgm,graph_f1_jgm,graph_mcc_jgm,truth_count_0,truth_count_1,truth_count_2,model_count_0,model_count_1,model_count_2,jgm_count_0,jgm_count_1,jgm_count_2" > "$AGGREGATE_RESULTS_FILE"

echo "开始 $N_RUNS 次独立评估运行..."

# --- 主循环 ---
for i in $(seq 1 $N_RUNS)
do
    CURRENT_SEED=$i
    LOG_FILE="${OUTPUT_LOG_DIR}/run_seed_${CURRENT_SEED}.log"
    
    echo "--- 运行 $i / $N_RUNS (Seed: $CURRENT_SEED) ---"
    
    # 运行 Python 脚本
    #
    # (v3: 确保使用 --mech 1 (或其他正确的值) 来匹配模型和数据)
    output=$(python $PYTHON_SCRIPT \
        --model_path "$MODEL_PATH" \
        --test_data_dir "$TEST_DATA_DIR" \
        --mech $MECH \
        --gpu $GPU_ID \
        --seed $CURRENT_SEED \
        2>&1) # 捕获标准输出和标准错误

    # 检查 Python 脚本是否成功运行
    if [ $? -ne 0 ]; then
        echo "  错误: Python 脚本运行失败 (Seed: $CURRENT_SEED)。日志已保存到 $LOG_FILE"
        echo "$output" > "$LOG_FILE"
        # (v3: 扩展了错误行的列数以匹配新表头)
        echo "$CURRENT_SEED,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR" >> "$AGGREGATE_RESULTS_FILE"
        continue
    fi
    
    # 保存该次运行的完整日志
    echo "$output" > "$LOG_FILE"
    
    # --- 解析所有指标 (v3) ---
    #
    # 辅助函数用于从 PrettyTable 行中提取第三列的值
    parse_metric() {
        echo "$output" | grep "$1" | awk -F '|' '{print $3}' | tr -d ' '
    }

    # 解析节点指标
    node_acc=$(parse_metric "Node Class Accuracy")
    node_f1_macro=$(parse_metric "Node F1 (macro)")
    node_f1_0=$(parse_metric "Node F1 (Class 0)")
    node_f1_1=$(parse_metric "Node F1 (Class 1)")
    node_rmse_thr=$(parse_metric "Node Threshold Reg RMSE")
    node_mae_thr=$(parse_metric "Node Threshold Reg MAE")
    node_rmse_xeff=$(parse_metric "Node Xeff Reg RMSE")
    node_mae_xeff=$(parse_metric "Node Xeff Reg MAE")
    
    # 解析模型图指标
    graph_acc_model=$(parse_metric "Graph Accuracy (Model)")
    graph_f1_model=$(parse_metric "Graph F1 (Model)")
    graph_mcc_model=$(parse_metric "Graph MCC (Model)")
    
    # 解析 GBB 图指标
    graph_acc_gbb=$(parse_metric "Graph Accuracy (GBB)")
    graph_f1_gbb=$(parse_metric "Graph F1 (GBB)")
    graph_mcc_gbb=$(parse_metric "Graph MCC (GBB)")

    # (v3: 解析 JGM 图指标)
    graph_acc_jgm=$(parse_metric "Graph Accuracy (JGM)")
    graph_f1_jgm=$(parse_metric "Graph F1 (JGM)")
    graph_mcc_jgm=$(parse_metric "Graph MCC (JGM)")

    # 辅助函数用于解析 "X / Y / Z" 格式的计数
    parse_counts() {
        counts_str=$(echo "$output" | grep "$1" | awk -F '|' '{print $3}' | tr -d ' ')
        c0=$(echo "$counts_str" | cut -d'/' -f1)
        c1=$(echo "$counts_str" | cut -d'/' -f2)
        c2=$(echo "$counts_str" | cut -d'/' -f3)
        # 返回逗号分隔的字符串
        echo "${c0:-ERROR},${c1:-ERROR},${c2:-ERROR}"
    }

    # 解析标签计数
    truth_counts=$(parse_counts "Truth Label Count")
    model_counts=$(parse_counts "Model Label Count")
    # (v3: 解析 JGM 标签计数)
    jgm_counts=$(parse_counts "JGM Label Count")
    
    # 检查是否有任何解析失败 (v3: 增加了 JGM 指标检查)
    if [ -z "$node_acc" ] || [ -z "$graph_f1_model" ] || [ -z "$graph_f1_jgm" ] || [ -z "$truth_counts" ] || [ -z "$model_counts" ] || [ -z "$jgm_counts" ]; then
        echo "  错误: 无法从日志中解析所有指标 (Seed: $CURRENT_SEED)。请检查 $LOG_FILE"
        echo "$CURRENT_SEED,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR" >> "$AGGREGATE_RESULTS_FILE"
        continue
    fi
    
    # 将所有解析出的指标附加到 CSV 文件 (v3: 增加了 JGM 指标)
    csv_line="$CURRENT_SEED,$node_acc,$node_f1_macro,$node_f1_0,$node_f1_1,$node_rmse_thr,$node_mae_thr,$node_rmse_xeff,$node_mae_xeff,$graph_acc_model,$graph_f1_model,$graph_mcc_model,$graph_acc_gbb,$graph_f1_gbb,$graph_mcc_gbb,$graph_acc_jgm,$graph_f1_jgm,$graph_mcc_jgm,$truth_counts,$model_counts,$jgm_counts"
    echo "$csv_line" >> "$AGGREGATE_RESULTS_FILE"
    
    echo "  完成. Node F1: $node_f1_macro, Graph F1 (Model): $graph_f1_model, Graph F1 (JGM): $graph_f1_jgm"
done

echo "--- 所有 $N_RUNS 次运行已完成 ---"
echo "聚合结果已保存到 $AGGREGATE_RESULTS_FILE"

#================================================================
# 3. 统计分析
#================================================================

echo "正在计算最终统计数据 (Mean ± Std)..."

# 使用 awk 直接从 CSV 文件计算均值和标准差
# NR > 1 用于跳过表头
# v3: 扩展以计算所有26个指标列 (列 2 到 27) 的统计数据
awk -F',' '
# 定义一个函数来计算和打印指标
function print_stat(name, sum, sq_sum, count) {
    if (count > 0) {
        mean = sum / count;
        std = (count > 1) ? sqrt(sq_sum / count - mean * mean) : 0;
        printf "%-26s: %.4f ± %.4f\n", name, mean, std;
    }
}

NR > 1 && $2 != "ERROR" && $2 != "PARSE_ERROR" {
    # 累加每一列
    for (i = 2; i <= 27; i++) {
        sum[i] += $i;
        sq_sum[i] += $i * $i;
    }
    count++;
}
END {
    if (count > 0) {
        printf "\n--- 最终科学报告指标 (N=%d) ---\n", count;
        
        print "\n[节点级别指标]";
        print_stat("Node Class Accuracy", sum[2], sq_sum[2], count);
        print_stat("Node F1 (macro)", sum[3], sq_sum[3], count);
        print_stat("Node F1 (Class 0)", sum[4], sq_sum[4], count);
        print_stat("Node F1 (Class 1)", sum[5], sq_sum[5], count);
        print_stat("Node Threshold Reg RMSE", sum[6], sq_sum[6], count);
        print_stat("Node Threshold Reg MAE", sum[7], sq_sum[7], count);
        print_stat("Node Xeff Reg RMSE", sum[8], sq_sum[8], count);
        print_stat("Node Xeff Reg MAE", sum[9], sq_sum[9], count);
        
        print "\n[图级别指标 (模型)]";
        print_stat("Graph Accuracy (Model)", sum[10], sq_sum[10], count);
        print_stat("Graph F1 (Model)", sum[11], sq_sum[11], count);
        print_stat("Graph MCC (Model)", sum[12], sq_sum[12], count);

        print "\n[图级别指标 (GBB 基线)]";
        print_stat("Graph Accuracy (GBB)", sum[13], sq_sum[13], count);
        print_stat("Graph F1 (GBB)", sum[14], sq_sum[14], count);
        print_stat("Graph MCC (GBB)", sum[15], sq_sum[15], count);

        print "\n[图级别指标 (JGM 基线)]";
        print_stat("Graph Accuracy (JGM)", sum[16], sq_sum[16], count);
        print_stat("Graph F1 (JGM)", sum[17], sq_sum[17], count);
        print_stat("Graph MCC (JGM)", sum[18], sq_sum[18], count);

        print "\n[图标签分布 (真实)]";
        print_stat("Truth Label Count (0)", sum[19], sq_sum[19], count);
        print_stat("Truth Label Count (1)", sum[20], sq_sum[20], count);
        print_stat("Truth Label Count (2)", sum[21], sq_sum[21], count);

        print "\n[图标签分布 (模型)]";
        print_stat("Model Label Count (0)", sum[22], sq_sum[22], count);
        print_stat("Model Label Count (1)", sum[23], sq_sum[23], count);
        print_stat("Model Label Count (2)", sum[24], sq_sum[24], count);

        print "\n[图标签分布 (JGM)]";
        print_stat("JGM Label Count (0)", sum[25], sq_sum[25], count);
        print_stat("JGM Label Count (1)", sum[26], sq_sum[26], count);
        print_stat("JGM Label Count (2)", sum[27], sq_sum[27], count);

    } else {
        print "\n错误: 没有成功运行的数据可用于统计。";
    }
}' "$AGGREGATE_RESULTS_FILE"


