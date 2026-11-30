# 方案4：Early三尺度融合网络

本目录是独立的PyTorch实验工程，模型标识为`early_multiscale`。相对原Early只增加/8中间尺度的线性横向投影和融合，推荐实验仍采用联合微调，不混入方案3的阶段训练。

## 网络变化

640×640输入时，浅层特征为64×160×160，中层为128×80×80，深层为256×40×40。原Early只直接融合浅层/4与深层/16；新网络把中层经1×1线性卷积降为64通道，再上采样到160×160，与另两路相加，随后接原空间融合层与四个输出头。深层CBAM、位移LeakyReLU、输入掩码和输出语义均保留。

新增`middle_lateral.weight`有8192个参数，width32时总参数从1523276增加到1531468。该线性投影初始为零，加载共同起点后所有输出与原Early严格相同；线性支路能够在第一次更新时获得梯度。这里的零初始化只针对新增支路，不重置原预测头。

`checkpoints/start_round2_seed1010.pt`逐字节复制自原Early完整训练的第二轮best.pt，与方案3相同。训练入口显式允许early→early_multiscale迁移，只允许缺少新增的middle_lateral.weight，其他缺键或多余键都会报错。新保存的检查点标记为early_multiscale，推理时严格加载。

## PyCharm运行

打开本目录为项目，复用原Early的`.venv/bin/python`解释器。模块名称为`tdforecast.cli`，工作目录为本目录。

```text
compare-training --arms joint --checkpoint checkpoints/start_round2_seed1010.pt --train-manifest manifests/train.jsonl --val-manifest manifests/val.jsonl --steps 1900 --eval-every 190 --batch-size 2 --lr 0.0001 --seed 1010 --threshold 0.12 --output runs/scheme4_multiscale_seed1010
```

也可运行`bash train.sh`。只执行A联合微调，追加1900步（380训练场景、batch2时相当于10轮），每190步在42个验证场景上评估。与原方案A保留相同的固定BN统计量和优化器重置策略。

本轮不加入新NMS或改变原预测头初始化。候选后处理、损失、数据划分、种子和预算与对照统一；测试集保留到最终流程固定后。

## 输出与评价

输出根目录为`runs/scheme4_multiscale_seed1010`，包含`comparison.json`和`A_joint`。后者保存`best_detection.pt`、`best_position.pt`、`last.pt`、配置和日志。检测权重按固定阈值下的3°中心F1选择，位置权重按真实当前中心处的未来位置MAE选择；没有自动保证两种最优是同一权重。

```text
evaluate --checkpoint runs/scheme4_multiscale_seed1010/A_joint/best_detection.pt --manifest manifests/val.jsonl --threshold 0.12 --output runs/scheme4_val_detection
```

```text
evaluate --checkpoint runs/scheme4_multiscale_seed1010/A_joint/best_position.pt --manifest manifests/val.jsonl --threshold 0.12 --output runs/scheme4_val_position
```

```text
predict --checkpoint runs/scheme4_multiscale_seed1010/A_joint/best_detection.pt --manifest manifests/val.jsonl --threshold 0.12 --limit 5 --output runs/scheme4_predictions
```

PNG仍为当前红外底图加未来位置/等级标记，不是未来红外生成。原数据仍从Project/data读取；代码、数据清单和起点权重位于本工程，原始数据没有复制。

## 小规模流程检查

```text
compare-training --arms joint --checkpoint checkpoints/start_round2_seed1010.pt --train-manifest "/Users/luyiwen/Documents/Codex/2026-11-01/xian/outputs/td_round2_review_20261130/overfit8_train.jsonl" --steps 2 --eval-every 2 --smoke --output runs/scheme4_flow_check
```

只检查迁移、训练与重载，不能当作精度对比。输出目录已存在需换名称，不会覆盖旧结果。
