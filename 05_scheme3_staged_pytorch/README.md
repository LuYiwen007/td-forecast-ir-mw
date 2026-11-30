# 方案3：检测优先的三阶段训练

本目录是独立的PyTorch实验工程。网络仍为原Early：31通道早期融合、/4与/16特征融合、深层CBAM、检测/偏移/未来位移/未来等级四个输出头。只改变训练流程，不修改原来四个工程。

## 共同实验起点

`checkpoints/start_round2_seed1010.pt`逐字节复制自原Early完整训练的`runs/round2_leaky_seed1010/best.pt`，不是8样本诊断权重。方案4使用相同的起点。数据清单包含380个训练、42个验证及55个保留测试场景；原始数据仍读取Project/data，没有复制原始数据。

本轮不叠加初始化修正或新NMS，保留原数据、损失函数、位移LeakyReLU及CBAM。评估阈值统一0.12；3°中心命中与F1是诊断指标，不是课程官方AP。

## PyCharm运行

打开本目录作为项目，复用原Early的`.venv/bin/python`解释器。运行方式为模块名称`tdforecast.cli`，工作目录必须是本目录。

```text
staged-train --checkpoint checkpoints/start_round2_seed1010.pt --train-manifest manifests/train.jsonl --val-manifest manifests/val.jsonl --detection-steps 950 --forecast-steps 570 --joint-steps 380 --eval-every 190 --batch-size 2 --lr 0.0001 --backbone-lr 0.00001 --seed 1010 --threshold 0.12 --output runs/scheme3_staged_seed1010
```

也可在本目录运行`bash train.sh`。全部阶段自动顺序执行，总计1900次优化器更新。阶段如下：

1. detection：950步，相当于5轮。更新共享特征、检测与当前偏移，优化heatmap+offset；冻结context_projection和两个未来头的权重。共享特征改变时未来输出仍可能改变。
2. forecast：570步，相当于3轮。固定共享特征和检测部分，训练context_projection、future_delta_head、future_grade_head，优化10×位移损失+等级损失；检测输出保持不变。
3. joint：380步，相当于2轮。全部可学习参数更新，恢复原多任务损失。预测头学习率1e-4，特征提取部分1e-5。

所有阶段都使用eval模式固定BN运行统计量，但仍正常反向传播。每阶段重新建立优化器。阶段交接加载本阶段选出的best.pt，起点也参与选择：检测阶段优先F1、同分时优先检测损失；预报阶段优先位置MAE、同分时优先等级准确率；联合阶段优先F1，再比较位置MAE和等级。阶段交接可能回退到较早权重，因此日志区分执行的更新总数与被选中权重的训练步数。

## 输出与评估

输出根目录包含`summary.json`、`baseline_metrics.json`、`config.json`和`best_pipeline.pt`。三个阶段目录各包含`best.pt`、`last.pt`、`best_detection.pt`、`best_position.pt`和`history.jsonl`。优先使用根目录的`best_pipeline.pt`评价整条流程，同时查看其他权重的取舍。

```text
evaluate --checkpoint runs/scheme3_staged_seed1010/best_pipeline.pt --manifest manifests/val.jsonl --threshold 0.12 --output runs/scheme3_val
```

```text
predict --checkpoint runs/scheme3_staged_seed1010/best_pipeline.pt --manifest manifests/val.jsonl --threshold 0.12 --limit 5 --output runs/scheme3_predictions
```

PNG以当前红外为底图，叠加未来中心和等级，不是生成的未来红外观测。现有数据没有覆盖全部5个输出类别的训练样本；不能把未经监督的类别概率当作有验证支持的结果。

## 小规模流程检查

```text
staged-train --checkpoint checkpoints/start_round2_seed1010.pt --train-manifest manifests/train.jsonl --train-limit 8 --detection-steps 1 --forecast-steps 1 --joint-steps 1 --eval-every 1 --smoke --output runs/scheme3_flow_check
```

这个命令只检查阶段切换、冻结和保存流程，不用于模型比较。正式完整训练需要前面的train/val命令。输出目录已存在时换新名称，程序不会覆盖旧实验。
