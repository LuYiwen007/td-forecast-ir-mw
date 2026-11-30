# 红外／微波双分支融合 · PyTorch独立工程

本目录包含这个模型全部代码、数据读取、训练、预测和测试。可以单独移动或复制；不导入父目录或其他模型工程。原始大数据保留在用户指定的data目录，`manifests/`仅保存索引和标签。

## 按顺序训练

在终端进入本目录后运行：

```bash
./setup.sh
./prepare.sh
./test.sh
./smoke_test.sh --output runs/smoke_1010
./train.sh --output runs/train_1010 --seed 1010
```

- `setup.sh`需要Python 3.10以上，创建本目录`.venv`并安装依赖。若系统默认版本较旧：`PYTHON_BIN=/path/to/python3 ./setup.sh`。
- `prepare.sh`默认使用`/Users/luyiwen/Library/Mobile Documents/com~apple~CloudDocs/大三上/随机信号分析/Project/data`，12h历史、IR/MW精确目录时间配对；不改原数据。换位置用`./prepare.sh --data-root "/你的/data/路径"`。
- `smoke_test.sh`固定默认64像素、width8、batch2、4个训练样本、2次梯度更新，随后自动生成1张640×640演示PNG和JSON。它验证流程，不能证明预测有效。
- `train.sh`默认640像素、width32、batch2、50轮，使用train和val索引。训练自动选择CUDA／MPS／CPU；可附加`--device cpu`、`--epochs 100`等参数。显存不足先试`--batch-size 1`；改变`--image-size`属于新的实验配置。
- 初始种子接受闭区间**1010—1100**，默认1010；不会自动运行91次。训练目录已有`last.pt`时拒绝覆盖，换一个`--output`。
- 本次准备时，train／val／test配对样本均已驻留本机。之后若iCloud卸载了文件，先在Finder执行“立即下载／保留下载”，再正式训练；不跳过验证集。

## 查看训练结果、预测和评估

```bash
./predict.sh --checkpoint runs/train_1010/best.pt --limit 1 --output runs/val_predictions
./evaluate.sh --checkpoint runs/train_1010/best.pt --output runs/val_evaluation
```

预测和评估默认用验证集，最后一次独立测试显式指定：

```bash
./evaluate.sh --checkpoint runs/train_1010/best.pt --manifest manifests/test.jsonl --output runs/final_test
```

训练输出`last.pt`、验证损失最优的`best.pt`、`config.json`和`history.jsonl`。JSON记录位置、等级概率和数据／模型配置。PNG是在**当前红外底图**绘制24小时后位置和等级，保持640×640；不是生成的未来红外观测。查看smoke权重需显式`--allow-smoke`。

```bash
./predict.sh --checkpoint runs/smoke_1010/last.pt --manifest runs/smoke_1010/smoke_input.jsonl --allow-smoke --limit 1
```

命令行固定为`dual`模型，没有切换模型的选项；其他模型的checkpoint会被拒绝。本模型原有同架构checkpoint的`model_state`／`model_config`保持可读。所有脚本先进入自身目录，因此可从其他目录调用，也支持含空格的路径。显式`PYTHON_BIN=/path/to/python`可供已有环境验证；普通使用只依赖自己的`.venv`。

## 文件作用

| 文件 | 作用 |
|---|---|
| `tdforecast/model_dual.py` | 本模型的完整网络构造和forward，CBAM在最深残差块相加前 |
| `tdforecast/model_common.py` | 本目录自己的卷积、残差块、CBAM等基础模块 |
| `tdforecast/models.py` | 固定模型工厂与同架构旧checkpoint兼容接口 |
| `tdforecast/data.py`、`manifest.py` | 数据读取、有效像元mask、按时刻生成标签 |
| `tdforecast/targets.py`、`losses.py` | 当前中心热力图、偏移和未来任务监督 |
| `tdforecast/engine.py`、`cli.py` | 训练、checkpoint保存与评估入口 |
| `tdforecast/prediction.py` | 解码多TD并保存JSON／640图 |
| `scripts/` | 数据索引与smoke输入准备 |
| `tests/` | 单模型和数据／损失／坐标流程验证 |
| `docs/data-audit.md` | 实际数据内容与标签限制审计 |
| `docs/verification.md` | 本独立工程的实际验证记录 |

## 数据和研究限制

输入为7帧红外加8张RGB微波伪彩色图（24颜色通道）。白色微波缺测mask是启发式；每产品真实采集时刻缺失，目录同T不代表已证实无业务时间泄漏。

保留课程标注的发展期TD；原图存在未标出的减弱TD，不能宣称覆盖所有JMA grade2。配对train／val／test为380／42／55图，均没有无TD整图。五输出类别TD／TS／STS／TY／ET中实际只有前三类有训练样本，TY／ET概率没有学习证据；ET是生命周期状态。未来风速000不当真实零风速，当前用JMA等级监督。

单次两步smoke只证明代码能运行。正式结论需要完整训练、验证、保留测试集评估，并与持续性位置／保持TD等级等简单基线比较。


## 第二轮实验：仅位移头LeakyReLU（2026-11-29）

第一轮整个runs目录已归档为runs_round1_relu_20261129；其中train_seed1010保留原best/last、日志与配置，source_snapshot保留原代码及数据清单。
本轮仅future_delta_head的中间ReLU改为LeakyReLU(negative_slope=0.1)。其余激活、输出层线性、初始化、损失和训练超参数保持原设置，以检验单项改动。
训练检查点记录future_delta_activation；load_checkpoint对没有此标记的旧权重自动使用原ReLU，保留旧结果语义。
新训练从随机初始化开始，不自动加载第一轮权重。PyCharm模块名仍tdforecast.cli，工作目录不变，Parameters可设置：

```text
train --train-manifest manifests/train.jsonl --val-manifest manifests/val.jsonl --epochs 50 --batch-size 2 --seed 1010 --output runs/round2_leaky_seed1010
```

也可使用bash train.sh --output runs/round2_leaky_seed1010。评价/预测的--checkpoint相应为runs/round2_leaky_seed1010/best.pt。
旧权重评价路径为runs_round1_relu_20261129/train_seed1010/best.pt。
LeakyReLU可保留负区间梯度，但是否改善检测/位置误差需重新训练验证，不能仅据测试通过判断性能。
