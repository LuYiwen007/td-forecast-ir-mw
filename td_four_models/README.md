# 四份完整模型工程与训练步骤

这里是 **2种网络结构 × 2种实现框架**，共4份完整工程。每份包含对应模型、公共模块、数据处理、训练损失、训练／预测入口、依赖配置和中文说明；可以单独复制该目录使用，不需要从旧项目或其它工程导入代码。

| 目录 | 对应模型 | 框架 |
|---|---|---|
| [01_early_pytorch](01_early_pytorch/README.md) | 31通道联合卷积＋浅层特征跳连＋CBAM | Python / PyTorch |
| [02_dual_pytorch](02_dual_pytorch/README.md) | 红外／微波双分支＋中间融合＋CBAM | Python / PyTorch |
| [03_early_mlx_swift](03_early_mlx_swift/README.md) | 31通道联合卷积＋浅层特征跳连＋CBAM | Swift / MLX |
| [04_dual_mlx_swift](04_dual_mlx_swift/README.md) | 红外／微波双分支＋中间融合＋CBAM | Swift / MLX |

旧工程`td_forecast_models`保留；四份新工程的代码、运行输出彼此独立。原始数据统一从下列位置只读加载，不复制到每份工程：

```text
/Users/luyiwen/Library/Mobile Documents/com~apple~CloudDocs/大三上/随机信号分析/Project/data
```

## 训练前先了解

- 默认采用12h红外历史目录，IR为7通道，8张RGB微波产品为24颜色通道；它们不是31个物理波段。
- 数据清单保持课程原train／val／test划分；完整配对数量为380／42／55。检查时这些配对文件均已驻留，之前验证集的iCloud占位问题已消除。以后若系统移除本地副本，加载器会重新提示下载。
- 当前任务是课程标注的发展期TD检测，以及这些目标24h后的位置和等级／状态预测。配对训练未来标签仅TD161、TS221、STS20，TY／ET没有正样本。
- 输出JSON数值结果与640×640标注图；背景为当前红外观测，标注未来位置和等级。它不是未来红外辐射场的生成预测。
- 所有工程种子限制在闭区间`[1010,1100]`，默认1010。训练用train更新参数，用val选择best；test留给最终评价。

完整的数据与环境就绪记录见[DATA_READINESS.md](DATA_READINESS.md)。

四份工程的独立构建、短程训练及搬移验证均已完成，见[VERIFICATION.md](VERIFICATION.md)。交付时未自动启动正式50轮训练。

## 一、训练PyTorch版本

以下以方案1为例；训练方案2只需把第一行目录换成`02_dual_pytorch`。

```bash
cd /Users/luyiwen/Documents/Codex/2026-11-01/xian/td_four_models/01_early_pytorch

# 1. 创建本目录.venv并安装依赖；首次使用执行。
bash setup.sh

# 2. 从原数据目录生成本工程的train/val/test清单。
bash prepare.sh

# 3. 先用4个真实样本、64输入、2次更新检查训练与预测流程。
bash smoke_test.sh

# 4. 正式训练：原始640输入、width32、batch2、50轮。
bash train.sh --seed 1010 --epochs 50 --batch-size 2 --output runs/train_seed1010
```

脚本会自动使用本目录的Python虚拟环境，无需先手工激活。安装依赖时需要联网；如果使用已有的兼容Python环境，可显式设置`PYTHON_BIN=/绝对路径/python`，它只提供解释器和已安装的第三方库，模型源码仍来自当前目录。

查看验证指标并生成一张预测图：

```bash
bash evaluate.sh --checkpoint runs/train_seed1010/best.pt \
  --manifest manifests/val.jsonl --output runs/validation_seed1010

bash predict.sh --checkpoint runs/train_seed1010/best.pt \
  --manifest manifests/val.jsonl --limit 1 --output runs/predictions_seed1010
```

输出位置：

- `runs/train_seed1010/best.pt`：验证损失最低轮的权重。
- `runs/train_seed1010/last.pt`：最近一轮的权重。
- `runs/train_seed1010/history.jsonl`：每轮训练及验证记录。
- `runs/predictions_seed1010/`：预测JSON、640×640 PNG。

`smoke_test.sh`产生的是流程测试权重，不能当作正式结果。已有权重的训练目录会拒绝覆盖；再次训练时换一个`--output`目录。

## 二、训练Swift / MLX版本

以下以方案1为例；训练方案2只需把第一行目录换成`04_dual_mlx_swift`。需要Apple Silicon Mac及完整Xcode／Metal工具链。

```bash
cd /Users/luyiwen/Documents/Codex/2026-11-01/xian/td_four_models/03_early_mlx_swift

# 1. 创建预处理用Python环境，准备本目录MLX依赖并编译Swift程序。
bash setup.sh

# 2. 仅转换4个真实训练样本，先检查小规模流程。
bash prepare.sh --smoke
bash smoke_test.sh

# 3. 正式实验前转换全部train和val，默认640输入。
bash prepare.sh

# 4. 独立训练Swift模型。
bash train.sh --seed 1010 --epochs 50 --batch-size 2 --output runs/train_seed1010
```

完整640数据转换为float32二进制后，每份Swift工程的train+val约 **26.16 GiB**；两份均独立转换约 **52.32 GiB**，另需环境、构建及权重空间。代码默认不自动启动完整转换或50轮训练；这些操作由上述命令明确启动。预处理Python只需要NumPy／Pillow，实际训练、求导及优化在Swift／MLX中执行。

训练保存：

- `runs/train_seed1010/best.json`与`best.safetensors`：最佳模型元数据和权重，需一起保留。
- `runs/train_seed1010/last.json`与`last.safetensors`：最新模型。
- 同目录还有优化器状态和`history.json`。

训练后直接生成一张验证图，默认选取本目录已转换的第一个验证样本：

```bash
bash predict.sh --checkpoint runs/train_seed1010/best.json \
  --output runs/predictions_seed1010
```

也可以加`--input prepared/full/val/样本名/manifest.json`指定单个样本。不同于PyTorch的JSONL清单，这里的单样本JSON描述Swift读取的二进制张量。

## 三、常用参数怎么选

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--epochs` | 50 | 完整遍历训练集的轮数 |
| `--batch-size` | 2 | 每次更新同时处理的样本数；内存不足先改1 |
| `--seed` | 1010 | 控制随机初始化和顺序；允许1010—1100 |
| `--width` | 32 | 网络基础通道宽度；改变后两个方案都用相同设置进行比较 |
| `--output` | PyTorch为`runs/train`，Swift为`runs/formal` | 权重及日志保存目录；上述教程明确指定为`runs/train_seed1010` |

PyTorch默认`--device auto`；Swift默认使用MLX设备，可按单工程说明指定CPU。在自动化沙箱里检测不到GPU不代表正常本机终端不能使用GPU。

先确认一个工程能完成“小规模检查 → 完整训练 → 加载best预测”，再运行其它工程。研究比较时，在同一框架内比较两种架构，并保持输入、划分、种子和超参数一致；跨框架随机轨迹不同，不把差异直接归因于网络结构。

## 四、代码从哪里改

- PyTorch工程：`tdforecast/model_early.py`或`model_dual.py`是该工程唯一模型定义；公共层在`model_common.py`，损失在`losses.py`，训练循环在`engine.py`。
- Swift工程：`apple/Sources/TDMLX/EarlyFusionModel.swift`或`DualFusionModel.swift`是该工程唯一模型定义；公共层在`Models.swift`，损失在`Losses.swift`，训练循环在`main.swift`。
- `setup.sh`：安装与编译；`prepare.sh`：数据准备；`train.sh`：正式训练；`smoke_test.sh`：小规模流程检查；`predict.sh`：加载模型生成结果。
- 每个目录的`README.md`都包含独立运行步骤，复制其中任何一份目录时一并保留其全部源码和配置文件。
