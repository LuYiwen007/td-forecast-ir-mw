# 31通道早期融合：独立 MLX Swift 工程

本文件夹包含本模型的完整Swift网络、训练/推理代码、Python预处理代码，以及各自本地的MLX/Swift Numerics源码。可以单独移动整个文件夹运行，不需要父工程或另外三个模型的代码。原始课程数据保留在用户指定的数据目录，不复制进工程。

实际架构定义在 `apple/Sources/TDMLX/EarlyFusionModel.swift`，类为 `EarlyFusionModel`；`Models.swift`提供公共卷积、残差、CBAM等层。这个工程固定使用 `early` 架构，会拒绝切换到另一架构及加载另一架构的检查点。网络在Swift中独立训练，损失、自动求导和优化器均由MLX执行。

## 先检查什么

需要Apple Silicon Mac、完整Xcode及Python3。`setup.sh`默认在本目录创建 `.venv`，只安装NumPy和Pillow；不需要PyTorch或原工程Python包。固定的MLX Swift 0.33.0、Swift Numerics 1.1.1及C/C++源码已经包含在 `apple/third_party`，无需联网下载这些源码。版本与来源提交号记录在 `PINNED_VERSIONS.json`，许可证保留。

如Xcode缺少Metal工具链，按系统提示安装：

```bash
xcodebuild -downloadComponent MetalToolchain
```

默认课程数据路径为：

```text
/Users/luyiwen/Library/Mobile Documents/com~apple~CloudDocs/大三上/随机信号分析/Project/data
```

可以用 `DATA_ROOT="其他路径" bash prepare.sh --smoke` 或 `--data-root "其他路径"` 覆盖。预处理保留课程train/val/test划分；训练不读取test。数据加载会检查iCloud文件是否已落盘。

## 第一次运行：先检查训练链路

以下命令在本文件夹执行，也可以从任意目录用脚本绝对路径调用。

```bash
cd "/Users/luyiwen/Documents/Codex/2026-11-01/xian/td_four_models/03_early_mlx_swift"
bash setup.sh
bash prepare.sh --smoke
bash smoke_test.sh
```

这会完成：

1. 构建本工程自己的 `apple/.build/debug/td-mlx` 与同目录 `mlx.metallib`。
2. 根据真实数据创建清单，只将4个训练样本打包为64×64输入；不需要验证集或测试集来完成这个检查。
3. 使用width=8、batch=2、seed=1010训练两步，保存 `runs/smoke/last.json` 和权重。
4. 自动重载该权重，保存 `runs/smoke/prediction/forecast.json` 与640×640 RGB的 `forecast.png`。

这是管线测试，图上有SMOKE标识；两步权重没有预测准确率结论，默认阈值下可能没有检测。首次交付验收产物放在 `runs/verification_smoke`，不会占用你第一次运行的 `runs/smoke`。重复执行时应选择新输出目录：

```bash
bash smoke_test.sh --seed 1011 --output runs/my_second_smoke
```

## 正式训练

确认管线正常后，再手动执行完整数据打包和正式训练：

```bash
bash prepare.sh
bash train.sh --seed 1010 --output runs/train_seed1010
```

`prepare.sh`将640×640输入打包到本工程的 `prepared/full/train` 与 `prepared/full/val`。当前配对train+val打包约 **26.2GiB/工程**；两个Swift工程都各自打包约52.4GiB。脚本不会自动执行完整打包或长训练，只有你执行这一步才开始。

正式默认配置：输入640×640、width=32、50轮、batch=2、AdamW学习率0.001、梯度裁剪5。所有训练种子必须在 **[1010,1100]**，默认1010；并不会自动运行91个种子。

调整训练量的例子：

```bash
bash train.sh --seed 1020 --epochs 20 --batch-size 2 --learning-rate 0.0003 \
  --output runs/train_seed1020
```

训练只使用 `prepared/full/train`，用 `val`损失选择 `best`；保存 `last.json`/`last.safetensors`、`best.json`/`best.safetensors`、优化器状态和 `history.json`。目前未实现精确断点恢复CLI；已有检查点的输出目录会拒绝覆盖，应使用新的 `--output`。部分样本的输入包只能以 `--smoke`训练。

需要CPU计算时在训练命令最后加 `--cpu`。CPU运行也要保留旁边的 `mlx.metallib`。Mac本机终端能够访问MLX设备；受限自动化沙箱可能需要相应的本机运行权限。

## 预测结果

```bash
bash predict.sh --checkpoint runs/train_seed1010/best.json --output runs/prediction_seed1010
```

未指定 `--input`时选择本工程 `prepared/full/val` 中第一个样本。也可以明确指定某个输入：

```bash
bash predict.sh --checkpoint runs/train_seed1010/best.json \
  --input "prepared/full/val/具体样本名/manifest.json" --output runs/prediction_one
```

输出JSON记录每个当前TD中心、检测置信度、24小时后预测中心、未来等级概率；坐标是原640×640图像坐标，x向右、y向下，预测到视场外的坐标保留。输出PNG是 **当前真实红外底图＋24小时预测位置和等级标注**，不是未来红外辐射场生成图。灰度云图本身不包含可直接读出的官方风速等级。

模型首先检测课程标注的发展期TD，再预测同一系统的24h状态；当前课程标注未覆盖全部退化期TD。等级通道顺序TD、TS、STS、TY、ET；ET是温带转化状态。当前配对训练未来标签计数161、221、20、0、0，预留TY/ET输出不代表已经具备这些类别的可靠预测能力。缺失未来标签以掩码忽略，不当成物理消散。

## 代码和文件在哪里

| 路径 | 作用 |
|---|---|
| `apple/Sources/TDMLX/EarlyFusionModel.swift` | 本模型的完整层定义、初始化和前向计算 |
| `apple/Sources/TDMLX/Models.swift` | 通用层、基类工具和固定模型工厂 |
| `apple/Sources/TDMLX/Losses.swift` | 检测热图、中心偏移、未来位移和未来等级损失 |
| `apple/Sources/TDMLX/main.swift` | 原生Swift训练、验证、检查点和预测CLI |
| `apple/Sources/TDMLX/Data.swift`、`Rendering.swift` | 二进制输入、候选解码和图像输出 |
| `tdforecast/`、`scripts/prepare_data.py` | 独立NumPy/Pillow清单和标签预处理 |
| `apple/prepare_input.py` | 将输入、有效性掩码和标签转换成Swift可读的二进制包 |
| `apple/third_party/` | 本工程本地的固定依赖源码，无父目录链接 |
| `manifests/`、`prepared/`、`runs/` | 生成的数据清单、输入包与训练结果 |

Swift中的 `Data.swift`使用Core ML的数组/特征容器辅助解码；没有调用Core ML模型训练或推理。实际网络计算和训练使用MLX。

构建脚本使用原生SwiftPM，并显式编译14份上游Metal源文件，避免Documents文件提供程序对资源bundle签名的影响。每个工程的编译缓存和Metal资源都在自己的 `apple/.build`。移动可执行文件时需要同时保留 `mlx.metallib`。

如果已经有合适的Python解释器，可以显式复用它而不创建本地venv：

```bash
PYTHON_BIN="/绝对路径/python" bash setup.sh
PYTHON_BIN="/绝对路径/python" bash prepare.sh --smoke
PYTHON_BIN="/绝对路径/python" bash smoke_test.sh --output runs/manual_smoke
```

复用的仅是解释器和NumPy/Pillow安装；本项目预处理始终导入当前文件夹内的代码。
