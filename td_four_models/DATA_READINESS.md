# 数据与训练环境就绪检查

检查时间：**2026-11-12 20:26—20:28，Asia/Shanghai（UTC+08:00）**；对应UTC为2026-11-12 12:26—12:28。

本次只读取已有manifest、目录项和文件stat信息，检查环境版本；没有下载或安装依赖，没有修改原始data、课程标签或原工程，没有读取test图像内容，也没有启动正式训练。下面的驻留状态是本次检查快照，后续可能随iCloud清理空间而变化。

## 数据现在可以完整加载

原始路径：

`/Users/luyiwen/Library/Mobile Documents/com~apple~CloudDocs/大三上/随机信号分析/Project/data`

默认使用`Multiple_frames_12h`，保留课程原有train/val/test划分。红外第0帧为当前帧；其余为历史帧。输入配对按相同UTC时刻进行，微波产品排序固定为`2,3,4,5,6,7,16,18`。

| 原始划分 | IR 12h样本数 | IR占位文件数 | 完整IR/MW配对样本数 | 配对中IR或MW缺失/占位 |
|---|---:|---:|---:|---:|
| train | 862 | 0 | 380 | 0 |
| val | 98 | 0 | 42 | 0 |
| test | 121 | 0 | 55 | 0 |

**此前验证集IR仅为iCloud占位的阻碍已经消除。** 目前所有配对样本均有本地IR与8张MW PNG。检查依据为文件存在性与macOS `st_flags & 0x40000000`（SF_DATALESS），没有为了检查而打开图像或触发云下载。

正式训练应使用完整train，并用完整val选择模型。不要使用`resident-only`、`max-samples`或短步数冒烟选项代替正式训练。先完成训练与验证方案，最后才使用test评估；不应根据test挑种子、结构或阈值。

## 640×640的MLX训练包磁盘估算

按照未压缩二进制布局估算：每份输入含7个IR、24个MW颜色通道和8个MW有效性mask，全部float32；另保存当前IR底图，以及1/4分辨率的10个目标通道。等级目标为int32，其余目标导出float32，均为每元素4字节。

| 每样本内容 | 计算 | 字节 |
|---|---|---:|
| 输入 | `39 × 640 × 640 × 4` | 63,897,600 |
| 当前IR底图 | `640 × 640 × 4` | 1,638,400 |
| 检测和预测目标 | `10 × 160 × 160 × 4` | 1,024,000 |
| 合计 | 不含JSON与文件系统开销 | **66,560,000** |

| 范围 | 样本数 | 估算GB，十进制 | 估算GiB，二进制 |
|---|---:|---:|---:|
| train | 380 | 25.293 | 23.556 |
| val | 42 | 2.796 | 2.604 |
| 单个Swift工程train＋val | 422 | 28.088 | **26.159** |
| 两个独立Swift工程各保存一套 | 844 | 56.177 | **52.319** |

检查时该卷可用空间约**185,002,377,216字节，即172.3GiB**。存放两套训练包有空间，还需要为Python虚拟环境、Swift依赖和构建产物、多个检查点留余量。旧工程虚拟环境约814MiB、Swift构建目录约1.1GiB、vendored依赖约40MiB，仅作本机参考。

压缩、不同dtype或不保存当前底图会改变实际体积；以上不是运行内存估算。训练还需要激活、梯度和优化器状态，不能只按输入包大小判断是否能用batch=2。

## Python环境

| 解释器 | 本次检查结果 | 使用建议 |
|---|---|---|
| `/opt/homebrew/bin/python3` | Python 3.13.3，arm64 | 不能因为存在就假定已经有训练依赖 |
| Codex bundled Python | Python 3.12.14；NumPy、Pillow已安装；未安装torch/pytest | 可以用于纯数据准备，但本身不能直接训练PyTorch模型 |
| 旧工程`.venv/bin/python` | Python 3.12.14；torch 2.15.0、NumPy 2.5.4、Pillow 13.0.0、pytest可导入 | 证明本机已有可运行的PyTorch环境；新独立工程仍需按各自教程创建环境 |

四个独立工程应分别按其README进行环境准备。PyTorch工程需要torch、NumPy、Pillow；Swift工程的数据准备端只需相应Python数据依赖，神经网络训练由Swift/MLX实现。不要默认激活一个终端环境会自动影响另一个工程。

本次沙箱内，torch报告`mps.is_built()=True`、`mps.is_available()=False`。这说明当前执行上下文没有可用的MPS设备，**不能由此断言用户正常终端也没有GPU**。在正式训练所用终端执行：

```bash
python -c 'import torch; print(torch.__version__); print("MPS built:", torch.backends.mps.is_built()); print("MPS available:", torch.backends.mps.is_available())'
```

明确使用CPU时流程仍可运行，但本次没有测量完整训练耗时，不承诺完成时间。

## Swift / MLX环境

已存在的基础工具：

- macOS 26.6.2，arm64。
- Xcode 27.1；开发目录为`/Applications/Xcode.app/Contents/Developer`。
- Apple Swift 6.4。
- macOS SDK路径可由`xcrun --show-sdk-path`取得。

本次`xcrun --find metal`能返回launcher路径，但`xcrun metal --version`报“missing Metal Toolchain”。进一步的组件查询受当前沙箱的缓存和系统资产访问限制而失败，因此**无法据此确认机器究竟未安装组件，还是当前上下文无法访问组件**。旧工程中已有`td-mlx`可执行文件及`mlx.metallib`；这不能替代新工程的独立构建验证。

在用户正常终端先执行以下只读检查：

```bash
xcode-select -p
swift --version
xcrun metal --version
```

若正常终端中的Metal检查仍失败，先按Xcode组件设置及各Swift工程README处理工具链，然后再构建。不要看到`--find metal`有路径就认为编译器已经可用。本次没有下载安装Metal组件或任何Swift依赖。

新工程是否能在GPU上训练，要由各自的构建与短步数检查确认；这里没有把旧工程的验证结果冒充四个新工程都已通过验证。

## 开始正式训练前的实际顺序

1. 进入要训练的独立工程，按本工程README建立并激活环境；验证依赖、设备或Swift/Metal工具链。
2. 使用12h目录重新生成该工程自己的manifest；核对配对数量为train380、val42、test55，保持原始划分。
3. 先运行本工程测试及明确标记的短步数检查，确认输入形状、损失有限、检查点能加载、输出坐标与图像方向正确。
4. Swift工程为train和val准备完整640训练包，核对prepared索引不是partial；PyTorch工程直接读取数据，不需要同样的二进制大包。
5. 选择一个区间内种子，例如1010，先完成一套正式训练；再以相同划分、设置和种子对另一融合结构进行比较。用户指定合法种子范围为1010—1100，含端点，不要求先把91个种子全部跑完。
6. 用val选择检查点和超参数，记录所有设置和实际训练步数；冻结方案后再用test作最终评估。

目前配对未来标签中只有TD、TS和STS；TY、ET样本数均为0。即使网络保留TY/ET输出，也不能把这些类别的预测解释为已经学会；ET本身是生命周期状态，不是TD内部的风速级别。默认检测标签仅覆盖课程列出的发展期TD，未标注全部减弱期JMA grade-2系统。

本项目输出的图像是在**当前640×640红外观测底图**上叠加未来位置与等级预测；底图不是模型生成的T+24小时红外辐射图。坐标、概率与损失监督应以数值输出为准。
