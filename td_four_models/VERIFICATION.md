# 四份完整工程验收记录

日期：2026-11-12，Asia/Shanghai。此记录验证工程可独立使用，不代表完成正式预报性能实验。

| 工程 | 实际验证 |
|---|---|
| 01_early_pytorch | 22项测试；4个真实训练样本、64输入、width8、batch2、seed1010、2次更新；保存／重载权重；640×640 RGB PNG与JSON；1个验证样本的评估入口 |
| 02_dual_pytorch | 22项测试；相同设置的真实数据训练、重载、绘图及验证入口 |
| 03_early_mlx_swift | 本目录完整独立编译Swift与Metal；4个真实样本两步训练；重载生成640×640 RGB图；旧同架构检查点兼容 |
| 04_dual_mlx_swift | 本目录完整独立编译Swift与Metal；相同真实样本两步训练、重载、绘图及旧同架构检查点兼容 |

## 独立性

- 每份只包含对应架构的实际模型文件，工厂固定；拒绝加载另一架构或切换为另一模型。
- 公共模块、数据准备、损失、训练、预测、脚本各自完整复制。没有旧工程或兄弟工程源码导入，没有外部源码软链。
- Swift两份各自保留固定依赖源码，分别在自己的`apple/.build`编译，没有共享另一工程的编译缓存。
- Swift的Python预处理在禁止导入torch的检查下通过，只使用NumPy／Pillow。
- 所有Shell入口语法检查、Python AST检查通过；入口从自身目录解析路径，可从别处调用。
- 新工程运行验证显式复用了已有兼容Python解释器中的第三方库；没有把旧环境或旧项目代码复制为新工程的运行依赖。正常使用按各自`setup.sh`创建本目录环境。

## 搬移检查

将01工程的源码和清单完整复制到`/private/tmp/td standalone relocation 01`，从`/`目录调用复制后的`smoke_test.sh`，使用新路径内的模型代码完成真实数据两步训练、检查点重载及预测PNG生成。该路径含空格。记录见`RELOCATION_CHECK.json`。

## 证据位置

- 两份PyTorch：各自`docs/verification.json`、`docs/verification.md`、测试／运行日志。
- 两份Swift：各自`runs/verification_summary.json`。
- 四份检查点及预测图：各自`runs/verification_smoke/`。
- 根目录：`FOUR_PROJECTS_CHECK.json`、`RELOCATION_CHECK.json`。

Swift导入旧同架构检查点后，对同一输入各解码20个候选，预测JSON与旧工程相等；默认阈值下短程模型可能不产生检测，照实保留空结果。没有注入真实位置或把低阈值示范当性能成绩。

## 尚未执行的操作

没有启动任何正式50轮训练，也没有自动生成Swift完整640数据包。用户默认`runs/smoke`和教程的`runs/train_seed1010`保持空闲。已有验收输出仅在`runs/verification_*`，均为短程流程验证。

正式训练请按根目录和单工程README执行。未来标签只覆盖TD／TS／STS；完整训练后仍需验证、最终保留测试集评估和适当基线比较。
