# 本独立工程验证记录

- 在工程外部工作目录调用自己的脚本，使用显式`PYTHON_BIN`指定已有解释器；`PYTHONPATH`固定为本工程，未导入原工程或兄弟模型。
- `prepare.sh`成功重建索引，train／val／test为380／42／55个配对样本，全部驻留本机。
- `test.sh`：22项测试通过，涵盖固定模型、无其他架构代码、旧checkpoint布局、反向传播、CBAM、缺测、标签与坐标解码。
- `smoke_test.sh --output runs/verification_smoke`：seed1010、64像素、width8、batch2、4个真实训练样本、2次梯度更新。
- 生成`runs/verification_smoke/last.pt`、配置和训练日志，随后实际加载该checkpoint预测1幅同训练数据图。
- 预测PNG为640×640 RGB，附JSON，背景是当前红外；演示权重标记smoke。此记录没有声称模型已训练收敛或能准确预测天气。
- `evaluate.sh`还实际读取默认val索引的1个样本并生成`runs/verification_evaluation/metrics.json`；这是脚本验证，不是正式评估。
- 所有bash入口通过`bash -n`。默认`runs/smoke`、正式训练输出均未使用，用户可以按README创建自己的运行。

结构化结果见`verification.json`，日志见`test-output.txt`和`smoke-output.txt`。
