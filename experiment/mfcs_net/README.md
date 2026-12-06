# MFCS-Net 原型

本目录是独立的新实验，不修改原模型、数据划分或结果。该模型是研究假设，尚未证明优于 CoalCurve-ST 或 XGBoost。

## 结构

- 输入 `(B, 3, 961)`：标准化位移、标准化导数、观测掩码；每 10 秒一个点。标准化只用当前训练分区的中位数和四分位距。
- 可学习对称平滑核生成趋势，位移减趋势得到振荡残差；平滑与后续池化均忽略未观测点。
- 趋势流使用 64 点 patch、步长 32，共 30 个 patch；振荡流使用 24 点 patch、步长 12，共 80 个 patch；末尾以掩码补齐。每个 patch 同时包含流信号、导数和掩码。
- 两路分别映射到 64 维，使用一层自注意力与双向跨流注意力，再进行掩码平均池化。
- 主头输出 9 类；趋势 5 类、振荡 6 类辅助头使用现有 `common.py` 的类别映射作为**弱监督假设**，不是独立专家标注。默认损失为 `主分类交叉熵 + 0.2 × (趋势交叉熵 + 振荡交叉熵)`。
- 代码没有实现掩码重建预训练，也没有 FFT 分支、树模型或与旧模型的概率融合。

## 运行

在原环境中，从任意位置执行；请确认 GPU 可用及现有缓存与数据版本一致。不会自动创建或更新原缓存。

```bash
# 默认仅运行训练集内部的分组验证，不评估官方测试集
OMP_NUM_THREADS=1 python /root/coal/experiment/mfcs_net/run_mfcs.py \
  --run-name validation_v1

# 选定配置后，才显式进行训练集全量重训及官方测试集评估
OMP_NUM_THREADS=1 python /root/coal/experiment/mfcs_net/run_mfcs.py \
  --run-name final_v1 --evaluate-test
```

默认种子为 42、43、44、45、46；可用 `--seeds 42` 做验证阶段调试，`--device cpu` 可在 CPU 上运行。每个 seed 在训练集内按 SampleNumber 分组选验证折、用验证 Macro-F1 选择 epoch，最终评估模式下再用全训练集重训该 epoch 数。各 seed 的测试概率平均后另报集成预测，与逐 seed 指标均值不可混同。

所有输出只写入本目录的 `runs/<run-name>/`；运行名必须全新，若已存在则报错而不覆盖。包括配置、验证历史、逐 seed 权重和逐行预测；启用测试后另存全训练重训权重、逐 seed 及集成概率、各类别 F1。权重包含该训练分区拟合的标准化参数。验证阶段训练和最终全量重训使用相同初始种子，但训练分区与学习率周期不同。

可做两个基础消融（仅在训练集内部验证选择，不要根据测试集表现选择）：

```bash
# 去掉跨流注意力
OMP_NUM_THREADS=1 python /root/coal/experiment/mfcs_net/run_mfcs.py \
  --run-name no_cross_v1 --no-cross-attention
# 去掉形态辅助损失
OMP_NUM_THREADS=1 python /root/coal/experiment/mfcs_net/run_mfcs.py \
  --run-name no_aux_v1 --aux-weight 0
```

分解、patch 策略和预训练的独立消融还需另外实现。现有训练实用函数的分组元数据来自 E2 缓存：原 XML 中缺失 SampleNumber 或 XML 缺失时，可能回退到文件名，须核查其是否代表独立煤样。缓存读取只检查行 ID、形状等，不证明标签、划分或曲线内容未变；正式实验前需核对数据版本、分组和缓存一致性。

正式比较应冻结模型选择规则，报告全部 seed、测试集同一样本上的预测、配对分组 bootstrap 差值及各类表现。已有测试集已被历史实验使用，基于其结果反复选结构会产生选择偏差；无法获得新独立测试集时应明确将迭代结果视为探索性分析。

## 测试

```bash
OMP_NUM_THREADS=1 python /root/coal/experiment/mfcs_net/test_mfcs.py
```
