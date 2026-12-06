# Rebuttal patch Transformer 对比实验

本实验按 `rebuttal.md` 实现时域/频域 patch 嵌入、卷积位置编码、时间与通道交替注意力、50% patch 掩码重建和展开分类头。在独立目录运行，只读现有缓存；未更改原实验。

## 按实际数据设置的张量形状

| 阶段 | 形状及含义 |
|---|---|
| 输入 | `(B, 3, 961)`：位移、导数、观测掩码，时间间隔 10 秒 |
| 切 patch | 每段 32 个点、无重叠；右侧补齐，`(B, 3, 31, 32)` |
| 时域 / 频域 | 时间投影 `32→64`；每 patch 实数 FFT 能量 `17→64`，相加得 `(B, 3, 31, 64)` |
| 位置与交叉注意力 | 深度可分离卷积位置编码；2 个交替时间/通道 Transformer 块，形状保持不变 |
| 重建 | 每个 patch 映射 `64→32`，只重建位移和导数；仅在被遮挡且实际观测的点计算 MSE |
| 分类 | 展平为 `3×31×64=5952`，经过 `5952→128→9` MLP |

预训练时对每条曲线按有效 patch 数遮挡约 50%，同一时段的三个通道同时遮挡，避免位移与导数相互泄漏。掩码 token 为零向量，加入通道及卷积位置编码前完成遮挡；FFT 输入同样被遮挡。未观测点和补齐点不参与重建损失；实际有效 patch 的遮挡数为四舍五入并保证至少有一个可见 patch。

三个通道并非三个独立传感器，第三个是观测掩码，交叉通道注意力的有效性须实证。当前采用 2 层、64 维，是有限数据上的实验设置而非文件示例数字或最优配置；未做无标签外部数据预训练。

## 对比设计

每个 seed 使用与 MFCS-Net 相同的 SampleNumber 分组验证划分和预处理；两组使用相同模型、监督训练配置与初始 seed：

1. `scratch`：从头监督训练；
2. `pretrained`：仅对该折内部训练曲线进行 20 轮重建，再监督微调。

监督训练最多 150 轮，按验证 Macro-F1 选择最佳 epoch，耐心值 20。预训练增加了训练预算，不可将收益完全归因于结构；均在训练集内部评估，不运行测试集。与 MFCS-Net 可按 seed 和验证 `row_id` 匹配核对，但两个模型都是按该验证集选最佳 epoch，比较属于探索性。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B \
  /root/coal/experiment/rebuttal_patch/run_experiment.py --run-name validation_v1
```

运行目录必须不存在；每个 seed/组产生独立权重、训练历史与逐样本概率，`per_seed.csv` 每完成一组更新。测试：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B \
  /root/coal/experiment/rebuttal_patch/test_model.py
```

比较已完成运行与 MFCS-Net 时，以下脚本会逐 seed 检查行 ID、标签和组标识一致，再输出 `comparison_by_seed.csv` 与 `comparison_per_class.csv`。比较文件存在时不会覆盖。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B \
  /root/coal/experiment/rebuttal_patch/compare.py --run-name validation_v1
```

沿用现有缓存里的分组：其中“样品A编号”有 576 条训练曲线、288 个案例，是否为真实共享煤样或占位值尚未核实。现有不同 seed 的验证样本可能重叠，验证分数和标准差同时包含划分差异及种子差异。确认分组有效前，所有结果仅用于探索，不能作为无泄漏的确认性结论。
