# PKPO (Pass@K Policy Optimization) 使用指南

## 概述

PKPO是Google DeepMind在NeurIPS 2025发表的论文提出的新方法，用于直接优化pass@k性能。

**论文**: [Pass@K Policy Optimization: Solving Harder Reinforcement Learning Problems](https://arxiv.org/abs/2505.15201)  
**作者**: Christian Walder & Deep Karkhanis (Google DeepMind)

## 核心思想

### 传统GRPO的问题

标准GRPO对每个样本独立计算advantage:
```python
advantage_i = (reward_i - mean(rewards)) / std(rewards)
```

**问题**:
- 所有样本都被更新，趋向于相似的高质量解
- 忽略了样本集的**集体效用**(joint utility)
- Pass@1性能好，但Pass@k性能差
- 在困难问题上容易陷入局部最优

### PKPO的解决方案

PKPO通过奖励变换直接优化pass@k:
```python
# 只有top-k样本获得有意义的梯度
# 其他样本的梯度接近0
transformed_reward_i = f(all_rewards, k, i)
```

**优势**:
1. **直接优化目标**: 优化pass@k而不是pass@1
2. **维持多样性**: 鼓励探索不同的解决方案
3. **解决更难问题**: 在pass@1停滞时仍能进步
4. **低方差估计器**: 通过baseline方法减少方差
5. **k-annealing**: 可以在训练中调整k值

## 数学原理

### Pass@k定义

对于n个样本，pass@k是至少有k个成功的概率:
```
pass@k = E[max{g(x_1), ..., g(x_k)}]
```

### PKPO奖励变换

论文提出三种估计器:

1. **基础估计器** (Equation 19):
```python
s_i = (1 / C(n,k)) * sum_{j=i}^{n} m_ij * g_j
```

2. **LOO baseline** (Equation 29):
```python
s^(loo)_i = s_i - baseline_i
```

3. **maxg@(k-1) baseline** (Equation 33, **推荐**):
```python
s^(loo-1)_i = s_i - (k / (n*(k-1))) * b^(k-1)_i
```

### 时间复杂度

- **朴素实现**: O(nk) 或 O(n²)
- **优化实现**: **O(k + n log n)** (Theorem 5, 6, 7)

## 实验结果

### GEMMA2-9B on MATH

| k_opt | pass@1 | pass@4 | pass@8 | pass@16 |
|-------|--------|--------|--------|---------|
| k=1   | 22.24% | 30.73% | 37.08% | 42.59%  |
| k=4   | 21.25% | **34.93%** | 41.71% | 47.05%  |
| k=8   | 20.69% | 33.68% | **42.62%** | **48.37%** |

### LLAMA3.1-8B on Coding

| k_opt | pass@1 | pass@4 | pass@8 | pass@16 |
|-------|--------|--------|--------|---------|
| k=1   | 67.38% | 69.22% | 71.11% | 72.84%  |
| k=4   | 64.25% | **74.67%** | 75.01% | 77.75%  |
| k=8   | 63.57% | 72.84% | **76.82%** | **79.33%** |

### ARC-AGI-1 (困难推理任务)

| k_opt | Cumulative Solve Rate | pass@1 | pass@16 |
|-------|----------------------|--------|---------|
| k=1   | 12.00%              | 2.00%  | 8.18%   |
| k=8   | **84.14%**          | **26.67%** | **44.50%** |

**关键发现**: 在困难任务上，PKPO解锁了学习，而传统pass@1优化停滞不前。

## 使用方法

### 1. 基础配置

```bash
# 使用PKPO优化pass@4
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=pkpo \
    +algorithm.pkpo_k=4 \
    +algorithm.pkpo_baseline=loo_minus_one \
    +algorithm.norm_adv_by_std_in_grpo=True \
    actor_rollout_ref.rollout.n=32  # 必须 >= pkpo_k
```

### 2. K值选择指南

| 场景 | 推荐k值 | 原因 |
|------|---------|------|
| 简单任务 | k=1 或 k=2 | 避免过度探索 |
| 中等难度 | k=4 | 平衡探索与利用 |
| 困难任务 | k=8 或 k=16 | 最大化探索 |
| 评估pass@k | k=k_eval | 直接优化目标 |

### 3. K-Annealing策略

论文推荐的训练策略:

```bash
# 方案1: 线性annealing
# 前1500步: k=8 (探索)
# 后续步骤: k=1 (利用)

if [ $STEP -lt 1500 ]; then
    PKPO_K=8
else
    PKPO_K=1
fi
```

```python
# 方案2: 在训练脚本中动态调整
from verl.trainer.ppo.pkpo_transforms import compute_annealed_k

k = compute_annealed_k(
    current_step=step,
    total_steps=3000,
    k_start=8,
    k_end=1,
    schedule="cosine"  # "linear", "cosine", or "step"
)
```

### 4. 完整示例

参见 `examples/grpo_trainer/prover_rl/oprover_pkpo_example.sh`:

```bash
# 优化pass@4
PKPO_K=4 NNODES=8 bash oprover_pkpo_example.sh

# 优化pass@8 (困难任务)
PKPO_K=8 NNODES=8 bash oprover_pkpo_example.sh

# K-annealing
PKPO_K_ANNEAL=true NNODES=8 bash oprover_pkpo_example.sh
```

## 配置参数详解

### algorithm.pkpo_k
- **类型**: int
- **默认**: n (rollout数量)
- **范围**: 1 <= k <= n
- **说明**: 目标pass@k值

### algorithm.pkpo_baseline
- **类型**: str
- **默认**: "loo_minus_one"
- **选项**:
  - `"none"`: 无baseline (高方差)
  - `"loo_minus_one"`: maxg@(k-1) baseline (**推荐**, 低方差)
- **说明**: 方差减少方法

### algorithm.norm_adv_by_std_in_grpo
- **类型**: bool
- **默认**: True
- **说明**: 是否对advantage进行标准差归一化

## 与其他方法对比

| 方法 | 更新的样本 | 优化目标 | 方差 | 样本效率 |
|------|-----------|---------|------|---------|
| **GRPO** | 所有n个 | pass@1 | 中 | 高 |
| **GRPO_PASSK** | 1个(最好) | pass@1 | 高 | 低 |
| **PKPO (k=1)** | 所有n个 | pass@1 | 低 | 高 |
| **PKPO (k>1)** | top-k个 | pass@k | 低 | 中 |
| **[TZSM25]** | 所有n个 | pass@n | 高 | 高 |

## 最佳实践

### 1. 何时使用PKPO

✅ **推荐使用**:
- 困难的推理任务(数学、代码、定理证明)
- 需要多样性的场景
- Pass@1优化停滞不前
- 评估指标是pass@k (k>1)

❌ **不推荐使用**:
- 简单任务(pass@1已经很高)
- 计算资源受限(需要更多rollouts)
- 只关心单样本质量

### 2. 超参数调优

**学习率**:
- PKPO可能需要略低的学习率
- 建议从标准GRPO的LR开始,如有不稳定则降低

**Rollout数量**:
- 至少 n >= 2*k 以获得稳定估计
- 论文使用 n=16 或 n=32

**Baseline方法**:
- 始终使用 `loo_minus_one` (除非n很小)
- `none` 仅用于调试

### 3. 监控指标

重要指标:
- `cumulative_solve_rate`: 至少解决一次的问题比例
- `pass@k` for various k: 评估不同k值的性能
- `entropy`: 输出多样性(PKPO应该更高)
- `reward/mean`: 平均奖励
- `reward/max`: 最大奖励(PKPO优化的目标)

### 4. 调试技巧

如果训练不稳定:
1. 降低学习率
2. 减小k值
3. 增加rollout数量 n
4. 检查reward分布(是否太稀疏)
5. 启用 `norm_adv_by_std_in_grpo=True`

## 理论背景

### 为什么PKPO有效?

1. **更好的探索**: 不惩罚多样性,鼓励不同的解决路径
2. **稀疏梯度**: 只有top-k样本有显著梯度,其他样本不被过度抑制
3. **无偏估计**: 数学上保证是pass@k梯度的无偏估计
4. **低方差**: baseline方法显著降低估计器方差

### 与GRPO的关系

PKPO是GRPO的推广:
- GRPO优化 E[reward]
- PKPO优化 E[max{reward_1, ..., reward_k}]
- 当k=1时,PKPO ≈ GRPO (但有不同的归一化)

### 关键定理

- **Theorem 3**: ρ^(g)(n,c,k) 是maxg@k的无偏估计
- **Theorem 4**: ∇ρ^(g) 是∇maxg@k的无偏估计
- **Theorem 5**: 基础变换可在O(k+n)时间计算
- **Theorem 7**: baseline变换可在O(k+n log n)时间计算

## 常见问题

### Q1: PKPO会牺牲pass@1性能吗?

A: 不一定。使用k-annealing策略,可以同时提升pass@1和pass@k。论文显示,在某些任务上pass@1甚至提升了。

### Q2: 如何选择k值?

A: 
- 如果评估指标是pass@k_eval,设置k=k_eval
- 如果任务很难,使用较大的k (如8或16)
- 如果不确定,从k=4开始

### Q3: PKPO比GRPO慢多少?

A: 计算开销几乎相同。PKPO的O(k+n log n)算法非常高效,主要开销在排序。

### Q4: 可以与其他技术结合吗?

A: 可以! PKPO可以与以下技术结合:
- KL penalty (use_kl_in_reward=True)
- RAG (retrieval augmented generation)
- Per-prompt refinement (但建议merge_rounds=false)

### Q5: 为什么我的训练不稳定?

A: 常见原因:
- k太大导致方差高 → 减小k或增加n
- 学习率太高 → 降低LR
- Reward太稀疏 → 添加中间奖励信号
- 没有使用baseline → 设置pkpo_baseline=loo_minus_one

## 参考文献

```bibtex
@inproceedings{walder2025pkpo,
  title={Pass@K Policy Optimization: Solving Harder Reinforcement Learning Problems},
  author={Walder, Christian and Karkhanis, Deep},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2025}
}
```

## 相关工作

- **[TZSM25]**: 特殊情况 k=n 的PKPO
- **GRPO**: 标准的group relative policy optimization
- **Best-of-N**: 推理时采样N个,选最好的
- **RLOO**: Reinforce leave-one-out

## 贡献者

- 论文作者: Christian Walder, Deep Karkhanis (Google DeepMind)
- 实现: verl framework contributors

## 许可证

Apache 2.0 License




