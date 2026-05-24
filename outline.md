# 1. Reward Shaping – 基于势能的稳定性奖励增强

VMAS Balance 任务要求多个智能体协同保持平衡，原始环境奖励仅基于任务完成度，缺乏对中间稳定状态的引导。势能函数（Potential-based Reward Shaping）满足：
$$
F(s, a, s') = \gamma \Phi(s') - \Phi(s)
$$
其中 $\Phi$ 是势能函数。该方法在不改变最优策略的前提下提供稠密奖励，加速学习。  
本实验使用以下势能：
- **倾角惩罚** $\propto |\theta_{\text{tilt}}|$
- **角速度惩罚** $\propto |\dot{\theta}|$
- **包与重心偏移** $\propto |x_{\text{package}} - x_{\text{line}}|$
- **动作平方惩罚** $\propto -\|a\|^2$
  
```python
class BalanceTrainRewardTransform(Transform):
    def _potential(self, obs: torch.Tensor) -> torch.Tensor:
        first_agent_obs = obs[..., 0, :]
        line_ang_vel = first_agent_obs[..., 14].abs()
        line_rot = torch.remainder(first_agent_obs[..., 15], math.pi)
        line_tilt = torch.minimum(line_rot.abs(), (math.pi - line_rot).abs())
        package_minus_line = obs[..., 6:8] - obs[..., 4:6]
        package_line_x = package_minus_line[..., 0].mean(dim=1).abs()
        return - (self.tilt_weight * line_tilt + self.angular_weight * line_ang_vel + self.center_weight * package_line_x)

    def _step(self, tensordict, next_tensordict):
        phi_now = self._potential(obs)
        phi_next = self._potential(next_obs)
        bonus = self.potential_coef * (self.gamma * phi_next - phi_now)
        next_tensordict.set(self.reward_key, reward + bonus)
        return next_tensordict
```
# 2. 网络结构扩展 – 增大批评家容量
在多智能体 PPO 中，批评家（Critic）负责价值函数估计，其容量直接影响优势函数计算的准确性。深层宽网络（512→512）能更好地拟合全局状态价值，而演员（Actor）保持适度容量（256→256）防止过拟合。

```python
parser.add_argument("--actor_cells", type=str, default="256,256")
parser.add_argument("--critic_cells", type=str, default="512,512")
...
actor_cells = parse_int_list(args.actor_cells)
critic_cells = parse_int_list(args.critic_cells)
safe_set(model_config, "num_cells", actor_cells)
safe_set(critic_model_config, "num_cells", critic_cells)
```


# 3. 全批（Full-Batch）PPO 更新
标准 PPO 在采样后对经验进行 minibatch 切分，多次迭代更新。但在多智能体任务中，频繁的 minibatch 更新可能导致不同智能体策略之间的非平稳性加剧。使用 full-batch（即 minibatch_size = frames_per_batch）可以：减少梯度估计方差、降低多智能体非平稳性、减小训练开销。
 
```python
minibatch_size = frames_per_batch if args.improved_full_batch else args.improved_minibatch_size
```

# 4. PPO 超参数调优
| 超参数 | 基线 | 改进后 | 理论依据 |
|--------|------|--------|----------|
| 学习率 | yaml 默认 | \(3 \times 10^{-4}\) | 常用稳定训练学习率 |
| Clip ε | 默认 0.2 | 0.15 | 降低策略更新幅度，提升稳定性 |
| 熵系数 | 默认 | 0.002 | 平衡探索与利用 |
| Critic 系数 | 默认 | 0.5 | 强化价值函数学习 |
| GAE λ | 默认 | 0.95 | 平衡偏差与方差 |
| 梯度裁剪值 | 无 | 1.0 | 防止梯度爆炸 |
| 损失函数 | MSE | Smooth L1 | 降低离群值影响 |  
```python
experiment_config.lr = args.improved_lr
experiment_config.clip_grad_norm = True
experiment_config.clip_grad_val = args.improved_clip_grad_val
safe_set(algorithm_config, "clip_epsilon", args.improved_clip_epsilon)
safe_set(algorithm_config, "entropy_coef", args.improved_entropy_coef)
safe_set(algorithm_config, "critic_coef", args.improved_critic_coef)
safe_set(algorithm_config, "loss_critic_type", "smooth_l1")
safe_set(algorithm_config, "lmbda", args.improved_lambda)
```

# 5. 并行环境数量与采集帧数提升
增加并行环境数量（10 → 40）和单次采集帧数（2000 → 4000）可以：提高样本多样性、降低梯度估计方差、更好利用 GPU 并行计算能力。

```python
parser.add_argument("--improved_frames_per_batch", type=int, default=4000)
parser.add_argument("--improved_n_envs", type=int, default=40)
```

# 6. 评估间隔自动对齐
```python
def align_interval(interval: int, frames_per_batch: int, name: str, auto_fix: bool) -> int:
    if interval % frames_per_batch == 0:
        return interval
    if not auto_fix:
        raise ValueError(...)
    new_interval = math.ceil(interval / frames_per_batch) * frames_per_batch
    return new_interval
```