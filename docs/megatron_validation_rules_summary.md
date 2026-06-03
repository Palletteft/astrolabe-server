# Megatron Bridge 校验规则速查

> 严格约束：阻止创建 | 宽松约束：警告后允许
>
> **注意**：本文件仅包含**有官方 Megatron-LM 直接对应**的参数校验规则。
> Megatron Bridge 自定义扩展（`peft.*`、`optimizer.finetune_lr`、`train.manual_gc` 等）
> 的校验规则，见 `megatron_config_validation_rules.md`。

---

## 一、支持的模型类型

| model_type | 说明 | 备注 |
|-------------|------|------|
| `qwen3_600m` | Qwen3 0.6B | |
| `qwen3_1p7b` | Qwen3 1.7B | |
| `qwen3_4b` | Qwen3 4B | |
| `qwen3_8b` | Qwen3 8B | |
| `qwen3_14b` | Qwen3 14B | |
| `qwen3_32b` | Qwen3 32B | |
| `qwen3_30b_a3b` | Qwen3 30B MoE (8 experts) | |
| `qwen3_235b_a22b` | Qwen3 235B MoE (22 experts) | |
| `compass_v4_1p5b` | CompassV4 1.5B | |
| `compass_v4_6b_a1b` | CompassV4 6B MoE | |
| `compass_max` | Compass Max 245B | |

---

## 二、严格约束（阻止创建）

> 这些约束触发时，**前端禁用提交按钮**，用户在修复前无法创建实验。

| 编号 | 约束规则 | 触发条件 | 错误信息 |
|------|----------|----------|----------|
| S01 | train_epochs / train_iters 二选一 | `train.train_epochs` 和 `train.train_iters` 同时存在且均非 null | `train_epochs 和 train_iters 不能同时设置，请只填其中一个` |
| S02 | TP>1 时必须开 SP | `tensor_model_parallel_size > 1` 且 `sequence_parallel == false` | `tensor_model_parallel_size > 1 时 sequence_parallel 必须为 true` |
| S02b | TP≤1 或未设置时不能开 SP | `tensor_model_parallel_size` 未设置或 `<= 1` 且 `sequence_parallel == true` | `sequence_parallel must be false when tensor_model_parallel_size is not set or is 1` |
| S03 | TP>1 时必须开分布式优化器 | `tensor_model_parallel_size > 1` 且 `use_distributed_optimizer == false` | `tensor_model_parallel_size > 1 时 use_distributed_optimizer 必须为 true` |
| S04 | bf16 和 float16 互斥 | `pipeline_dtype == "torch.float16"` 且 `bf16 == true` | `pipeline_dtype 为 float16 时 bf16 必须为 false，两者不能同时使用` |
| S05 | SFT 必填 hf_model | `task_type == "SFT"` 且 `paths.hf_model` 为空 | `SFT 训练需要设置 paths.hf_model 指定模型路径` |
| S06 | CPT 必填 pretrained_checkpoint | `task_type == "CPT"` 且 `paths.pretrained_checkpoint` 为空 | `CPT 训练需要设置 paths.pretrained_checkpoint 指定预训练 checkpoint` |
| S07 | 必填 model_type | `paths.model_type` 为空或不在支持列表中 | `必须选择有效的 model_type，支持: qwen3_600m/1p7b/4b/8b/14b/32b/30b_a3b/235b_a22b/compass_v4_1p5b/6b_a1b/compass_max` |
| S08 | SFT 必填学习率 | `task_type == "SFT"` 且 `optimizer.lr` 为空 | `SFT 训练需要设置 optimizer.lr 指定学习率` |
| S09 | CPT 必填学习率 | `task_type == "CPT"` 且 `optimizer.lr` 为空 | `CPT 训练需要设置 optimizer.lr 指定学习率` |
| S10 | SFT 必填训练时长 | `task_type == "SFT"` 且 `train_epochs` 和 `train_iters` 均为空 | `SFT 训练需要设置 train_epochs 或 train_iters 指定训练时长` |
| S11 | CPT 必填训练时长 | `task_type == "CPT"` 且 `train_epochs` 和 `train_iters` 均为空 | `CPT 训练需要设置 train_epochs 或 train_iters 指定训练时长` |
| S12 | SFT 必填 dataset_root | `task_type == "SFT"` 且 `dataset.dataset_root` 为空 | `SFT 训练需要设置 dataset.dataset_root 指定数据集路径` |
| S13 | CPT 必填 data_path | `task_type == "CPT"` 且 `dataset.data_path` 为空 | `CPT 训练需要设置 dataset.data_path 指定数据文件路径` |
| S14 | TP 必须为 2 的幂次 | `tensor_model_parallel_size` 不是 1/2/4/8 | `tensor_model_parallel_size 必须是 1、2、4 或 8` |
| S15 | seq_length 范围 | `seq_length < 128` 或 `seq_length > 32768` | `seq_length 必须在 128 到 32768 之间` |
| S16 | micro_batch_size 至少为 1 | `micro_batch_size < 1` | `micro_batch_size 必须大于等于 1` |
| S24 | global_batch_size 必须大于 0 | `global_batch_size <= 0` | `global_batch_size 必须大于 0` |
| S22 | recompute_method 依赖 recompute_granularity | `recompute_method` 存在但 `recompute_granularity` 为空 | `recompute_method 必须在 recompute_granularity 设置后才能配置` |
| S23 | save_interval 和 save_epochs 互斥 | `save_interval` 和 `save_epochs` 同时设置 | `checkpoint.save_interval 和 checkpoint.save_epochs 不能同时设置，请只填其中一个` |
| S25 | eval_interval 必须大于 0 | `eval_interval <= 0` 且 `eval_iters > 0` | `eval_interval 必须大于 0` |
| S26 | lr_decay_style 必须设置 | `lr_decay_style` 为空 | `必须设置 scheduler.lr_decay_style 指定学习率衰减方式` |

---

## 三、宽松约束（警告后允许创建）

> 这些约束触发时，**前端弹窗警告用户**，用户确认后可继续创建。

### 3.1 严重警告（需仔细确认）

| 编号 | 约束规则 | 触发条件 | 警告信息 |
|------|----------|----------|----------|
| W01 | global_batch_size 无法整除 | `global_batch_size % (TP × PP × micro_batch_size) != 0` | `global_batch_size 无法被 TP×PP×micro_batch_size 整除，当前值会导致部分 GPU 空闲，建议调整为 X 的倍数` |

### 3.2 一般警告

| 编号 | 约束规则 | 触发条件 | 警告信息 |
|------|----------|----------|----------|
| W07 | warmup 比例过大 | `lr_warmup_fraction > 0.05` | `建议 lr_warmup_fraction 不超过 0.05，当前值偏大可能影响收敛` |
| W08 | eval 配置矛盾 | `eval_interval > 0` 但 `eval_iters == 0` | `已设置评估间隔但评估迭代数为 0，这将跳过评估，是否继续？` |
| W09 | checkpoint 保存间隔过长 | `save_interval > 10000` | `checkpoint 保存间隔较大，建议不超过 10000 步，避免丢失太多训练进度` |
| W10 | adam_eps 过小 | `optimizer IN ("adam", "adamw")` 且 `adam_eps < 1e-8` | `adam_eps 小于 1e-8 可能导致数值不稳定，建议不低于 1e-8` |

### 3.3 信息提示

| 编号 | 约束规则 | 触发条件 | 提示信息 |
|------|----------|----------|----------|
| I03 | weight_decay 过小 | `weight_decay < 0.001` | `weight_decay 过小可能影响正则化效果，建议不低于 0.001` |
| I04 | clip_grad 过小 | `clip_grad < 0.1` | `clip_grad 过小可能限制参数更新，建议不低于 0.1` |
| I05 | clip_grad 过大 | `clip_grad > 10.0` | `clip_grad 过大可能无法有效防止梯度爆炸，建议不超过 10.0` |
| I06 | 未设置 random seed | `rng.seed` 未设置 | `建议设置 rng.seed 以保证实验可复现` |
| I08 | num_workers 为 0 | `num_workers == 0` | `num_workers 为 0 可能导致数据加载成为瓶颈，建议设置为 4-8` |

---


---
